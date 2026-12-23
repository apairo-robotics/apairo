"""Export a dataset subset to a new self-contained root.

The write-side dual of loading: :func:`export_dataset` (reached via
:meth:`~apairo.core.abstract_dataset.AbstractDataset.export`) copies a subset of
sequences x channels out of an asynchronous ``RawDataset`` into a fresh root,
regenerating the ``.apairo`` sidecars so the copy is self-contained -- ``apairo
status`` on it reports exactly the exported channels, not the source's.

v1 scope -- **structural subset, asynchronous family only**: whole sequences x
whole channels, a pure file copy (optionally hardlinked) plus regenerated
sidecars. Frame-filtered, re-clocked (``synchronize``) or otherwise transformed
views are rejected: reading samples back through the writers (renumbered stems,
re-encoded bytes) is a different regime -- the "materializing export" extension,
not v1.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from apairo.core.config import (
    CALIBRATION_FILE,
    CONFIG_DIR,
    config_exists,
    declaration_exists,
    declaration_path,
    inherited_declaration,
    merge_declared_channels,
    read_config,
    read_declaration,
    safe_config_name,
    write_config,
)
from apairo.core.formats import get_format

# Written first in every export, under .apairo: its sequences, and the entries of
# each. It is what tells an export, which overwrite=True may delete, from any
# other directory, and what was added to it since.
_EXPORT_FILE = "export.yaml"


def export_dataset(
    view,
    dest: str | Path,
    *,
    overwrite: bool = False,
    link: bool = False,
) -> Path:
    """Copy *view*'s sequences x channels into *dest* as a new self-contained root.

    See :meth:`~apairo.core.abstract_dataset.AbstractDataset.export` for the
    public contract. *view* is a ``RawDataset`` (root or single sequence),
    optionally narrowed by ``filter_sequences`` and by the channel set passed to
    its constructor.
    """
    from apairo.core.filtered_view import FilteredView
    from apairo.core.root_sequence import RootSequenceMixin
    from apairo.dataset.raw import RawDataset

    # 1. Walk to the concrete on-disk dataset through structural wrappers only.
    #    filter_sequences yields a FilteredView; everything else (synchronize,
    #    cache, window, select, concat) changes the frames or the clock and is
    #    out of the v1 file-copy regime.
    node = view
    filters: list[FilteredView] = []
    while isinstance(node, FilteredView):
        filters.append(node)
        node = node._parent
    # `synchronous` is the class-level async marker (False for the RawDataset
    # family); the `is_synchronous` property is per-instance and reads True on a
    # root, which has no top-level clock -- each sub-sequence carries its own.
    if not isinstance(node, RootSequenceMixin) or getattr(node, "synchronous", True):
        raise ValueError(
            f"export() copies the asynchronous RawDataset family and its "
            f"filter_sequences views only; got {type(view).__name__}. A "
            f"re-clocked (synchronize), cached, windowed, channel-selected or "
            f"concatenated view must be persisted through the materializing "
            f"export path (not in v1). Select channels by constructing "
            f"RawDataset(root, keys=[...])."
        )
    src = node
    if any(getattr(v, "_pipeline", None) for v in (node, *filters)):
        raise ValueError(
            "export() copies the stored files, so the transform() registered on "
            "this dataset would be lost. Export the dataset without it, or store "
            "its result as a channel first (run_preprocess)."
        )
    root = Path(src.root_dir)
    keys = list(src.keys)
    seq_ids = sorted({str(s) for s in view.frame_sequence_ids})
    if not seq_ids:
        raise ValueError("Nothing to export: the view selects no sequences.")

    # 2. Whole sequences x whole channels only. Rebuild the canonical structural
    #    subset and require the view to match it frame for frame -- a frame left
    #    out, repeated or moved fails here rather than silently copying wrong data.
    declare = getattr(src, "_declare", None)
    declare_base = getattr(src, "_declare_base", None)
    canonical = RawDataset(root, keys=keys, declare=declare, declare_base=declare_base)
    canonical_view = canonical.filter_sequences(seq_ids) if src._is_root else canonical
    frames = np.arange(len(node))
    for v in reversed(filters):
        frames = frames[v.indices]
    whole = getattr(canonical_view, "indices", np.arange(len(canonical)))
    if len(canonical) != len(node) or not np.array_equal(frames, whole):
        raise ValueError(
            "export() v1 copies whole sequences x whole channels; this view is "
            "frame-filtered. Persist a frame-filtered or transformed view "
            "through the materializing export path (not in v1)."
        )

    # 3. Everything that can refuse the export, before anything is written or
    #    deleted: a refusal leaves a previous export at the destination whole.
    dest = Path(dest).expanduser()
    replace = dest.exists() and any(dest.iterdir())
    if replace and not overwrite:
        raise FileExistsError(
            f"Destination '{dest}' is not empty. Pass overwrite=True to replace it."
        )
    if replace and dest.is_symlink():
        raise ValueError(
            f"export(): the destination '{dest}' is a symbolic link to "
            f"'{dest.resolve()}', which would be deleted. Name that directory "
            f"itself if it is the one to replace."
        )
    src_seq_dirs = (
        {s._sequence_dir.name: s._sequence_dir for s in src.sequences}
        if src._is_root
        else {src._sequence_dir.name: src._sequence_dir}
    )
    declared = {
        seq: _effective_channels(d, declare, declare_base)
        for seq, d in src_seq_dirs.items()
    }
    _refuse_overlap(root, src_seq_dirs, declared, dest, replace=replace)
    if replace:
        _refuse_unless_export(dest)
    selected = set(keys)
    plans = {
        seq_id: _plan_sequence(
            src_seq_dirs[seq_id],
            selected,
            declared[seq_id],
            link=link,
            declare=declare,
            declare_base=declare_base,
            source_root=root,
        )
        for seq_id in seq_ids
    }

    # 4. overwrite REPLACES: clear the destination so stale sequences from a
    #    prior export cannot survive and re-enter the regenerated manifest. A
    #    genuine incremental 'update' mode belongs in a separate, explicit option.
    if replace:
        shutil.rmtree(dest)
    (dest / CONFIG_DIR).mkdir(parents=True, exist_ok=True)
    (dest / CONFIG_DIR / _EXPORT_FILE).write_text(
        yaml.safe_dump(
            {"version": 1, "sequences": {s: p.entries() for s, p in plans.items()}}
        ),
        encoding="utf-8",
    )
    for seq_id, plan in plans.items():
        _export_sequence(src_seq_dirs[seq_id], dest / seq_id, plan, link=link)

    # 5. Root manifest (always a root output, even for a single sequence).
    name = getattr(src, "name", None) if src._is_root else None
    RawDataset._write_manifest(dest, name=name)
    return dest


def _refuse_unless_export(dest: Path) -> None:
    """``overwrite=True`` deletes the destination: only an export may go that
    way, and only while it holds nothing, at its top level or that of a
    sequence, beside what export() wrote."""
    marker = dest / CONFIG_DIR / _EXPORT_FILE
    try:
        written = yaml.safe_load(marker.read_text(encoding="utf-8"))["sequences"]
        known = {str(seq): {CONFIG_DIR, *names} for seq, names in written.items()}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError):
        raise FileExistsError(
            f"Destination '{dest}' was not written by export() (no readable "
            f"{CONFIG_DIR}/{_EXPORT_FILE}; exports of apairo 0.11.0 and older have "
            f"none), so overwrite=True does not delete it. Delete it yourself if "
            f"it can go, or choose another directory."
        ) from None
    others = [
        p.name for p in dest.iterdir() if p.name != CONFIG_DIR and p.name not in known
    ]
    for seq, names in known.items():
        if (dest / seq).is_dir():
            others += [
                f"{seq}/{p.name}" for p in (dest / seq).iterdir() if p.name not in names
            ]
    if others:
        raise FileExistsError(
            f"Destination '{dest}' is an export, but holds what export() did not "
            f"write: {', '.join(sorted(others)[:5])}"
            f"{', ...' if len(others) > 5 else ''}. overwrite=True would delete it: "
            f"move it first."
        )


def _effective_channels(
    src_seq: Path, declare: Path | None, declare_base: Path | None
) -> dict:
    """The channels of *src_seq* as the dataset reads them: ``channels.yaml``
    overlaid by the root's, the sequence's and the external declaration, least
    specific first -- the same order the loader applies."""
    channels = (
        read_config(src_seq).get("channels", {}) if config_exists(src_seq) else {}
    )
    base = declare_base or inherited_declaration(src_seq)
    if base is not None:
        channels = merge_declared_channels(channels, read_declaration(base))
    if declaration_exists(src_seq):
        channels = merge_declared_channels(
            channels, read_declaration(declaration_path(src_seq))
        )
    if declare is not None:
        channels = merge_declared_channels(channels, read_declaration(declare))
    return channels


def _refuse_overlap(
    root: Path,
    seq_dirs: dict[str, Path],
    channels: dict[str, dict],
    dest: Path,
    *,
    replace: bool,
) -> None:
    """The destination is cleared when it is replaced, so it may not be the
    source, hold it, or lie inside it: the first two would delete the data being
    exported, the third would export into itself. A sequence, a channel or a
    frame of the source may be a symbolic link: what counts is where the data
    is, for the sequences and channels left out of the export too."""
    dest_real = dest.resolve()

    def refuse_if_held(path: Path) -> Path:
        real = path.resolve()
        if real == dest_real or dest_real in real.parents:
            raise ValueError(
                f"export(): the destination '{dest}' is, or contains, the dataset "
                f"being exported ('{path}'). Choose another directory."
            )
        return real

    dirs = [root, *seq_dirs.values()]
    channel_dirs = [
        seq_dirs[seq] / str(meta.get("directory", real))
        for seq, metas in channels.items()
        for real, meta in metas.items()
    ]
    for path in dict.fromkeys([*dirs, *channel_dirs]):
        if refuse_if_held(path) in dest_real.parents:
            raise ValueError(
                f"export(): the destination '{dest}' is inside the dataset being "
                f"exported ('{path}'): it would be read back as one of its "
                f"sequences. Choose a directory outside it."
            )
    if replace:
        # Whatever else the source links to, declared or not.
        for path in dict.fromkeys(dirs):
            for entry in path.iterdir():
                if entry.is_symlink():
                    refuse_if_held(entry)
        for path in dict.fromkeys(channel_dirs):
            for link in _symlinks(path):
                refuse_if_held(link)


def _symlinks(directory: Path) -> Iterator[Path]:
    """The symbolic links under *directory*, none of them followed."""
    if not directory.is_dir():
        return
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_symlink():
                yield Path(entry.path)
            elif entry.is_dir():
                yield from _symlinks(Path(entry.path))


@dataclass
class _SequencePlan:
    """What the copy of one sequence is made of, settled before any of it is
    written."""

    channels: dict = field(default_factory=dict)  # its channels.yaml
    trees: list[str] = field(default_factory=list)  # channel directories
    files: list[Path] = field(default_factory=list)  # beside them
    clocks: dict[str, np.ndarray] = field(default_factory=dict)  # path: clock

    def entries(self) -> list[str]:
        """What the copy holds at its top level, beside ``.apairo``."""
        paths = [*self.trees, *(f.name for f in self.files), *self.clocks]
        return sorted({Path(p).parts[0] for p in paths})


def _plan_sequence(
    src_seq: Path,
    selected_public: set[str],
    channels: dict,
    *,
    link: bool,
    declare: Path | None = None,
    declare_base: Path | None = None,
    source_root: Path | None = None,
) -> _SequencePlan:
    """Decide the copy of the *selected* channels of one sequence, or refuse it.

    What a declaration (``apairo.yaml``, ``declare=``) says about a channel --
    alias, latency, clock, fields -- is folded into the copy's ``channels.yaml``,
    so the copy reads the same without the declaration."""
    if not channels:
        raise FileNotFoundError(
            f"Source sequence '{src_seq}' has no .apairo/channels.yaml and no "
            f"declaration. Run `apairo init` on the source first."
        )
    # A channel is kept when its REAL directory name OR its alias was selected --
    # the request may name either (the alias request language), so matching only
    # the public/alias name would silently drop a channel opened by its real name.
    keep = {
        real: meta
        for real, meta in channels.items()
        if real in selected_public or meta.get("alias", real) in selected_public
    }
    if not keep:
        raise KeyError(
            f"None of the selected channels {sorted(selected_public)} exist in "
            f"'{src_seq.name}' (has: {sorted(channels)})."
        )

    plan = _SequencePlan()
    # One physical directory may back several channels (a base npys channel and
    # its suffixed sub-channels); copy each unique directory once, whole.
    for real, meta in keep.items():
        directory = safe_config_name(
            meta.get("directory", real), label=f"channel '{real}' directory"
        )
        if _at_top(directory):
            # A container channel (hdf5, zarr) lives beside the other channels,
            # in the sequence directory itself: copy its file, not the sequence.
            plan.files += _container_files(src_seq, real, meta)
        elif directory not in plan.trees:
            if not (src_seq / directory).is_dir():
                raise FileNotFoundError(
                    f"Channel directory not found: {src_seq / directory}"
                )
            plan.trees.append(directory)

    for real, meta in keep.items():
        entry = dict(meta)
        _plan_clock(src_seq, real, entry, channels, keep, plan, declare, declare_base)
        # Drop provenance pointing outside the exported subset so verify_config
        # stays clean; keep it when the referenced channel travels along too.
        if "sources" in entry:
            kept_sources = [
                s for s in entry["sources"] if _real_name(s, channels) in keep
            ]
            if kept_sources:
                entry["sources"] = kept_sources
            else:
                entry.pop("sources", None)
        plan.channels[real] = entry

    top = (source_root or src_seq).resolve()
    _check_links((f for f in plan.files if f.is_symlink()), top, link=link)
    for directory in plan.trees:
        _check_links(_symlinks(src_seq / directory), top, link=link)
    return plan


def _export_sequence(
    src_seq: Path, dst_seq: Path, plan: _SequencePlan, *, link: bool
) -> None:
    """Copy one sequence as *plan* says and write its channels.yaml."""
    dst_seq.mkdir(parents=True, exist_ok=True)
    for directory in plan.trees:
        _copy_tree(src_seq / directory, dst_seq / directory, link=link)
    for f in dict.fromkeys(plan.files):
        _copy_file(f, dst_seq / f.name, link=link)
    for name, clock in plan.clocks.items():
        np.savetxt(dst_seq / name, clock)
    write_config(dst_seq, {"version": 1, "channels": plan.channels})

    # calibration.yaml is channel-independent -- copied verbatim. Every other
    # sidecar (a third-party metadata.yaml, the source manifest) is dropped: it
    # describes the source, not the subset.
    src_cal = src_seq / CONFIG_DIR / CALIBRATION_FILE
    if src_cal.exists():
        (dst_seq / CONFIG_DIR).mkdir(exist_ok=True)
        shutil.copy2(src_cal, dst_seq / CONFIG_DIR / CALIBRATION_FILE)


def _at_top(directory: str) -> bool:
    return directory in (".", "")


def _real_name(name: str, channels: dict) -> str:
    """The channel *name* designates: itself, or the one it is the alias of."""
    if name in channels:
        return name
    return next((k for k, m in channels.items() if m.get("alias") == name), name)


def _plan_clock(
    src_seq: Path,
    real: str,
    entry: dict,
    channels: dict,
    keep: dict,
    plan: _SequencePlan,
    declare: Path | None,
    declare_base: Path | None,
) -> None:
    """Make channel *real* of the copy read the clock it has in the source.

    In the order loading looks: a ``key``; the ``timestamps.txt`` of its
    directory, copied with it; the clock it borrows (``timestamps_from``). A
    borrowed clock stays borrowed when its source is exported too. Otherwise it
    is written down as the source reads it, its latency taken off, so that the
    channel is self-contained."""
    directory = str(entry.get("directory", real))
    top = _at_top(directory)
    if entry.get("latency") is None and (
        entry.get("suffix") or entry.get("array_file")
    ):
        # A sub-channel takes the latency of the channel owning its directory:
        # written down when that one stays behind.
        for name, meta in channels.items():
            if Path(str(meta.get("directory", name))) == Path(directory) and not (
                meta.get("suffix") or meta.get("array_file")
            ):
                if name not in keep and meta.get("latency") is not None:
                    entry["latency"] = meta["latency"]
                break
    key = entry.get("key")
    sidecar = (
        key["file"]
        if isinstance(key, dict) and "file" in key
        else None
        if key
        else "timestamps.txt"
    )
    own = bool(key)
    if sidecar and (src_seq / directory / sidecar).is_file():
        own = True
        if top:  # a directory of its own is copied with its clock
            plan.files.append(src_seq / sidecar)
    ts_from = entry.get("timestamps_from")
    if ts_from is None:
        return
    source = _real_name(ts_from, channels)
    if source in keep:
        return
    entry.pop("timestamps_from")
    if own or source not in channels:
        return
    clock = _clock_of(src_seq, ts_from, declare, declare_base)[ts_from]
    # The directory's timestamps.txt is read by every channel stored in it: only
    # for one clock, the same for all.
    same_directory = [
        m
        for k, m in keep.items()
        if Path(str(m.get("directory", k))) == Path(directory) and not m.get("key")
    ]
    if all(
        _real_name(m.get("timestamps_from", ""), channels) == source
        for m in same_directory
    ):
        name = "timestamps.txt"
    else:
        name = f"{real.replace('/', '_')}.timestamps"
        entry["key"] = {"file": name}
    plan.clocks[str(Path(directory) / name)] = clock


def _clock_of(
    src_seq: Path, channel: str, declare: Path | None, declare_base: Path | None
) -> dict:
    """``{channel: clock}`` of *channel* as the source sequence reads it."""
    from apairo.dataset.raw import RawDataset

    ds = RawDataset(src_seq, keys=[channel], declare=declare, declare_base=declare_base)
    return {k: np.asarray(v, dtype=np.float64) for k, v in ds.timestamps.items()}


def _check_links(links: Iterable[Path], root: Path, *, link: bool) -> None:
    """Refuse a symbolic link the copy would stumble on: one that leads nowhere
    and, with link=True, which hardlinks a symlinked file to its target, one that
    resolves outside the source root -- an export never shares a private file."""
    for f in links:
        if link and not f.resolve().is_relative_to(root):
            raise ValueError(
                f"export(link=True): '{f}' is a symbolic link to "
                f"'{f.resolve()}', outside the source root '{root}'. "
                f"Export without link=True to copy its content, or "
                f"replace the link by the file."
            )
        if not f.exists():
            raise FileNotFoundError(
                f"export(): '{f}' is a symbolic link to '{f.resolve()}', "
                f"which does not exist. Remove or repair it."
            )


def _container_files(src_seq: Path, real: str, meta: dict) -> list[Path]:
    """The file(s) a ``directory: "."`` channel reads: its ``array_file``, else
    every data file its format finds in the sequence directory."""
    pattern = meta.get("array_file")
    if pattern:
        files = [p for p in sorted(src_seq.glob(pattern)) if p.is_file()]
    else:
        files = list(get_format(meta["loader"]).data_files(src_seq))
    if not files:
        raise FileNotFoundError(
            f"Channel '{real}': no data file found in {src_seq}"
            + (f" matching '{pattern}'." if pattern else ".")
        )
    return files


def _copy_tree(src_dir: Path, dst_dir: Path, *, link: bool) -> None:
    copy_function = _link_or_copy if link else shutil.copy2
    shutil.copytree(src_dir, dst_dir, copy_function=copy_function, dirs_exist_ok=True)


def _copy_file(src: Path, dst: Path, *, link: bool) -> None:
    (_link_or_copy if link else shutil.copy2)(str(src), str(dst))


def _link_or_copy(src: str, dst: str) -> None:
    """Hardlink *src* to *dst*; fall back to a copy across filesystems.

    Hardlinks share inodes, so exported frames are near-free and immutable-safe;
    editing a linked file in place would touch the source, but apairo frames are
    write-once (:class:`~apairo.writer.ChannelWriter` replaces a shared file
    instead of rewriting it). A symbolic link is followed to its target, as the
    copy does, so the export never holds a link that dangles or leaves it."""
    try:
        os.link(os.path.realpath(src), dst)
    except OSError:
        shutil.copy2(src, dst)
