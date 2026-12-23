"""RawDataset -- generic loader for apairo raw datasets (``channels.yaml``-driven).

Loads any dataset laid out as one subdirectory per channel with a
``.apairo/channels.yaml`` describing each channel's loader -- the layout produced
by tools like ``apairo-extractor``.  No structural profile is needed:
``channels.yaml`` is the single source of truth, so multi-rate channels and any
loader format (``npy``, ``npys``, ``bin``, ``img``, ``zarr``) load correctly.

It is the *profile-free* member of the asynchronous layout family: the on-disk
format comes from :class:`~apairo.dataset.async_layout.AsyncLayoutDataset`, the
multi-sequence root behaviour from
:class:`~apairo.core.root_sequence.RootSequenceMixin`, and -- unlike
:class:`~apairo.dataset.tartan_kitti.TartanKittiDataset` -- it pins *no* channel
set: the channels are whatever ``channels.yaml`` declares.  It mixes in
:class:`~apairo.core.configurable_dataset.ConfigurableDataset`, so derived
channels can be computed with :meth:`run_preprocess` and registered back.

Like the rest of the family it is **asynchronous** (each channel keeps its own
``timestamps.txt``); call :meth:`synchronize` to obtain synchronous frames.

Layout::

    <root>/                         # dataset root
        .apairo/dataset.yaml        # optional: name + sequence order
        seq_a/                      # a sequence
            .apairo/channels.yaml   # channel -> loader
            lidar/  000000.npy ... timestamps.txt
            imu/    imu.npy         timestamps.txt
        seq_b/ ...

Usage::

    ds = RawDataset("/data/my_dataset")          # whole dataset (all sequences)
    ds = RawDataset("/data/my_dataset/seq_a")    # a single sequence
    ds = RawDataset(root, keys=["lidar", "imu"]) # restrict channels
    ds_sync = ds.synchronize(reference="lidar")  # synchronous frames
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from pathlib import Path

from apairo.core.config import (
    CHANNELS_FILE,
    CONFIG_DIR,
    ConfigError,
    config_exists,
    config_lock,
    declaration_exists,
    declaration_path,
    inherited_declaration,
    read_config,
    read_declaration,
    read_manifest,
    safe_config_name,
    write_manifest,
)
from apairo.core.configurable_dataset import ConfigurableDataset
from apairo.core.formats import detect_format
from apairo.core.profiled_dataset import _natural_key
from apairo.core.root_sequence import RootSequenceMixin
from apairo.dataset.async_layout import AsyncLayoutDataset
from apairo.dataset.async_layout.dataset import (
    NoNewChannels,
    _bare_channel_entries,
    _declared_key_channels,
    _detect_loader,
    _suffix_channel_entries,
    one_warning_per_root,
)
from apairo.dataset.registry import resolve_declaration
from apairo.utils.files import get_files

_MANIFEST_FILE = "dataset.yaml"


def _visible_dirs(path: Path) -> list[Path]:
    """The sub-directories of *path* that can be a sequence or a channel, in
    natural order: not hidden, and readable (a disk's ``lost+found`` is not)."""
    dirs = []
    for d in path.iterdir():
        if d.name.startswith("."):
            continue
        try:
            if d.is_dir():
                next(d.iterdir(), None)
                dirs.append(d)
        except OSError:
            continue
    return sorted(dirs, key=_natural_key)


def _declarations(d: Path, *declares: str | Path | None) -> Iterator[tuple[str, dict]]:
    """``(channel, entry)`` of every declaration that applies to *d*: its own
    ``apairo.yaml``, then *declares*. A broken file is skipped: loading reports
    it."""
    own = declaration_path(d) if declaration_exists(d) else None
    for decl in (own, *declares):
        if decl is None:
            continue
        try:
            yield from read_declaration(decl).items()
        except (ValueError, OSError):
            continue


def _declares_dir_in(d: Path, *declares: str | Path | None) -> bool:
    """Does a declaration read a channel directory under *d* (``lidar``, or
    nested: ``lidar/data``)? ``directory: "."`` is a file at the top of *d*:
    see :func:`_declares_file_in`."""
    for key, meta in _declarations(d, *declares):
        directory = d / str(meta.get("directory", key))
        if directory.resolve() != d.resolve() and directory.is_dir():
            return True
    return False


def _declares_file_in(d: Path, *declares: str | Path | None) -> bool:
    """Does a declaration find the file it reads (an ``array_file``) in *d*? A
    container recording (one ``.h5`` per demonstration) has no channel directory
    to detect: the declaration is what makes it a sequence."""
    for key, meta in _declarations(d, *declares):
        pattern = meta.get("array_file")
        directory = d / str(meta.get("directory", key))
        if (
            isinstance(pattern, str)
            and directory.is_dir()
            and any(directory.glob(pattern))
        ):
            return True
    return False


def _has_channel_dir(d: Path) -> bool:
    return any(_detect_loader(c) is not None for c in _visible_dirs(d))


def _bare_clock(d: Path, *declares: str | Path | None) -> bool:
    """Do the files lying directly in *d* have a clock: a ``timestamps.txt``, or
    a ``key`` / ``timestamps_from`` for one of them? A file a declaration names
    counts: someone vouched for it."""
    entries = _bare_channel_entries(d)
    if not entries:
        return False
    if (d / "timestamps.txt").exists():
        return True
    if config_exists(d):
        entries = {**entries, **read_config(d).get("channels", {})}
    return any(
        (meta.get("key") or meta.get("timestamps_from"))
        and (
            key in entries
            or (meta.get("directory") == "." and not meta.get("array_file"))
        )
        for key, meta in (*entries.items(), *_declarations(d, *declares))
    ) or _declares_file_in(d, *declares)


def _is_sequence_dir(d: Path, *declares: str | Path | None) -> bool:
    """Can *d*, a sub-directory of a root, be a sequence: initialised, declared,
    or holding channels?"""
    return (
        config_exists(d)
        or declaration_exists(d)
        or _declares_dir_in(d, *declares)
        or _declares_file_in(d, *declares)
        or RawDataset._is_sequence_layout(d)
    )


def directory_role(
    path: Path,
    declare: str | Path | None = None,
    base: str | Path | None = None,
    *,
    registry: bool = True,
) -> str | None:
    """Is *path* a ``"sequence"``, a ``"root"`` of sequences, or neither
    (``None``)? The one rule, for opening, ``init`` and the CLI alike.

    A directory of directories can be read both ways: ``lidar/`` may be a channel
    of *path* or, with ``camera/left/``, ``camera/`` may be a sequence of it. The
    evidence is taken from the strongest to the weakest, the first that holds
    decides:

    1. *path* is initialised (``.apairo/channels.yaml``): a sequence;
    2. a declaration (its ``apairo.yaml``, *declare*, or *base*, the one it
       inherits) reads a directory under it, nested ones included: a sequence;
    3. it has a manifest (``.apairo/dataset.yaml``): a root;
    4. one of its channel directories has its own ``timestamps.txt``: a
       sequence, whatever lies beside it (``camera/left/``, ``debug/dump/``);
    5. a sub-directory is a sequence by itself -- initialised, declared, holding
       channel directories (and not a store a format reads as one channel, such
       as a Zarr group), or files with a clock: a root, whatever lies beside it
       (``calib/K.npy``);
    6. a declaration reads a file lying in it: a sequence;
    7. a declaration reads a file lying in a sub-directory: a root;
    8. it has channel directories or data files, none with a clock: a sequence
       (which loading then refuses, naming the channels);
    9. it is declared at all: a sequence.

    The declarations that apply to a sub-directory are its own, *declare*, and
    the ``apairo.yaml`` of *path*. A directory that cannot be listed counts for
    nothing. Which sub-directories of a root are its sequences:
    :func:`sequence_dirs`.

    *registry* ``False`` ignores 1: ``init`` rebuilding from scratch.
    """
    if registry and config_exists(path):
        return "sequence"
    if _declares_dir_in(path, declare, base):
        return "sequence"
    if (path / CONFIG_DIR / _MANIFEST_FILE).exists():
        return "root"
    subdirs = _visible_dirs(path)
    if any((c / "timestamps.txt").exists() and _detect_loader(c) for c in subdirs):
        return "sequence"
    down = declaration_path(path) if declaration_exists(path) else None
    if any(_is_firm_sequence(d, declare, down) for d in subdirs):
        return "root"
    if _declares_file_in(path, declare, base):
        return "sequence"
    if any(_declares_file_in(d, declare, down) for d in subdirs):
        return "root"
    if RawDataset._is_sequence_layout(path):
        return "sequence"
    if any(_is_sequence_dir(d, declare, down) for d in subdirs):
        return "root"
    if declaration_exists(path) or declare is not None:
        return "sequence"
    return None


def _is_firm_sequence(d: Path, *declares: str | Path | None) -> bool:
    """A sequence by its own marks (evidence 5 of :func:`directory_role`), not
    merely a folder of files, which may be a stray one."""
    return (
        config_exists(d)
        or declaration_exists(d)
        or _declares_dir_in(d, *declares)
        or (_has_channel_dir(d) and not _is_store(d))
        or _bare_clock(d, *declares)
    )


def _is_store(d: Path) -> bool:
    """Is *d* itself the store of one channel (a plugin's Zarr group), whose
    sub-directories are parts of it and not channels? A format claims it that
    finds no data file lying in it."""
    fmt = detect_format(d)
    return fmt is not None and not any(True for _ in fmt.data_files(d))


def sequence_dirs(
    root: Path, declare: str | Path | None = None
) -> tuple[list[Path], list[Path]]:
    """The sequences among the sub-directories of *root* (see
    :func:`directory_role`), in natural order, and the folders left out: beside
    a real sequence, a folder of bare files with no clock (``calib/K.npy``) is
    not one -- it would fail the whole root."""
    base = declaration_path(root) if declaration_exists(root) else None
    found = [d for d in _visible_dirs(root) if _is_sequence_dir(d, declare, base)]
    firm = [
        d
        for d in found
        if _is_firm_sequence(d, declare, base) or _declares_file_in(d, declare, base)
    ]
    if not firm:
        return found, []
    return firm, [d for d in found if d not in firm]


def _names(dirs: list[Path]) -> str:
    shown = ", ".join(f"'{d.name}'" for d in dirs[:3])
    return f"{shown} and {len(dirs) - 3} more" if len(dirs) > 3 else shown


def _warn_unread_groups(path: Path, *declares: str | Path | None) -> None:
    """*path* is read as a sequence: name its sub-directories that hold channels
    no declaration reads (``camera/left``), which detection does not enter."""
    read = {
        str(meta.get("directory", key)).split("/")[0]
        for key, meta in _declarations(path, *declares)
    }
    groups = [
        c
        for c in _visible_dirs(path)
        if c.name not in read and _detect_loader(c) is None and _has_channel_dir(c)
    ]
    if groups:
        warnings.warn(
            f"'{path.name}' is read as one sequence; the channels inside "
            f"{_names(groups)} are not loaded. Declare them in apairo.yaml (e.g. "
            f"directory: {groups[0].name}/<channel>). If these are the sequences "
            f"of a root instead, remove its .apairo/channels.yaml and list them "
            f"under `sequences` in .apairo/dataset.yaml.",
            stacklevel=3,
        )


def bootstrap_channels(sequence_dir: Path, *declares: str | Path | None) -> dict:
    """The channels loading registers for a sequence with no ``.apairo``: one
    per channel directory whose format is detected, its suffixed variants, and
    the tables lying directly in the sequence. *declares* (the inherited and the
    external declaration) name the channels a ``key``/``order`` regex explains.
    Writes nothing: ``check`` reads a directory through it as loading would."""
    sequence_dir = Path(sequence_dir)
    explained = _declared_key_channels(sequence_dir, *declares)
    channels: dict = {}
    for key in sorted(get_files(str(sequence_dir))):
        channel_dir = sequence_dir / key
        loader = _detect_loader(channel_dir)
        if loader is None:
            continue
        channels[key] = {"loader": loader, "kind": "raw"}
        # A declared key/order regex explains this channel's stems (their
        # '_' is part of the name, not a suffix) -- don't fan them out
        # into suffixed sub-channels.
        if key in explained:
            continue
        for suffix, frag in _suffix_channel_entries(channel_dir, loader).items():
            channels[f"{key}_{suffix}"] = {"kind": "raw", **frag}
    channels.update(_bare_channel_entries(sequence_dir))
    return channels


class RawDataset(RootSequenceMixin, AsyncLayoutDataset, ConfigurableDataset):
    r"""Generic ``channels.yaml``-driven dataset; single sequence or dataset root.

    Args:
        directory: A sequence directory or a dataset root directory --
            auto-detected. A directory with no ``.apairo`` is bootstrapped on
            load (loaders inferred from file extensions), so raw data works with
            no manual :meth:`init`.
        keys: Channels to load. ``None`` -> every channel declared in
            ``channels.yaml``.
        declare: Path to a declaration file overlaid onto the channel metadata
            (per channel, per field) -- see
            :class:`~apairo.dataset.async_layout.AsyncLayoutDataset`. On a
            root, the declaration applies to every sequence.

    Example::

        ds = RawDataset(root, keys=["lidar", "imu"])  # whole dataset
        ds.run_preprocess(MyLabeler())                # persisted as a new channel
    """

    def __init__(
        self,
        directory: str | Path,
        keys: list[str] | None = None,
        declare: str | Path | None = None,
        declare_base: str | Path | None = None,
    ) -> None:
        path = Path(directory)
        declare = resolve_declaration(declare)  # a file, or a shipped name
        # Consulted by _bootstrap_config (which runs before super().__init__).
        self._declare = declare
        self._declare_base = declare_base

        # A directory with no .apairo is bootstrapped on the spot, so raw data
        # needs no manual init().
        inherited = declare_base or inherited_declaration(path)
        role = directory_role(path, declare, inherited)
        if role is None:
            raise FileNotFoundError(
                f"'{path}' is neither a sequence (no recognizable channel "
                f"sub-directories) nor a dataset root (no sequence sub-directories)."
            )

        if role == "sequence":
            self._is_root = False
            self._sequence_dir = path
            self._name = path.name
            # A sequence opened standalone inherits its root's apairo.yaml --
            # same contract whether entered from the root or directly.
            declare_base = self._declare_base = inherited
            if not config_exists(path):
                _warn_unread_groups(path, declare, inherited)
                self._load_or_create_config(path)
            super().__init__(
                path, keys=keys, declare=declare, declare_base=declare_base
            )
        else:
            self._init_raw_root(path, keys, declare)

    # ------------------------------------------------------------------ init

    @classmethod
    def register_channel(
        cls,
        sequence_dir: str | Path,
        key: str,
        loader: str,
        *,
        timestamps_from: str | None = None,
        sources: list[str] | None = None,
        recipe: str | None = None,
        frame_order: int | None = None,
        sync: dict | None = None,
    ) -> None:
        """:meth:`ConfigurableDataset.register_channel`, on a sequence that may
        never have been opened: see :meth:`_seed_registry`."""
        cls._seed_registry(sequence_dir)
        super().register_channel(
            sequence_dir,
            key,
            loader,
            timestamps_from=timestamps_from,
            sources=sources,
            recipe=recipe,
            frame_order=frame_order,
            sync=sync,
        )

    @classmethod
    def _seed_registry(cls, sequence_dir: str | Path) -> None:
        """Before a first registration, write the registry that opening would
        write. ``channels.yaml`` is the whole list of what loading opens: made
        of the registered channel alone, it would hide the raw ones."""
        path = Path(sequence_dir)
        if config_exists(path) or not path.is_dir():
            return
        ds = object.__new__(cls)  # not opened: it may hold no data yet
        ds._declare_base = inherited_declaration(path)
        ds._load_or_create_config(path)

    @classmethod
    def init(  # type: ignore[override]  # root-aware variant, intentionally different keywords
        cls,
        directory: str | Path,
        *,
        merge: bool = False,
        overwrite: bool = False,
        name: str | None = None,
        declare: str | Path | None = None,
    ) -> Path:
        """Write the ``.apairo`` sidecar(s) by scanning *directory*. Root-aware.

        A **sequence** directory (its sub-directories hold data files) gets a
        ``.apairo/channels.yaml`` with loaders inferred per channel. A **root**
        directory (its sub-directories are sequences) gets each sequence
        initialised, then a ``.apairo/dataset.yaml`` manifest (name + sequence
        order + channel union).

        Args:
            directory: Sequence or dataset-root directory (auto-detected).
            merge: Add newly detected channels without touching existing ones.
            overwrite: Discard existing ``.apairo`` and rebuild from scratch.
                Never touches an ``apairo.yaml`` declaration.
            name: Dataset name for the root manifest (default: directory name).
            declare: External declaration file the scan should respect (the
                in-tree ``apairo.yaml`` is always read). On a root it applies
                to every sequence.

        Returns:
            Path of the file written -- ``channels.yaml`` for a sequence, or
            ``dataset.yaml`` for a root.
        """
        path = Path(directory)
        declare = resolve_declaration(declare)  # a file, or a shipped name
        role = directory_role(
            path, declare, inherited_declaration(path), registry=not overwrite
        )
        if declare is None:
            # The effective declaration drives the scan: a root's own
            # apairo.yaml for its sequences, the parent's for a sequence
            # initialised standalone.
            if role == "sequence":
                declare = inherited_declaration(path)
            else:
                declare = declaration_path(path) if declaration_exists(path) else None

        nothing = FileNotFoundError(
            f"'{path}' has no channels and no sequence sub-directories to "
            f"initialise. Point init at a sequence or a dataset root."
        )
        if role == "sequence":
            if not config_exists(path):
                _warn_unread_groups(path, declare)
            try:
                AsyncLayoutDataset.init(
                    path, overwrite=overwrite, merge=merge, declare=declare
                )
            except NoNewChannels:
                # Loading through an external declaration leaves an empty
                # registry: that is no channel, not an up-to-date one.
                if read_config(path).get("channels") or any(
                    True for _ in _declarations(path, declare)
                ):
                    raise
                raise nothing from None
            return path / CONFIG_DIR / CHANNELS_FILE

        seq_dirs, _ = sequence_dirs(path, declare)
        if not seq_dirs:
            raise nothing
        for d in seq_dirs:
            try:
                AsyncLayoutDataset.init(
                    d, overwrite=overwrite, merge=merge, declare=declare
                )
            except (FileExistsError, ValueError):
                # Already initialised (no overwrite/merge), or merge found
                # nothing new -- either way the sequence is ready. Idempotent.
                pass
        if overwrite:
            # A registry left by an earlier reading of this root as a sequence
            # would keep it one.
            (path / CONFIG_DIR / CHANNELS_FILE).unlink(missing_ok=True)
        return cls._write_manifest(path, name=name)

    @staticmethod
    def _is_sequence_layout(path: Path) -> bool:
        """True when *path*'s own sub-directories include a recognizable channel,
        or when *path* has no sub-directory and holds data files itself -- a
        channel directory (or a folder of tables) opened as a dataset of its own."""
        return any(_detect_loader(d) is not None for d in _visible_dirs(path)) or bool(
            _bare_channel_entries(path)
        )

    @classmethod
    def _write_manifest(cls, root: str | Path, *, name: str | None = None) -> Path:
        """(Re)write ``<root>/.apairo/dataset.yaml`` from the sequences on disk.

        Without *name*, the manifest's existing name is kept, else the
        directory's own name (``.`` resolved)."""
        root = Path(root)
        sequences = sorted(
            (d.name for d in _visible_dirs(root) if config_exists(d)),
            key=lambda n: _natural_key(Path(n)),
        )
        channels: dict = {}
        for seq in sequences:
            for key, meta in read_config(root / seq).get("channels", {}).items():
                channels.setdefault(key, {"kind": meta.get("kind", "raw")})

        with config_lock(root):
            try:
                existing = read_manifest(root)
            except ConfigError:
                existing = {}  # an unreadable manifest is rewritten
            return write_manifest(
                root,
                {
                    **existing,  # the class, and fields apairo does not know
                    "version": 1,
                    "name": name or existing.get("name") or root.resolve().name,
                    "sequences": sequences,
                    "channels": channels,
                },
            )

    # ------------------------------------------------------------------ root

    def _init_raw_root(
        self,
        root: Path,
        keys: list[str] | None,
        declare: str | Path | None = None,
    ) -> None:
        manifest = read_manifest(root)
        self._name = manifest.get("name", root.name)

        # The root's own apairo.yaml propagates to every sequence, below the
        # sequence's own file; an explicit declare= keeps the top slot.
        base = declaration_path(root) if declaration_exists(root) else None

        # Sequence order: manifest order if given, else sorted discovery.
        if manifest.get("sequences"):
            listed = manifest["sequences"]
            if not isinstance(listed, list) or not all(
                isinstance(s, str) for s in listed
            ):
                raise ConfigError(
                    f"{root / CONFIG_DIR / _MANIFEST_FILE}: 'sequences' must be a "
                    f"list of directory names, got {listed!r}."
                )
            # Names from a file that may have come with the dataset: a sequence
            # is a directory of this root, never a path out of it.
            for s in listed:
                if not (
                    root / safe_config_name(s, label="dataset.yaml sequence")
                ).is_dir():
                    raise ConfigError(
                        f"{root / CONFIG_DIR / _MANIFEST_FILE}: sequence {s!r} is "
                        f"listed but is not a directory of {root}. Remove it from "
                        f"'sequences' or restore the directory."
                    )
            # Listed: a sequence even when nothing but the list says so.
            seq_dirs = [
                d for s in listed if _is_sequence_dir(d := root / s, declare, base)
            ]
        else:
            seq_dirs, left_out = sequence_dirs(root, declare)
            if left_out:
                warnings.warn(
                    f"{_names(left_out)} in '{root.name}' not read as a sequence: "
                    f"no channel directory, and no clock (timestamps.txt, or a "
                    f"declared `key`) for the files. If it is one, declare its "
                    f"clock in an apairo.yaml; else `apairo init` lists the "
                    f"sequences and silences this.",
                    stacklevel=3,
                )
        if not seq_dirs:
            raise FileNotFoundError(f"No sequences found under '{root}'.")

        # type(self) so a profiled subclass (e.g. TartanKittiDataset) builds
        # sequences of its own kind, keeping its channel profile.
        def open_sequence(d: Path) -> RawDataset:
            if directory_role(d, declare, base) == "root":
                raise ValueError(
                    f"'{d.name}' holds channels, none with a clock, beside "
                    f"directories that hold channels of their own: it reads as a "
                    f"root, not as a sequence of '{root}'."
                )
            return type(self)(d, keys=keys, declare=declare, declare_base=base)

        try:
            with one_warning_per_root(len(seq_dirs)):
                super()._init_root(root, seq_dirs, open_sequence, build_index=True)
        except (ValueError, KeyError) as exc:
            if keys is not None:  # a mistyped key is not a detection failure
                raise
            names = ", ".join(d.name for d in seq_dirs[:3])
            exc.add_note(
                f"'{root}' was read as a root of {len(seq_dirs)} sequences ({names}"
                f"{', ...' if len(seq_dirs) > 3 else ''}). If it is one sequence "
                f"whose channels sit in sub-folders (<sensor>/data), declare it as "
                f"one: an apairo.yaml in it, or declare=, naming each channel's "
                f"`loader` and `directory` (e.g. directory: lidar/data)."
            )
            raise

    # ------------------------------------------------------------------ hooks

    def _single_available(self) -> frozenset:
        # Declared channels absent from this sequence (a root's union
        # declaration) are not available here -- intersect with what is on disk.
        return frozenset(self._profile) & frozenset(self._files)

    def _set_single_keys(self, keys) -> None:
        if keys == "all":
            keys = sorted(self._profile)
        # Delegate to the layout base's setter (validates + re-inits loaders).
        AsyncLayoutDataset.keys.fset(self, list(keys))  # type: ignore[attr-defined]  # class-level property object

    # ------------------------------------------------------------------ public

    @property
    def name(self) -> str:
        """Dataset name (manifest ``name``, else the directory name)."""
        return self._name

    # ------------------------------------------------------------------ helpers

    def derived_path(self, idx: int, key: str, ext: str) -> Path:
        # On a root, route the global index to the sub-sequence it belongs to
        # (each sub-sequence has its own ``_sequence_dir``); a root has none.
        if self._is_root:
            seq_idx, local_idx = self._locate(idx)
            return self._sequences[seq_idx].derived_path(local_idx, key, ext)
        return self._sequence_dir / key / f"{idx:06d}.{ext}"

    def _bootstrap_config(self, sequence_dir: Path) -> dict:
        """ConfigurableDataset hook: detect raw channels when .apairo is absent."""
        channels = bootstrap_channels(
            sequence_dir,
            getattr(self, "_declare_base", None),
            getattr(self, "_declare", None),
        )
        return {"version": 1, "channels": channels}
