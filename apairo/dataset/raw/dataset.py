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

from pathlib import Path

import yaml

from apairo.core.config import (
    CHANNELS_FILE,
    CONFIG_DIR,
    ConfigError,
    config_exists,
    declaration_exists,
    declaration_path,
    inherited_declaration,
    read_config,
    read_declaration,
    safe_config_name,
)
from apairo.core.configurable_dataset import ConfigurableDataset
from apairo.core.profiled_dataset import _natural_key
from apairo.core.root_sequence import RootSequenceMixin
from apairo.dataset.async_layout import AsyncLayoutDataset
from apairo.dataset.async_layout.dataset import (
    _bare_channel_entries,
    _declared_key_channels,
    _detect_loader,
    _suffix_channel_entries,
)
from apairo.dataset.registry import resolve_declaration
from apairo.utils.files import get_files

_MANIFEST_FILE = "dataset.yaml"


def _read_manifest(root: Path) -> dict:
    """Read ``<root>/.apairo/dataset.yaml`` if present, else ``{}``."""
    # One reader for the manifest: a file that is not YAML or not a mapping is
    # a ConfigError naming it, not an AttributeError further on.
    from apairo.core.config import read_manifest

    return read_manifest(root)


def _declared_files_in(d: Path, declare: str | Path | None) -> bool:
    """Does the external declaration *declare* find, in *d*, the file one of
    its channels reads (an ``array_file`` in the channel's directory)? A
    container recording (one ``.h5`` per demonstration) has no channel
    directory to detect: the declaration is what makes it a sequence."""
    if declare is None:
        return False
    try:
        channels = read_declaration(declare)
    except (ValueError, OSError):
        return False  # loading reports the declaration itself
    for key, meta in channels.items():
        pattern = meta.get("array_file")
        if not isinstance(pattern, str):
            continue
        directory = d / str(meta.get("directory", key))
        if directory.is_dir() and any(directory.glob(pattern)):
            return True
    return False


def _declares_channels_in(d: Path, declare: str | Path | None) -> bool:
    """Does the declaration of *d* (its ``apairo.yaml``, or *declare*) read a
    channel directory under *d*? Then *d* is a sequence."""
    for decl in (declaration_path(d) if declaration_exists(d) else None, declare):
        if decl is None:
            continue
        try:
            channels = read_declaration(decl)
        except (ValueError, OSError):
            continue  # loading reports the declaration itself
        for key, meta in channels.items():
            directory = d / str(meta.get("directory", key))
            # "." is a file at the top (a table, a container): it says nothing
            if directory.resolve() != d.resolve() and directory.is_dir():
                return True
    return False


def _is_dataset_root(path: Path, declare: str | Path | None = None) -> bool:
    """A root has a dataset manifest, or subdirectories that are sequences --
    already initialised (``.apairo``), a bare channel layout to bootstrap, or
    declared (an ``apairo.yaml`` or an external *declare*: a container recording,
    whose channels only a declaration can name, has no channel directory to
    detect)."""
    if (path / CONFIG_DIR / _MANIFEST_FILE).exists():
        return True
    return any(
        _is_sequence_dir(d, declare)
        for d in path.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )


def _is_sequence_dir(d: Path, declare: str | Path | None = None) -> bool:
    """Is *d* a sequence of a root: initialised, declared, or a bare layout?"""
    return (
        config_exists(d)
        or declaration_exists(d)
        or RawDataset._is_sequence_layout(d)
        or _declared_files_in(d, declare)
    )


def _is_firm_sequence(d: Path) -> bool:
    """A sequence by its own marks: initialised, declared, or holding channel
    directories -- not merely a folder of files, which may be a stray one."""
    return (
        config_exists(d)
        or declaration_exists(d)
        or any(
            _detect_loader(c) is not None
            for c in d.iterdir()
            if c.is_dir() and not c.name.startswith(".")
        )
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

        # A sequence loads directly; a bare channel layout (no .apairo) is
        # bootstrapped on the spot, so raw data needs no manual init(). A
        # declaration (in-tree or declare=) also marks a sequence, but only
        # after root detection, so a root carrying a stray apairo.yaml at its
        # top still loads as a root.
        # A root whose manifest or sub-directories already are sequences stays a
        # root even if a stray folder of files sits beside them (calib/K.npy).
        if (
            config_exists(path)
            or _declares_channels_in(path, declare)
            or (
                self._is_sequence_layout(path)
                and not self._holds_sequences(path, declare)
            )
        ):
            is_sequence = True
        elif _is_dataset_root(path, declare):
            is_sequence = False
        elif declaration_exists(path) or declare is not None:
            is_sequence = True
        else:
            raise FileNotFoundError(
                f"'{path}' is neither a sequence (no recognizable channel "
                f"sub-directories) nor a dataset root (no sequence sub-directories)."
            )

        if is_sequence:
            self._is_root = False
            self._sequence_dir = path
            self._name = path.name
            # A sequence opened standalone inherits its root's apairo.yaml --
            # same contract whether entered from the root or directly.
            if declare_base is None:
                declare_base = inherited_declaration(path)
                self._declare_base = declare_base
            if not config_exists(path):
                self._load_or_create_config(path)
            super().__init__(
                path, keys=keys, declare=declare, declare_base=declare_base
            )
        else:
            self._init_raw_root(path, keys, declare)

    # ------------------------------------------------------------------ init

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
        if declare is None:
            # The effective declaration drives the scan: a root's own
            # apairo.yaml for its sequences, the parent's for a sequence
            # initialised standalone.
            if cls._is_sequence_layout(path):
                declare = inherited_declaration(path)
            else:
                declare = declaration_path(path) if declaration_exists(path) else None

        if cls._is_sequence_layout(path) or (
            declare is not None and not _is_dataset_root(path, declare)
        ):
            # A declared directory that is not a root is a sequence too: a
            # container recording has no channel directory to detect.
            AsyncLayoutDataset.init(
                path, overwrite=overwrite, merge=merge, declare=declare
            )
            return path / CONFIG_DIR / CHANNELS_FILE

        seq_dirs: list[Path] = []
        for d in sorted(path.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            if (
                cls._is_sequence_layout(d)
                or declaration_exists(d)
                or _declared_files_in(d, declare)
            ):
                try:
                    AsyncLayoutDataset.init(
                        d, overwrite=overwrite, merge=merge, declare=declare
                    )
                except (FileExistsError, ValueError):
                    # Already initialised (no overwrite/merge), or merge found
                    # nothing new -- either way the sequence is ready. Idempotent.
                    pass
                seq_dirs.append(d)
            elif config_exists(d):
                seq_dirs.append(d)

        if not seq_dirs:
            raise FileNotFoundError(
                f"'{path}' has no channels and no sequence sub-directories to "
                f"initialise. Point init at a sequence or a dataset root."
            )
        return cls._write_manifest(path, name=name)

    @staticmethod
    def _is_sequence_layout(path: Path) -> bool:
        """True when *path*'s own sub-directories include a recognizable channel,
        or when *path* has no sub-directory and holds data files itself -- a
        channel directory (or a folder of tables) opened as a dataset of its own."""
        return any(
            _detect_loader(d) is not None
            for d in path.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ) or bool(_bare_channel_entries(path))

    @staticmethod
    def _holds_sequences(path: Path, declare: str | Path | None = None) -> bool:
        """True when *path* is a root rather than a sequence with a stray folder:
        it has a manifest, or a sub-directory that is a sequence by its own
        marks (initialised, declared, or holding channel directories) -- unless
        its declaration (``apairo.yaml`` or *declare*) reads a directory right
        under it, which makes it a sequence whose channels are nested
        (``camera/left``)."""
        if (path / CONFIG_DIR / _MANIFEST_FILE).exists():
            return True
        if _declares_channels_in(path, declare):
            return False
        return any(
            _is_firm_sequence(d)
            for d in path.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )

    @classmethod
    def _write_manifest(cls, root: str | Path, *, name: str | None = None) -> Path:
        """(Re)write ``<root>/.apairo/dataset.yaml`` from the sequences on disk.

        Without *name*, the manifest's existing name is kept, else the
        directory's own name (``.`` resolved)."""
        root = Path(root)
        if name is None:
            try:
                name = _read_manifest(root).get("name") or None
            except ConfigError:
                name = None  # an unreadable manifest is rewritten below
        sequences = sorted(
            (
                d.name
                for d in root.iterdir()
                if d.is_dir() and not d.name.startswith(".") and config_exists(d)
            ),
            key=lambda n: _natural_key(Path(n)),
        )
        channels: dict = {}
        for seq in sequences:
            for key, meta in read_config(root / seq).get("channels", {}).items():
                channels.setdefault(key, {"kind": meta.get("kind", "raw")})

        manifest = {
            "version": 1,
            "name": name or root.resolve().name,
            "sequences": sequences,
            "channels": channels,
        }
        apairo_dir = root / CONFIG_DIR
        apairo_dir.mkdir(exist_ok=True)
        path = apairo_dir / _MANIFEST_FILE
        with open(path, "w") as f:
            yaml.dump(manifest, f, default_flow_style=False, sort_keys=True)
        return path

    # ------------------------------------------------------------------ root

    def _init_raw_root(
        self,
        root: Path,
        keys: list[str] | None,
        declare: str | Path | None = None,
    ) -> None:
        manifest = _read_manifest(root)
        self._name = manifest.get("name", root.name)

        subdirs = [
            d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")
        ]
        firm = any(_is_firm_sequence(d) for d in subdirs)

        def is_seq(d: Path) -> bool:
            # Beside firm sequences, a folder of bare files (calib/K.npy) is not
            # one: it has no clock and would fail the whole root.
            if firm and not _is_firm_sequence(d):
                return bool(_declared_files_in(d, declare))
            return _is_sequence_dir(d, declare)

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
            seq_dirs = [
                root / safe_config_name(s, label="dataset.yaml sequence")
                for s in listed
                if is_seq(root / safe_config_name(s, label="dataset.yaml sequence"))
            ]
        else:
            seq_dirs = sorted(
                (
                    d
                    for d in root.iterdir()
                    if d.is_dir() and not d.name.startswith(".") and is_seq(d)
                ),
                key=lambda d: _natural_key(Path(d.name)),
            )
        if not seq_dirs:
            raise FileNotFoundError(f"No sequences found under '{root}'.")

        # The root's own apairo.yaml propagates to every sequence, below the
        # sequence's own file; an explicit declare= keeps the top slot.
        base = declaration_path(root) if declaration_exists(root) else None

        # type(self) so a profiled subclass (e.g. TartanKittiDataset) builds
        # sequences of its own kind, keeping its channel profile.
        try:
            super()._init_root(
                root,
                seq_dirs,
                lambda d: type(self)(d, keys=keys, declare=declare, declare_base=base),
                build_index=True,
            )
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
