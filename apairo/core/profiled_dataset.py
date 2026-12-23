from __future__ import annotations

import functools
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from apairo.core.abstract_dataset import AbstractDataset
    from apairo.core.filtered_view import FilteredView
    from apairo.core.sequence_view import SequenceView

import numpy as np

from apairo.core._ops import records
from apairo.core.channel_files import incomplete_message, is_incomplete
from apairo.core.config import (
    CHANNELS_FILE,
    CONFIG_DIR,
    ConfigError,
    config_exists,
    config_lock,
    read_calibration,
    read_config,
    read_manifest,
    safe_config_name,
    write_config,
    write_manifest,
)
from apairo.core.config import (
    remove_channel as _remove_channel,
)
from apairo.core.configurable_dataset import ConfigurableDataset
from apairo.core.formats import Format, get_format
from apairo.core.naming import natural_key as _natural_key
from apairo.core.sample import Sample
from apairo.core.synchronous_dataset import SynchronousDataset
from apairo.loader import DERIVED_LOADERS

_NUMPY_DTYPE: dict[str, type] = {
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "bool": np.bool_,
}

_PROFILES_DIR = Path(__file__).parent.parent / "dataset" / "profiles"

_EXT_TO_LOADER: dict[str, str] = {
    ".bin": "bin",
    ".label": "bin",
    ".npy": "npy",
    ".png": "img",
    ".jpg": "img",
}

_BINARY_EXTS: frozenset[str] = frozenset({".bin", ".label"})

# Loader names that map to a single sequence-level file (one file, N rows).
_SEQUENCE_LOADERS: frozenset[str] = frozenset({"txt_rows"})


@dataclass
class SplitSpec:
    type: str
    files: dict[str, str]  # split_name -> relative path to the lst file


def _parse_splits_spec(raw: dict) -> SplitSpec | None:
    if not raw:
        return None
    split_type = raw.get("type")
    if not split_type:
        return None
    return SplitSpec(
        type=split_type, files={k: v for k, v in raw.items() if k != "type"}
    )


def _apply_lst_filter(ds, frame_filter: set[tuple[str, str]]) -> FilteredView:
    """Return a FilteredView of *ds* keeping only frames in *frame_filter*."""
    seq_ids = ds.frame_sequence_ids
    stems = ds.frame_stems
    mask = np.fromiter(
        ((s, t) in frame_filter for s, t in zip(seq_ids, stems, strict=True)),
        dtype=bool,
        count=len(ds),
    )
    return ds.filter(np.where(mask)[0])


def _read_lst_frame_set(lst_path: Path) -> set[tuple[str, str]]:
    """Parse a .lst split file into a set of (seq_id, stem) pairs.

    Each non-empty line is expected to have space-separated columns; the first
    column is a relative path of the form ``<seq>/<modality_dir>/<stem>.ext``.
    """
    result: set[tuple[str, str]] = set()
    with open(lst_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            first_col = line.split()[0]
            parts = Path(first_col).parts
            seq_id = parts[0]
            stem = Path(parts[-1]).stem
            result.add((seq_id, stem))
    return result


@dataclass
class ModalitySpec:
    ext: str
    dtype: str | None = None
    reshape: list | None = None
    mask: int | None = None
    cast_dtype: str | None = None
    loader: str | None = None
    subpath: list[str] = field(default_factory=list)
    optional: bool = False
    resolved_dtype: type | None = field(default=None, compare=False, repr=False)

    @classmethod
    def from_dict(cls, key: str, d: dict) -> ModalitySpec:
        ext = d.get("ext", "")
        if ext and not ext.startswith("."):
            ext = f".{ext}"
        # ``cast_dtype``: target NumPy dtype for a final ``.astype()`` after
        # loading (e.g. int32 labels -> int64).
        cast_dtype = d.get("cast_dtype")
        return cls(
            ext=ext,
            dtype=d.get("dtype"),
            reshape=d.get("reshape"),
            mask=d.get("mask"),
            cast_dtype=cast_dtype,
            loader=d.get("loader"),
            subpath=d.get("subpath", []),
            optional=d.get("optional", False),
            resolved_dtype=_NUMPY_DTYPE.get(cast_dtype) if cast_dtype else None,
        )

    @property
    def is_sequence_file(self) -> bool:
        return self.loader in _SEQUENCE_LOADERS

    def effective_subpath(self, key: str) -> list[str]:
        return self.subpath if self.subpath else [key]


@dataclass
class LayerSpec:
    type: str
    value: str | None = None


def _fixed_layer_parts(layers: list[LayerSpec]) -> list[str]:
    """Directory names of the 'fixed' layers; a fixed layer must carry one."""
    parts = []
    for layer in layers:
        if layer.type == "fixed":
            if layer.value is None:
                raise ValueError("A 'fixed' layout layer must carry a directory name.")
            parts.append(layer.value)
    return parts


def _parse_layers(raw: list) -> list[LayerSpec]:
    result = []
    for item in raw:
        if isinstance(item, str):
            result.append(LayerSpec(type=item))
        elif isinstance(item, dict):
            k, v = next(iter(item.items()))
            result.append(LayerSpec(type=k, value=v))
    return result


class _PerFrameLoader:
    """Wraps a sorted list of per-frame file paths and handles loading."""

    def __init__(self, paths: list[Path], spec: ModalitySpec) -> None:
        self.paths = paths
        self._spec = spec

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> np.ndarray:
        path = self.paths[idx]
        spec = self._spec
        if spec.ext in _BINARY_EXTS:
            arr = np.fromfile(path, dtype=np.dtype(spec.dtype))
            if spec.reshape:
                try:
                    arr = arr.reshape(spec.reshape)
                except ValueError as exc:
                    raise ValueError(
                        f"Cannot reshape '{path}' ({arr.size} value(s)) to "
                        f"{spec.reshape} -- corrupt or truncated file?"
                    ) from exc
            if spec.mask is not None:
                arr &= spec.mask
        else:
            loader_name = spec.loader or _EXT_TO_LOADER.get(spec.ext)
            if loader_name is None or loader_name not in DERIVED_LOADERS:
                raise ValueError(
                    f"No loader for extension '{spec.ext}'. "
                    f"Set 'loader' in the profile or use a supported extension."
                )
            arr = DERIVED_LOADERS[loader_name](path)
            if spec.reshape:
                arr = arr.reshape(spec.reshape)
            if spec.mask is not None:
                arr &= spec.mask
        if spec.resolved_dtype is not None:
            arr = arr.astype(spec.resolved_dtype)
        return arr


def _common_suffix(names: list[str]) -> str:
    first, last = min(names, key=lambda s: s[::-1]), max(names, key=lambda s: s[::-1])
    n = 0
    while n < min(len(first), len(last)) and first[-1 - n] == last[-1 - n]:
        n += 1
    return first[len(first) - n :]


def _check_same_frames(frames: dict[str, list[tuple[str, str]]], root: Path) -> None:
    """Refuse per-frame channels whose files do not name the same frames.

    A synchronous dataset pairs channels by position, so frame ``i`` of every
    channel must be the same capture. Channels may name their files
    differently by a constant suffix (GOOSE: ``..._vls128.bin`` beside
    ``..._goose.label``); once that suffix is set aside the names must agree,
    frame by frame. Channels whose names share nothing (two unrelated naming
    schemes) cannot be compared and are paired by position, as before.
    """
    if len(frames) < 2:
        return
    (ref_key, ref), *others = frames.items()
    for key, names in others:
        if names == ref or len(names) != len(ref):
            continue
        a, b = ref, names
        if not {s for _, s in a} & {s for _, s in b}:
            # No name in common: set each channel's constant suffix aside.
            sa, sb = (
                _common_suffix([s for _, s in a]),
                _common_suffix([s for _, s in b]),
            )
            a = [(q, s[: len(s) - len(sa)]) for q, s in a]
            b = [(q, s[: len(s) - len(sb)]) for q, s in b]
            if a == b or not {s for _, s in a} & {s for _, s in b}:
                continue
        i = next(
            i for i, (x, y) in enumerate(zip(ref, names, strict=True)) if a[i] != b[i]
        )
        raise ValueError(
            f"Channels '{ref_key}' and '{key}' of '{root}' hold the same number "
            f"of frames but not the same frames: frame {i} is "
            f"'{ref[i][1]}' in sequence '{ref[i][0]}' for '{ref_key}' and "
            f"'{names[i][1]}' in '{names[i][0]}' for '{key}'. Pairing them by "
            f"position would give each '{ref_key}' the '{key}' of another frame. "
            f"Remove or complete the unmatched files, or load the channels separately."
        )


class _Sequences(list):
    """The list ``ProfiledDataset.sequences`` returns. Calling it, as when
    ``sequences`` was a method, still gives the list, with a warning."""

    def __call__(self) -> list:
        warnings.warn(
            "ds.sequences is a property since apairo 0.10.1: drop the "
            "parentheses. Calling it will stop working in 1.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        return list(self)


def _loadtxt_2d(path: Path) -> np.ndarray:
    return np.atleast_2d(np.loadtxt(path))


class _FormatFrames:
    """A derived per-frame channel, read through its format: the files grouped
    by directory, each directory opened once by the format's loader with exactly
    the files selected (a split, a filter), in order."""

    def __init__(self, fmt: Format, paths: list[Path], meta: dict) -> None:
        self.paths = paths
        self._fmt = fmt
        self._meta = meta
        self._files: dict[Path, list[str]] = {}
        self._where: list[tuple[Path, int]] = []
        for path in paths:
            names = self._files.setdefault(path.parent, [])
            self._where.append((path.parent, len(names)))
            names.append(path.name)
        self._opened: dict[Path, Any] = {}

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> np.ndarray:
        directory, row = self._where[idx]
        loader = self._opened.get(directory)
        if loader is None:
            loader = self._fmt.open(directory, self._meta, self._files[directory])
            self._opened[directory] = loader
        return np.asarray(loader[row])


class _StackedSequenceLoader:
    """A channel stored as one stacked file per sequence (one row per frame),
    exposed in the dataset's selected global frame order.

    Each per-sequence file holds *all* of that sequence's frames as rows, in the
    sequence's full native order.  ``index[i] = (seq_id, row)`` maps global frame
    ``i`` to its row, so splits/filters/sequence selection stay aligned with the
    per-frame channels -- ``loaders[key][i]`` is frame ``i`` for every channel,
    whatever its on-disk layout.  ``reader`` turns a file into its 2-D array
    (e.g. ``np.load`` for ``.npy``, ``loadtxt`` for ``.txt``); arrays are cached
    per sequence on first access.
    """

    def __init__(self, seq_paths, reader, index, reshape=None) -> None:
        self._seq_paths = dict(seq_paths)
        self._reader = reader
        self._index = list(index)
        self._reshape = reshape
        self._cache: dict = {}

    def _array(self, seq_id):
        arr = self._cache.get(seq_id)
        if arr is None:
            arr = self._reader(self._seq_paths[seq_id])
            self._cache[seq_id] = arr
        return arr

    @property
    def paths(self) -> list:
        return list(self._seq_paths.values())

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> np.ndarray:
        seq_id, row = self._index[idx]
        value = self._array(seq_id)[row]
        value = value.reshape(self._reshape) if self._reshape is not None else value
        # Copy: _array caches the per-sequence array for the loader's lifetime, so
        # returning a view lets an in-place transform corrupt the cache.
        return value.copy()


class ProfiledDataset(SynchronousDataset, ConfigurableDataset):
    """Synchronous dataset driven by a YAML structural profile.

    Subclasses declare a `_profile` class attribute pointing to a YAML file
    (relative to `apairo/dataset/profiles/` or an absolute path).  The profile
    describes the directory layout, file extensions, dtypes, and any type
    transformations.  All file discovery, loading, split filtering, and derived
    key resolution are handled automatically.

    Example:
        Minimal subclass::

            class MyDataset(ProfiledDataset):
                _profile = "my_dataset.yaml"

        Usage::

            ds = MyDataset("/data/my_dataset", keys=["lidar", "labels"], split="train")
            sample = ds[0]
            # sample.data["lidar"]  -> np.ndarray
            # sample.data["labels"] -> np.ndarray

    Attributes:
        available_keys: Frozenset of key names declared in the profile.
            Populated at class definition time from the YAML file.

    See Also:
        `YAML Profiles <https://apairo-robotics.github.io/apairo/datasets/yaml-profiles/>`_
        for the full profile specification.
    """

    _profile: str

    # Old argument name -> current one, for ds.run_preprocess() reopening.
    _deprecated_open_kwargs = {"sequence_ids": "sequences"}

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        profile_attr = cls.__dict__.get("_profile")
        if profile_attr:
            p = Path(profile_attr)
            profile_path = p if p.is_absolute() else _PROFILES_DIR / p
            if profile_path.exists():
                with open(profile_path, encoding="utf-8") as f:
                    raw = yaml.safe_load(f)
                cls.available_keys = frozenset(raw.get("modalities", {}).keys())

    def _load_profile(self, root_dir: str | Path) -> dict:
        """Parse the ``_profile`` YAML into modality/layer geometry and set
        ``_root``.  Shared by :meth:`__init__` and :meth:`init` -- the latter
        needs the profile geometry without discovering files."""
        profile_path = (
            Path(self._profile)
            if Path(self._profile).is_absolute()
            else _PROFILES_DIR / self._profile
        )
        with open(profile_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        self._modalities: dict[str, ModalitySpec] = {
            k: ModalitySpec.from_dict(k, v) for k, v in raw["modalities"].items()
        }
        self._layers: list[LayerSpec] = _parse_layers(raw["layers"])

        layer_types = [layer.type for layer in self._layers]
        self._modality_layer_idx: int = layer_types.index("modality")
        seq_idx = (
            layer_types.index("sequence")
            if "sequence" in layer_types
            else len(self._layers) - 1
        )
        self._seq_depth: int = len(self._layers) - seq_idx
        self._seq_layer_idx: int = seq_idx
        self._has_sequence_layer: bool = "sequence" in layer_types
        # Split spec is structural (lives in the profile) -- resolve it here so
        # the profile geometry is fully described without file discovery (used by
        # init/inventory, not only __init__).
        self._splits_spec: SplitSpec | None = _parse_splits_spec(raw.get("splits", {}))
        # A dataset-level clock declaration (the clock's origin is dataset-
        # specific -- see _collect_frame_clock). Structural, so set here.
        self._clock_spec: dict | None = raw.get("clock")

        self._root = Path(root_dir)
        return raw

    @classmethod
    def init(
        cls,
        directory: str | Path,
        *,
        merge: bool = False,
        overwrite: bool = False,
        name: str | None = None,
    ) -> Path:
        """Write ``.apairo/channels.yaml`` from the dataset profile.

        Maps the profile's canonical channel names onto the raw directories
        present on disk (e.g. ``os1_cloud_node_kitti_bin`` -> ``lidar``).  One
        config at *directory* covers every sequence the profile spans.

        Preprocessed channels are *not* auto-registered: after init, inspect
        :meth:`unregistered_channels` (the CLI prints them) and declare the ones
        you want with :meth:`register_channel`.

        Args:
            directory: Dataset root directory.
            merge: Add profile channels to an existing config, leaving channels
                already declared untouched.
            overwrite: Discard any existing ``.apairo`` and rebuild from scratch.
            name: Dataset name recorded in the root manifest
                (``.apairo/dataset.yaml``); defaults to the directory name.

        Returns:
            Path of the written ``channels.yaml`` (the manifest
            ``dataset.yaml``, recording the dataset class, is written alongside).
        """
        if overwrite and merge:
            raise ValueError("overwrite and merge are mutually exclusive.")

        self = cls.__new__(cls)
        self._load_profile(directory)
        root = Path(directory)

        config = self._bootstrap_config(root)
        if not config["channels"]:
            raise FileNotFoundError(
                f"No {cls.__name__} profile channels found under '{root}'."
            )

        if config_exists(root) and not overwrite:
            if not merge:
                raise FileExistsError(
                    f"{root / CONFIG_DIR} already exists -- pass overwrite to "
                    f"rebuild or merge to add profile channels."
                )
            existing = read_config(root)
            channels = dict(existing.get("channels", {}))
            for key, meta in config["channels"].items():
                channels.setdefault(key, meta)
            config = {
                **existing,
                "version": existing.get("version", 1),
                "channels": channels,
            }
            config.pop("removed", None)  # init brings a removed channel back

        write_config(root, config)
        # Record the dataset identity in the root manifest so tooling (e.g.
        # `apairo status`) can dispatch through this profile instead of falling
        # back to the profile-unaware generic reading of channels.yaml.
        manifest = read_manifest(root)
        manifest["class"] = cls.__name__
        if name is not None:
            manifest["name"] = name
        manifest.setdefault("name", root.name)
        write_manifest(root, manifest)
        return root / CONFIG_DIR / CHANNELS_FILE

    def _record_class_in_manifest(self) -> None:
        """Note the dataset class in the root manifest when it is missing, as
        ``init`` does, so ``status`` and ``check`` dispatch through this profile
        for a dataset first opened from Python. A user subclass is noted as
        its first base the CLI can resolve (none: nothing is noted). A
        read-only root is left as it is."""
        from apairo.dataset.registry import find_dataset

        known = [c for c in type(self).__mro__ if find_dataset(c.__name__) is c]
        if not known:
            return
        try:
            if read_manifest(self._root).get("class"):
                return
            with config_lock(self._root):
                manifest = read_manifest(self._root)  # changed meanwhile?
                manifest.setdefault("class", known[0].__name__)
                manifest.setdefault("name", self._root.name)
                write_manifest(self._root, manifest)
        except (OSError, ConfigError):
            pass  # a malformed one is not needed to load: `check` reports it

    @classmethod
    def unregistered_channels(cls, directory: str | Path) -> dict[str, str]:
        """Directories that look like channels but are in neither the profile nor
        the current config -- candidate preprocessed channels.

        Best-effort and report-only: returns ``{name: loader}`` for sub-directories
        at the profile's modality depth that hold loadable files.  Nothing is
        registered; declare the ones you want with :meth:`register_channel`.
        """
        self = cls.__new__(cls)
        self._load_profile(directory)
        root = Path(directory)
        config = read_config(root) if config_exists(root) else {"channels": {}}
        return self._preprocessed_candidates(root, config)

    @classmethod
    def remove_channel(
        cls,
        directory: str | Path,
        key: str,
        *,
        data: bool = False,
        deleted: list[Path] | None = None,
    ) -> dict:
        """Remove a channel, profile-aware (overrides
        :meth:`ConfigurableDataset.remove_channel`).

        A profiled dataset keeps a single ``channels.yaml`` at the root but stores
        each channel's data **per sequence** (e.g. ``Rellis-3D/<seq>/<modality>``),
        so the generic ``root/key`` deletion would miss the sequence directories.
        This drops the (root) declaration and, with ``data=True``, deletes the
        channel's storage in *every* sequence the profile spans.

        Args:
            directory: Dataset root directory.
            key: Channel name to remove (the profile's canonical name).
            data: Also delete the channel's per-sequence data (destructive).
            deleted: When given, the paths actually deleted are appended to it.
        """
        entry = _remove_channel(directory, key, data=False, tombstone=not data)
        if data:
            import shutil

            self = cls.__new__(cls)
            self._load_profile(directory)
            for target in self._channel_storage(key):
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                elif target.exists():
                    target.unlink()
                else:
                    continue
                if deleted is not None:
                    deleted.append(target)
        return entry

    def _channel_storage(self, key: str) -> list[Path]:
        """The channel's on-disk storage across all sequences: the per-sequence
        modality directories (per-frame channels) or the per-sequence stacked
        files (sequence-file channels). Profile geometry only -- safe on a
        partially-built instance."""
        fixed_parts = _fixed_layer_parts(self._layers)
        base = self._root / Path(*fixed_parts) if fixed_parts else self._root
        if not base.is_dir():
            return []
        spec = self._modalities.get(key)
        if spec is None:
            # A preprocessed channel: its data sits in directories named after it.
            return sorted(
                (d for d in base.glob(f"**/{key}") if d.is_dir()), key=_natural_key
            )
        mapped = self._mapped_name(key)
        if spec.is_sequence_file:
            return sorted(base.glob(f"**/{mapped}{spec.ext}"), key=_natural_key)
        return sorted(
            (d for d in base.glob(f"**/{mapped}") if d.is_dir()), key=_natural_key
        )

    @classmethod
    def inventory(cls, directory: str | Path) -> dict:
        """Structural self-description from a root path, without loading data.

        The path-based form of :meth:`describe`: builds the profile geometry
        (no file discovery, no loaders) and reports identity, sequences, channel
        layout, splits and calibration.  Tolerant -- it describes a partial
        dataset without raising, unlike the constructor.  See :meth:`describe`
        for the returned schema.
        """
        self = cls.__new__(cls)
        self._load_profile(directory)
        return self._structure()

    def __init__(
        self,
        root_dir: str | Path,
        keys: list[str] | None = None,
        split: str | None = None,
        sequences: list[str] | None = None,
        *,
        sequence_ids: list[str] | None = None,
    ) -> None:
        self._load_profile(root_dir)

        # ``sequences`` selects which sequences to load (None = all), the
        # symmetric counterpart of ``split``.  ``sequence_ids`` is the deprecated
        # spelling.
        if sequence_ids is not None:
            warnings.warn(
                "ProfiledDataset(..., sequence_ids=...) is deprecated; use "
                "'sequences=' (same meaning: the sequence ids to keep).",
                DeprecationWarning,
                stacklevel=2,
            )
            if sequences is None:
                sequences = sequence_ids

        self._split_filter = split
        self._sequence_ids_filter: frozenset[str] | None = (
            frozenset(sequences) if sequences is not None else None
        )

        # _splits_spec is set by _load_profile (structural, profile-derived).
        self._frame_filter: set[tuple[str, str]] | None = None
        if split is not None:
            self._check_split(split)
        if (
            split is not None
            and self._splits_spec is not None
            and self._splits_spec.type == "lst"
        ):
            lst_rel = self._splits_spec.files.get(split)
            if lst_rel is None:
                available = list(self._splits_spec.files.keys())
                raise ValueError(
                    f"Split '{split}' not declared in profile. Available: {available}"
                )
            self._frame_filter = _read_lst_frame_set(self._root / lst_rel)

        # .apairo is the source of truth: raw channels present + preprocessed channels created.
        config = self._load_or_create_config(self._root)
        channels: dict = config.get("channels", {})
        self._record_class_in_manifest()

        # Aliases: a channel may expose a public ``alias``; requests and
        # ``sample.data`` speak the alias, while file discovery and the profile
        # keep the real channel name. ``to_real`` inverts the table so a
        # requested alias resolves to the directory that backs it. This unifies
        # channel naming across heterogeneous datasets in a single pipeline.
        self._alias_of: dict[str, str] = {
            k: v["alias"] for k, v in channels.items() if v.get("alias")
        }
        for real, alias in self._alias_of.items():
            if alias in channels and alias != real:
                raise ValueError(
                    f"Channel '{real}' is aliased as '{alias}', which is also a "
                    f"channel name in '{self._root}' -- requests for '{alias}' "
                    f"would be ambiguous. Clear it with "
                    f"`apairo alias {real} --remove` or pick another alias."
                )
        to_real = {alias: real for real, alias in self._alias_of.items()}

        if keys is None:
            # The profile decides the default channels, not the snapshot
            # channels.yaml held when it was written: the declared raw channels
            # of the profile, then the modalities present on disk but not yet
            # declared, except those removed on purpose.
            removed = config.get("removed") or []
            defaults = [
                k
                for k, v in channels.items()
                if v.get("kind", "raw") == "raw"
                and k in self._modalities
                and not self._modalities[k].optional
            ]
            defaults += [
                k
                for k in sorted(self.available_keys)
                if k not in channels
                and k not in removed
                and not self._modalities[k].optional
                and self._is_present(self._root, k)
            ]
            keys = [self._alias_of.get(k, k) for k in defaults]
            if not keys:
                from apairo.core.utils.exceptions import KeysEmptyError

                fixed = "/".join(_fixed_layer_parts(self._layers))
                where = f"{self._root}/{fixed}" if fixed else str(self._root)
                raise KeysEmptyError(
                    f"No channel of {type(self).__name__} was found under "
                    f"{where}. The root is the folder that holds "
                    f"{fixed + '/' if fixed else 'the sequences'}; "
                    f"a sequence or a sub-folder is not a root."
                )

        # Normalize each requested key (alias *or* real name) to its real
        # channel name, and remember the public name it is exposed under so the
        # loaders and ``sample.data`` speak the request's language: ask for the
        # alias and everything downstream says the alias; ask for the real name
        # and it says the real name. Default keys speak the alias.
        real_keys = [to_real.get(k, k) for k in keys]
        self._public_of: dict[str, str] = dict(zip(real_keys, keys, strict=True))
        keys = real_keys

        # Classify each requested key.
        raw_keys: list[str] = []
        derived_keys: list[str] = []
        for k in keys:
            ch = channels.get(k)
            if ch is None:
                # Not in .apairo — allow if it is a profile key (raw, not yet scanned).
                if k not in self._modalities:
                    raise KeyError(
                        f"Key '{k}' is not available in '{self._root}'. "
                        f"Available: {sorted(channels)}. "
                        f"Register preprocessed channels with "
                        f"{type(self).__name__}.register_channel()."
                    )
                raw_keys.append(k)
            elif ch.get("kind", "raw") == "raw":
                if k not in self._modalities:
                    raise KeyError(
                        f"Key '{k}' is a raw channel declared in '{self._root}' "
                        f"but not in the {type(self).__name__} profile, which a "
                        f"profiled dataset cannot read. Profile keys: "
                        f"{sorted(self._modalities)}."
                    )
                raw_keys.append(k)
            else:
                derived_keys.append(k)

        self._set_keys(list(keys))
        self._files: dict[str, list[Path]] = {}
        self._loaders: dict = {}
        self._ref_key: str | None = None
        stacked_native: dict[str, ModalitySpec] = {}

        for key in raw_keys:
            spec = self._modalities[key]
            if spec.is_sequence_file:
                paths = self._discover_sequence_files(key)
                if not paths and not spec.optional:
                    raise FileNotFoundError(
                        f"Key '{key}': no '{self._mapped_name(key)}{spec.ext}' "
                        f"files found under {self._root}."
                    )
                if paths:
                    # Deferred: built once the global frame order is known, so the
                    # stacked rows can be aligned to the selected frames.
                    stacked_native[key] = spec
            else:
                paths = self._discover_native(key)
                if not paths and not spec.optional:
                    raise FileNotFoundError(
                        f"Key '{key}' declared in profile but no files found under {self._root}."
                    )
                if paths:
                    self._files[key] = paths
                    self._loaders[key] = _PerFrameLoader(paths, spec)
                    if self._ref_key is None:
                        self._ref_key = key

        frame_counts = {k: len(v) for k, v in self._loaders.items()}
        if len(set(frame_counts.values())) > 1:
            raise ValueError(f"Mismatched frame counts per key: {frame_counts}")

        self._modality_idx: int = self._modality_layer_idx
        if self._ref_key and self._files.get(self._ref_key):
            first = self._files[self._ref_key][0]
            rel_parts = first.relative_to(self._root).parts
            mapped = self._mapped_name(self._ref_key)
            if mapped in rel_parts:
                self._modality_idx = rel_parts.index(mapped)

        # A derived channel is read through its format, whatever wrote it: a
        # per-frame one file by file; a stacked one -- one array per sequence,
        # row per frame -- deferred until the frame order is known.
        stacked_derived: dict[str, Format] = {}
        self._derived_formats: dict[str, Format] = {}
        for key in derived_keys:
            fmt = get_format(channels[key]["loader"])
            if not fmt.per_frame:
                stacked_derived[key] = fmt
                continue
            paths = self._discover_derived(key, fmt)
            self._derived_formats[key] = fmt
            self._loaders[key] = _FormatFrames(fmt, paths, channels[key])

        # If no native key was loaded (e.g. preprocessing a derived channel),
        # fall back to the first derived key as the path reference so that
        # derived_path() can resolve output locations.
        if self._ref_key is None:
            for key in derived_keys:
                loader = self._loaders.get(key)
                if loader is not None and loader.paths:
                    self._files[key] = loader.paths
                    self._ref_key = key
                    first = self._files[self._ref_key][0]
                    rel_parts = first.relative_to(self._root).parts
                    mapped = self._mapped_name(self._ref_key)
                    if mapped in rel_parts:
                        self._modality_idx = rel_parts.index(mapped)
                    break

        # Global frame order (anchor-driven) -- built before the stacked
        # sequence-file loaders, which align their rows to it.
        self._seq_groups: dict[str, list[int]] = {}
        anchor = (
            self._files.get(self._ref_key)
            if self._ref_key
            else next(
                (
                    v.paths
                    for v in self._loaders.values()
                    if isinstance(v, _PerFrameLoader)
                ),
                None,
            )
        )
        if anchor:
            homes: dict[str, set[Path]] = {}
            for i, path in enumerate(anchor):
                seq_root = self._seq_root(path)
                homes.setdefault(seq_root.name, set()).add(seq_root)
                self._seq_groups.setdefault(seq_root.name, []).append(i)
            # A sequence is identified by its directory's name: one name under
            # two directories (a scene in train/ and in val/) would be merged.
            clash = {n: d for n, d in homes.items() if len(d) > 1}
            if clash:
                name, dirs = next(iter(clash.items()))
                where = ", ".join(
                    sorted(str(d.parent.relative_to(self._root)) for d in dirs)
                )
                raise ValueError(
                    f"Sequence '{name}' exists under several directories "
                    f"({where}): its frames would be merged into one sequence. "
                    f"Open one split at a time (split='...')."
                )

        # Stacked channels (one file per sequence, one row per frame), mapped into
        # the selected frame order so a split or filter keeps them aligned with
        # the per-frame channels.  Native sequence files live directly in the
        # sequence dir (id = parent name); derived stacked files sit in a channel
        # subdir at modality depth (id = _seq_root).
        for key, spec in stacked_native.items():
            seq_paths = {p.parent.name: p for p in self._discover_sequence_files(key)}
            self._loaders[key] = self._build_stacked_loader(
                seq_paths, reshape=spec.reshape, reader=_loadtxt_2d, label=key
            )
        for key, fmt in stacked_derived.items():
            paths = self._discover_derived(key, fmt, apply_frame_filter=False)
            seq_dirs = {self._seq_root(p).name: p.parent for p in paths}
            self._loaders[key] = self._build_stacked_loader(
                seq_dirs,
                reshape=None,
                reader=functools.partial(fmt.open, meta=channels[key]),
                label=key,
            )

        # Expose loaders and keys under their public (alias) name; file
        # discovery, the profile and ``_ref_key`` stay on the real channel name
        # internally (so ``self._files``/``derived_path`` keep locating files).
        loaded_real = [k for k in keys if k in self._loaders]
        self._loaders = {self._public_of[k]: v for k, v in self._loaders.items()}

        # Every channel must now expose the same number of selected frames.
        frame_counts = {k: len(v) for k, v in self._loaders.items()}
        if len(set(frame_counts.values())) > 1:
            raise ValueError(f"Mismatched frame counts per key: {frame_counts}")
        # ...and the same frames: equal counts do not make frame i of one
        # channel the frame i of another.
        _check_same_frames(
            {
                k: [(self._seq_root(p).name, p.stem) for p in v.paths]
                for k, v in self._loaders.items()
                if isinstance(v, (_PerFrameLoader, _FormatFrames))
            },
            self._root,
        )

        self._set_keys([self._public_of[k] for k in loaded_real])

        # Shared frame clock (synchronous): frame `i` is the same co-captured
        # sample across every channel, so a timestamp carried by ANY loaded
        # channel is the frame's clock -- shared by the whole sample. ``None``
        # when no channel carries one (clockless, e.g. positional SemanticKITTI).
        self.timestamps = self._collect_frame_clock(channels)

    def _collect_frame_clock(self, channels: dict) -> np.ndarray | None:
        """The dataset's shared per-frame clock, or ``None`` when clockless.

        The clock's *origin* is a concrete-dataset concern, so it is resolved from
        the most specific declaration down -- mirroring the async family's
        ``_key_providers`` layering:

        1. ``self._clock_provider`` -- a subclass callable ``(dataset) -> ndarray``
           (the escape hatch, for a computed or otherwise-shaped clock);
        2. the profile's ``clock:`` block -- a dataset-level declaration
           (``{dir, name/units/scale, ext?}`` self-contained, or ``{channel: X}``
           reusing channel *X*'s ``key``), so the clock is available even when its
           source channel is not among the loaded keys;
        3. a loaded channel that declares a ``key`` in ``channels.yaml`` (in-band);
        4. otherwise ``None`` -- clockless.

        The array is always in the selected frame order (splits and sequence
        selection applied) and validated per sequence.
        """
        provider = getattr(self, "_clock_provider", None)
        if provider is not None:
            return self._validate_clock("_clock_provider", provider(self))
        clock_spec = getattr(self, "_clock_spec", None)
        if clock_spec is not None:
            clock = self._clock_from_spec(clock_spec, channels)
            if clock is not None:
                return clock
            # declared but its source is absent on disk -> fall through to an
            # in-band channel key (a subset without the clock source stays usable).

        from apairo.core.keys import parse_filename_key

        for real_key, files in self._files.items():
            spec = channels.get(real_key, {}).get("key")
            if spec is None or not files:
                continue
            arr = parse_filename_key(
                [p.name for p in files],
                spec,
                directory=files[0].parent,
                label=f"Channel '{real_key}'",
            )
            return self._validate_clock(f"Channel '{real_key}'", arr)
        return None

    def _clock_from_spec(self, spec: dict, channels: dict) -> np.ndarray | None:
        """Resolve a profile ``clock:`` declaration to the per-frame array, aligned
        to the selected frames -- so the clock channel need not be loaded, and
        splits still line up (alignment is by ``(sequence, row)``, not filename).
        Returns ``None`` when the declared clock source is simply absent on disk
        (a camera-less subset stays clockless rather than failing)."""
        from apairo.core.keys import parse_filename_key

        if "file" in spec and "dir" not in spec and "channel" not in spec:
            return self._clock_from_sidecar(spec["file"])
        if "channel" in spec:
            ch = spec["channel"]
            if ch not in self._modalities:
                raise ValueError(
                    f"clock: channel '{ch}' is not a modality of {type(self).__name__}."
                )
            key_spec = channels.get(ch, {}).get("key")
            if key_spec is None:
                raise ValueError(
                    f"clock: channel '{ch}' declares no 'key' to read the clock from."
                )
            files_full = self._discover_native(ch, apply_frame_filter=False)
            label = f"clock (channel '{ch}')"
        else:
            directory = spec.get("dir")
            if directory is None:
                raise ValueError(
                    "clock: needs a 'channel', or a 'dir' with a 'name'/'file' key."
                )
            ext = spec.get("ext", "")
            pattern = f"**/{directory}/**/*{ext}" if ext else f"**/{directory}/**/*"
            files_full = sorted(
                (p for p in self._root.glob(pattern) if p.is_file()), key=_natural_key
            )
            # A directory split selects whole scenes, which may share a name
            # across splits: the clock is read in the selected split only.
            if self._split_filter and any(
                layer.type == "split" for layer in self._layers
            ):
                files_full = [
                    f
                    for f in files_full
                    if self._split_filter in f.relative_to(self._root).parts
                ]
            key_spec = {
                k: spec[k] for k in ("name", "file", "scale", "units") if k in spec
            }
            label = "clock"
            if "name" in key_spec:
                # Files named otherwise do not carry the clock: a tree in the
                # dataset's format but renamed stays clockless, as one without
                # the clock source does. (A sample's card, checked with
                # check_dataset, is what catches a wrong regex.)
                regex = re.compile(str(key_spec["name"]))
                if not any(regex.search(p.stem) for p in files_full):
                    return None

        if not files_full:  # declared but absent -> clockless (not an error)
            return None
        aligned = self._align_clock_files(files_full, label)
        if aligned is None:  # no per-frame anchor or partial coverage -> clockless
            return None
        return self._validate_clock(
            label,
            parse_filename_key(
                [p.name for p in aligned],
                key_spec,
                directory=aligned[0].parent,
                label=label,
            ),
        )

    def _clock_from_sidecar(self, name: str, label: str = "clock") -> np.ndarray | None:
        """A per-sequence sidecar clock: each sequence root holds *name* (one
        timestamp per frame, in the sequence's full order) -- e.g. SemanticKITTI's
        ``times.txt``. Aligned to the selected frames by ``(sequence, row)``.
        Returns ``None`` when the sidecar is simply absent (clockless subset)."""
        from apairo.loader import load_timestamps

        safe_config_name(name, label=f"{label} sidecar")
        seq_stamps: dict[str, np.ndarray] = {}
        for seq_dir in self._sequence_dirs():
            path = seq_dir / name
            if path.exists():
                seq_stamps[seq_dir.name] = load_timestamps(path)
        if not seq_stamps:
            return None
        if self._ref_key is None or not self._seq_groups:
            return None  # no per-frame anchor -> clockless
        rows = self._full_anchor_rows()
        seqs, stems = self.frame_sequence_ids, self.frame_stems
        checked: set[str] = set()  # once per sequence: it reads every frame name
        out: list[float] = []
        for i in range(len(self)):
            seq = seqs[i]
            row = rows[seq][stems[i]]
            arr = seq_stamps.get(seq)
            if arr is None:  # a loaded sequence has no sidecar -> clockless
                return None
            if seq not in checked and not self._rows_fit(seq, len(arr)):
                raise ValueError(
                    f"{label}: sequence '{seq}' sidecar '{name}' has {len(arr)} "
                    f"row(s) for {len(rows[seq])} frame(s) on disk. Rows are "
                    f"matched to frames by rank, so a missing or extra frame "
                    f"would shift them."
                )
            checked.add(seq)
            out.append(float(arr[row]))
        return self._validate_clock(label, np.asarray(out, dtype=float))

    def _align_clock_files(
        self, files_full: list[Path], label: str
    ) -> list[Path] | None:
        """Map a clock channel's *full* (unfiltered) per-sequence files onto the
        selected frames by ``(sequence, row)`` -- the same alignment the stacked
        sequence-file loaders use, so the clock lines up under any split/filter
        even when its filenames differ from the anchor's. Returns ``None``
        (clockless) when there is no per-frame anchor, or when a loaded sequence
        carries no clock source at all -- partial coverage stays clockless rather
        than crashing an otherwise-valid load."""
        if self._ref_key is None or not self._seq_groups:
            return None
        by_seq: dict[str, list[Path]] = {}
        for f in files_full:
            by_seq.setdefault(self._seq_root(f).name, []).append(f)
        rows = self._full_anchor_rows()
        seqs, stems = self.frame_sequence_ids, self.frame_stems
        checked: set[str] = set()
        out: list[Path] = []
        for i in range(len(self)):
            seq = seqs[i]
            row = rows[seq][stems[i]]
            seq_files = by_seq.get(seq, [])
            if not seq_files:  # a loaded sequence has no clock source -> clockless
                return None
            if seq not in checked and not self._rows_fit(seq, len(seq_files)):
                raise ValueError(
                    f"{label}: sequence '{seq}' has {len(seq_files)} clock file(s) "
                    f"for {len(rows[seq])} frame(s) -- the clock source must be "
                    f"1:1 co-indexed with the frames."
                )
            checked.add(seq)
            out.append(seq_files[row])
        return out

    def _validate_clock(self, label: str, arr) -> np.ndarray:
        arr = np.asarray(arr, dtype=float).ravel()
        if len(arr) != len(self):
            raise ValueError(
                f"{label}: clock has {len(arr)} value(s) for {len(self)} frame(s)."
            )
        self._check_clock_monotonic(label, arr)
        return arr

    def _check_clock_monotonic(self, label: str, arr: np.ndarray) -> None:
        """A frame clock must be non-decreasing *within each sequence*; it resets
        across sequences (each recording carries its own timeline), so the flat
        array is validated per sequence, never globally."""
        groups = list(self._seq_groups.values()) or [list(range(len(arr)))]
        for idxs in groups:
            seq = arr[np.asarray(idxs, dtype=int)]
            if seq.size > 1 and np.any(np.diff(seq) < 0):
                raise ValueError(
                    f"{label}: frame clock is not non-decreasing within a sequence "
                    f"-- check the key captures the time field."
                )

    def _seq_root(self, path: Path) -> Path:
        d = path
        for _ in range(self._seq_depth):
            d = d.parent
        return d

    def derived_path(self, idx: int, key: str, ext: str) -> Path:
        ref_key = self._ref_key
        if ref_key is None:
            raise RuntimeError("derived_path() needs a loaded reference channel.")
        ref = self._files[ref_key][idx]
        rel = ref.relative_to(self._root)
        parts = list(rel.parts)
        src_spec = self._modalities.get(ref_key)
        n = len(src_spec.effective_subpath(ref_key)) if src_spec else 1
        parts[self._modality_idx : self._modality_idx + n] = [key]
        parts[-1] = f"{ref.stem}.{ext}"
        return self._root / Path(*parts)

    def _is_present(self, root_dir: Path, key: str) -> bool:
        spec = self._modalities[key]
        mapped = self._mapped_name(key)
        fixed_parts = _fixed_layer_parts(self._layers)
        if spec.is_sequence_file:
            return any(root_dir.glob(f"**/{mapped}{spec.ext}"))
        if fixed_parts:
            prefix = Path(*fixed_parts)
            return any(root_dir.glob(str(prefix / "**" / mapped / f"*{spec.ext}")))
        return any(root_dir.glob(f"**/{mapped}/**/*{spec.ext}"))

    def _bootstrap_config(self, root_dir: Path) -> dict:
        channels = {}
        for key in sorted(self.available_keys):
            if self._is_present(root_dir, key):
                spec = self._modalities[key]
                loader = spec.loader or _EXT_TO_LOADER.get(spec.ext, "bin")
                channels[key] = {"loader": loader}
        return {"version": 1, "channels": channels}

    def _preprocessed_candidates(self, root_dir: Path, config: dict) -> dict[str, str]:
        """Modality-depth directories on disk that are neither a mapped raw
        channel nor already declared -- i.e. likely preprocessed channels apairo
        has not been told about.  Report-only helper for :meth:`unregistered_channels`."""
        from apairo.dataset.async_layout.dataset import (
            _detect_loader,  # local: avoid import cycle
        )

        declared = set(config.get("channels", {}))
        raw_dirs = {self._mapped_name(k) for k in self.available_keys}
        clock = getattr(self, "_clock_spec", None) or {}
        if isinstance(clock, dict) and clock.get("dir"):
            raw_dirs.add(str(clock["dir"]))  # the frame clock's source, not a channel
        prefix = [
            layer.value if layer.type == "fixed" and layer.value is not None else "*"
            for layer in self._layers[: self._modality_layer_idx]
        ]
        pattern = str(Path(*prefix) / "*") if prefix else "*"

        found: dict[str, str] = {}
        for d in sorted(root_dir.glob(pattern)):
            if not d.is_dir() or d.name.startswith(".") or d.name in found:
                continue
            if d.name in raw_dirs or d.name in declared:
                continue
            loader = _detect_loader(d)
            if loader is not None:
                found[d.name] = loader
        return found

    def _mapped_name(self, key: str) -> str:
        layer = self._layers[self._modality_layer_idx]
        if isinstance(layer.value, dict):
            return layer.value.get(key, key)
        return key

    def _discover_sequence_files(self, key: str) -> list[Path]:
        """Find sequence-level files (one per sequence, not per frame)."""
        spec = self._modalities[key]
        fixed_parts = _fixed_layer_parts(self._layers)
        mapped = self._mapped_name(key)

        if fixed_parts:
            prefix = Path(*fixed_parts)
            pattern = str(prefix / f"**/{mapped}{spec.ext}")
        else:
            pattern = f"**/{mapped}{spec.ext}"

        paths = sorted(self._root.glob(pattern), key=_natural_key)
        if self._sequence_ids_filter is not None:
            paths = [p for p in paths if p.parent.name in self._sequence_ids_filter]
        return paths

    def _check_split(self, split: str) -> None:
        """A split must be one the profile declares -- a split file, or a
        directory level of the layout -- or nothing would select it: refused,
        naming the ones it has."""
        declared: list[str] = []
        if self._splits_spec is not None and self._splits_spec.type == "lst":
            declared += list(self._splits_spec.files)
        for layer in self._layers:
            if layer.type == "split" and isinstance(layer.value, (list, tuple)):
                declared += [v for v in layer.value if v not in declared]
        if split in declared:
            return
        if declared:
            raise ValueError(
                f"Split '{split}' not declared in profile ({type(self).__name__}). "
                f"Available: {declared}"
            )
        raise ValueError(
            f"{type(self).__name__} declares no splits, so split='{split}' would "
            f"select nothing. Select sequences with sequences=[...] instead."
        )

    def _discover_derived(
        self, key: str, fmt: Format, apply_frame_filter: bool = True
    ) -> list[Path]:
        """The files of derived channel *key*: the frames of a per-frame format,
        or, for a stacked one, the files of each directory the format detects
        (their parent is the channel's directory in that sequence)."""
        fixed_parts = _fixed_layer_parts(self._layers)
        if fixed_parts:
            prefix = Path(*fixed_parts)
            pattern = str(prefix / "**" / key / "*")
        else:
            pattern = f"**/{key}/**/*"

        def keep(p: Path) -> bool:
            if not p.is_file() or p.name.startswith(".") or p.name == "timestamps.txt":
                return False
            # A stacked channel's directory is the one its format detects --
            # named after the channel (<seq>/<key>/) or after the sequence
            # (<key>/<split>/<seq>/), as the layout places it.
            return fmt.matches(p) if fmt.per_frame else fmt.detect(p.parent)

        files = sorted(
            (p for p in self._root.glob(pattern) if keep(p)), key=_natural_key
        )
        # Directory-based splits live in the path (filter by it); lst-based splits
        # have no split layer and are resolved by _frame_filter below -- mirror
        # _discover_native so a derived channel splits the same way a native one does.
        if self._split_filter:
            split_layer = next(
                (layer for layer in self._layers if layer.type == "split"), None
            )
            if split_layer is not None:
                files = [
                    f
                    for f in files
                    if self._split_filter in f.relative_to(self._root).parts
                ]
        if self._sequence_ids_filter is not None:
            files = [
                f for f in files if self._seq_root(f).name in self._sequence_ids_filter
            ]
        if self._frame_filter is not None and apply_frame_filter:
            files = [
                f
                for f in files
                if (self._seq_root(f).name, f.stem) in self._frame_filter
            ]
        if not files:
            raise FileNotFoundError(
                f"Derived key '{key}': no '{fmt.name}' data found under "
                f"'{self._root}'. Run run_preprocess(...) to generate it."
            )
        for directory in dict.fromkeys(f.parent for f in files):
            if is_incomplete(directory):
                raise ValueError(
                    f"Derived key '{key}': {incomplete_message(directory)}"
                )
        return files

    def _discover_native(self, key: str, apply_frame_filter: bool = True) -> list[Path]:
        spec = self._modalities[key]
        fixed_parts = _fixed_layer_parts(self._layers)
        mapped = self._mapped_name(key)

        if fixed_parts:
            prefix = Path(*fixed_parts)
            pattern = str(prefix / "**" / mapped / f"*{spec.ext}")
        else:
            pattern = f"**/{mapped}/**/*{spec.ext}"

        files = sorted(self._root.glob(pattern), key=_natural_key)

        if self._split_filter:
            split_layer = next(
                (layer for layer in self._layers if layer.type == "split"), None
            )
            if split_layer is not None:
                files = [
                    f
                    for f in files
                    if self._split_filter in f.relative_to(self._root).parts
                ]
        if self._sequence_ids_filter is not None:
            files = [
                f for f in files if self._seq_root(f).name in self._sequence_ids_filter
            ]
        if self._frame_filter is not None and apply_frame_filter:
            files = [
                f
                for f in files
                if (self._seq_root(f).name, f.stem) in self._frame_filter
            ]
        return files

    def _rows_fit(self, seq: str, n_rows: int) -> bool:
        """Can *n_rows* rows of a per-sequence file be matched to the frames of
        *seq* by rank? One row per frame on disk, or more rows when every frame
        is named by its own rank (``000002`` third): the first frames of a
        recording copied with its full ``times.txt``. A missing frame in the
        middle would shift the rows, so it is refused."""
        rows = self._full_anchor_rows()[seq]
        if n_rows == len(rows):
            return True
        return n_rows > len(rows) and all(
            stem.isdigit() and int(stem) == row for stem, row in rows.items()
        )

    def _full_anchor_rows(self) -> dict[str, dict[str, int]]:
        """Row of each frame stem within its sequence's full (unfiltered) order.

        Stacked sequence files store a sequence's frames as rows in this order,
        so this maps a selected frame's stem to its row -- letting a stacked
        channel honour the same split/predicate selection as the per-frame
        channels.  Keyed off the anchor (``_ref_key``) glob without the frame
        filter."""
        if self._ref_key is None:
            raise RuntimeError("_full_anchor_rows() needs a per-frame anchor channel.")
        cached = getattr(self, "_anchor_rows_cache", None)
        if cached is not None:
            return cached
        per_seq: dict[str, list[str]] = {}
        if self._ref_key in self._modalities:
            anchor = self._discover_native(self._ref_key, apply_frame_filter=False)
        else:
            # Derived-only opening: the anchor is a preprocessed channel.
            anchor = self._discover_derived(
                self._ref_key,
                self._derived_formats[self._ref_key],
                apply_frame_filter=False,
            )
        for f in anchor:
            per_seq.setdefault(self._seq_root(f).name, []).append(f.stem)
        # Memoized: the anchor glob is construction-fixed, but this is called once
        # per stacked channel and once per clock alignment -- re-globbing the whole
        # anchor tree each time is wasteful.
        self._anchor_rows_cache: dict[str, dict[str, int]] = {
            seq: {stem: i for i, stem in enumerate(stems)}
            for seq, stems in per_seq.items()
        }
        return self._anchor_rows_cache

    def _build_stacked_loader(
        self, seq_paths, reshape, reader, label: str = "channel"
    ) -> _StackedSequenceLoader:
        """Wrap one stacked file per sequence (``{seq_id: path}``) into a loader
        aligned to the selected global frame order, so it stays in step with the
        per-frame channels under splits and filters.

        Rows are matched to frames by rank, so each loaded sequence's file must
        exist and hold exactly one row per frame of the sequence's full anchor
        order -- a scan missing on disk would otherwise shift every later row."""
        if self._ref_key is not None and self._seq_groups:
            rows = self._full_anchor_rows()
            seqs, stems = self.frame_sequence_ids, self.frame_stems
            index = [(seqs[i], rows[seqs[i]][stems[i]]) for i in range(len(self))]
            for seq in sorted({sq for sq, _ in index}):
                if seq not in seq_paths:
                    raise ValueError(
                        f"Channel '{label}': sequence '{seq}' has no file for it "
                        f"(found for {sorted(seq_paths)}). Remove '{label}' from "
                        f"keys, or load only the sequences that have it."
                    )
                n_rows = len(reader(seq_paths[seq]))
                if not self._rows_fit(seq, n_rows):
                    raise ValueError(
                        f"Channel '{label}': sequence '{seq}' has {n_rows} row(s) "
                        f"in '{seq_paths[seq]}' for {len(rows[seq])} frame(s) on "
                        f"disk. Rows are matched to frames by rank, so a missing "
                        f"or extra frame would shift them; complete the tree or "
                        f"the file."
                    )
        else:
            # No per-frame anchor to define a selection: expose every row in order.
            index = [
                (seq, r)
                for seq in sorted(seq_paths)
                for r in range(len(reader(seq_paths[seq])))
            ]
        return _StackedSequenceLoader(seq_paths, reader, index, reshape)

    @property
    def loaders(self) -> dict:  # type: ignore[override]  # property over the base attribute
        """Per-channel loaders, indexed by global frame index."""
        return self._loaders

    def __len__(self) -> int:
        if not self._loaders:
            return 0
        return len(next(iter(self._loaders.values())))

    def _layer_dirs(
        self, end: int, *, modality: str | None = None, sequence: str | None = None
    ) -> list[Path]:
        """Directories reached by walking ``layers[:end]`` from the root.

        A ``fixed`` layer is its literal name; a ``modality`` or ``sequence``
        layer is the one given, else every sub-directory; a ``split`` layer is
        each of its declared names that exists, else every sub-directory (a split
        level a tree does not have is skipped).
        Structural only -- no file discovery."""
        paths = [self._root]
        for layer in self._layers[:end]:
            nxt: list[Path] = []
            for p in paths:
                if not p.is_dir():
                    continue
                if layer.type == "fixed":
                    nxt.append(p / str(layer.value))
                    continue
                given = (
                    modality
                    if layer.type == "modality"
                    else sequence
                    if layer.type == "sequence"
                    else None
                )
                if given is not None:
                    nxt.append(p / given)
                    continue
                names = (
                    set(layer.value)
                    if layer.type == "split" and isinstance(layer.value, (list, tuple))
                    else None
                )
                kids = [
                    d
                    for d in sorted(p.iterdir())
                    if d.is_dir()
                    and not d.name.startswith(".")
                    and (names is None or d.name in names)
                ]
                # A split level is optional on disk (a subset may drop it).
                nxt += kids if kids or layer.type != "split" else [p]
            paths = [p for p in nxt if p.is_dir()]
        return paths

    def _sequence_dirs(self) -> list[Path]:
        """Sequence directories on disk, from the profile geometry alone.

        Walks the layers down to the sequence layer -- a modality or split layer
        above it (GOOSE: ``<modality>/<split>/<scene>``) fans out into several
        parents, so a scene held in several modalities is listed once per
        directory. Structural only -- no file discovery -- so it works on a
        partially-built instance (``init``/``inventory``)."""
        if not self._has_sequence_layer:
            prefix = _fixed_layer_parts(self._layers[: self._seq_layer_idx])
            base = self._root / Path(*prefix) if prefix else self._root
            return [base] if base.is_dir() else []
        return self._layer_dirs(self._seq_layer_idx + 1)

    @classmethod
    def sequence_channel_dirs(
        cls, directory: str | Path, sequence_id: str, subdir: str
    ) -> list[Path]:
        """The on-disk directories that hold channel directory *subdir* of
        sequence *sequence_id* -- one per split or modality fan-out the layout
        has, and those that exist. What ``apairo status`` counts."""
        self = cls.__new__(cls)
        self._load_profile(directory)
        end = max(self._seq_layer_idx, self._modality_layer_idx) + 1
        return [
            d
            for d in self._layer_dirs(end, modality=subdir, sequence=sequence_id)
            if d.is_dir()
        ]

    def _structure(self) -> dict:
        """The structured self-description returned by :meth:`describe` /
        :meth:`inventory`.  Profile geometry + cheap filesystem probes only --
        no loaders, no per-frame counting (that is recoverable from a loaded
        dataset: ``len(ds)``, ``ds[i].data[key].shape``, ``ds.sequence_ids``)."""
        root = self._root
        fixed = [layer.value for layer in self._layers if layer.type == "fixed"]

        raw_channels: dict[str, dict] = {}
        present: list[str] = []
        missing: list[str] = []
        for key in sorted(self.available_keys):
            spec = self._modalities[key]
            is_present = self._is_present(root, key)
            (present if is_present else missing).append(key)
            raw_channels[key] = {
                "loader": spec.loader or _EXT_TO_LOADER.get(spec.ext, "bin"),
                "dir": self._mapped_name(key),  # canonical -> on-disk subdir name
                "present": is_present,
                "optional": spec.optional,
                "sequence_file": spec.is_sequence_file,
            }

        preprocess: dict[str, dict] = {}
        if config_exists(root):
            preprocess = {
                k: v
                for k, v in read_config(root).get("channels", {}).items()
                if v.get("kind") == "preprocess"
            }

        manifest = read_manifest(root)
        return {
            "class": type(self).__name__,
            "name": manifest.get("name", root.name),
            "root": str(root),
            "layout": {"fixed": fixed},
            "sequences": sorted(
                {d.name for d in self._sequence_dirs()},
                key=lambda n: _natural_key(Path(n)),
            ),
            "splits": self.splits,
            "calibration": sorted(read_calibration(root)),
            "raw": {"present": present, "missing": missing, "channels": raw_channels},
            "preprocess": preprocess,
        }

    def describe(self, sequence_id: str | None = None) -> dict:  # type: ignore[override]  # instance form supersedes the mixin classmethod
        """Describe this dataset's structure -- identity, sequences, channels.

        Returns a structured dict (and prints a human-readable summary).  Cross-
        references the profile's declared modalities with what is on disk to show
        which raw channels are present or missing and where each lives, plus any
        registered preprocessed channels.  Per-frame facts (counts, shapes) are
        intentionally *not* here -- read them from the loaded dataset
        (``len(ds)``, ``ds[i].data[key].shape``).

        Args:
            sequence_id: Optional identifier used as the printed display label
                only. Channel availability is dataset-wide.

        Returns:
            ``{"class", "name", "root", "layout": {"fixed": [...]},
            "sequences": [...], "splits": [...], "calibration": [...],
            "raw": {"present": [...], "missing": [...], "channels": {key: {...}}},
            "preprocess": {key: meta}}``

        Example::

            ds = Rellis3DDataset("/data/RELLIS")
            ds.describe("00000")
        """
        info = self._structure()
        label = sequence_id if sequence_id is not None else info["name"]
        print(f"\n{info['class']} -- {label}")
        print("─" * 50)
        print("Raw channels")
        if info["raw"]["present"]:
            print("  present  :", ", ".join(info["raw"]["present"]))
        if info["raw"]["missing"]:
            print("  missing  :", ", ".join(info["raw"]["missing"]))
        if not info["raw"]["present"] and not info["raw"]["missing"]:
            print("  (none)")
        print("Preprocessed channels")
        if info["preprocess"]:
            for key, meta in sorted(info["preprocess"].items()):
                ts_info = (
                    f"<- timestamps from {meta['timestamps_from']}"
                    if "timestamps_from" in meta
                    else "<- own timestamps"
                )
                src_info = (
                    f"  sources: {meta['sources']}" if meta.get("sources") else ""
                )
                print(f"  {key:<20} {meta['loader']:<6} {ts_info}{src_info}")
        else:
            print("  (none)")
        print()
        return info

    @property
    def splits(self) -> list[str]:
        if self._splits_spec is not None:
            return list(self._splits_spec.files.keys())
        for layer in self._layers:
            if layer.type == "split" and isinstance(layer.value, list):
                return list(layer.value)
        return []

    def split(self, name: str) -> ProfiledDataset:
        """Return a new dataset *instance* filtered to the named split.

        This re-instantiates the dataset, so it starts with a clean pipeline: any
        registered ``transform()`` is intentionally NOT carried over. To split
        mid-chain while keeping transforms, use :meth:`filter_split` instead."""
        return type(self)(
            self._root,
            keys=list(self._keys),
            split=name,
            sequences=list(self._sequence_ids_filter)
            if self._sequence_ids_filter
            else None,
        )

    @property
    def sequence_ids(self) -> list[str]:
        return list(self._seq_groups.keys())

    @functools.cached_property
    def frame_sequence_ids(self) -> np.ndarray:
        """Sequence ID for every frame, indexed by global frame index.

        Returns a string array of shape ``(len(self),)`` where
        ``frame_sequence_ids[i]`` is the sequence ID that frame ``i`` belongs
        to.  Combined with :attr:`FilteredView.indices`, this lets you split a
        pre-filtered dataset by sequence without a second disk sweep::

            ds_filtered = ds.filter("trav_gt", HasMinPositives(min_pos))
            seq_ids = ds.frame_sequence_ids[ds_filtered.indices]

            for train_seqs, val_seqs in folds:
                train_idx = np.where(np.isin(seq_ids, train_seqs))[0]
                val_idx   = np.where(np.isin(seq_ids, val_seqs))[0]
                ds_train  = ds_filtered.filter(train_idx)
                ds_val    = ds_filtered.filter(val_idx)
        """
        result = np.empty(len(self), dtype=object)
        for seq_id, indices in self._seq_groups.items():
            result[indices] = seq_id
        return result

    @functools.cached_property
    def frame_stems(self) -> np.ndarray:
        """Filename stem for every frame, indexed by global frame index."""
        result = np.empty(len(self), dtype=object)
        anchor = self._files.get(self._ref_key) if self._ref_key is not None else None
        if anchor:
            for i, path in enumerate(anchor):
                result[i] = path.stem
        return result

    @records("filter_split")
    def filter_split(self, name: str) -> AbstractDataset:
        """Return a FilteredView restricted to the named predefined split.

        Applies the split without re-instantiating the dataset — registered
        transforms are preserved.  Replaces :meth:`split` for use mid-chain::

            ds = ds.transform("lidar", RobotFilter())
            ds_train = ds.filter_split("train")  # transforms kept

        Works for both LST-based splits (SemanticKITTI/Rellis) and directory-layer
        splits (GOOSE), so there is a transform-preserving split for every dataset.
        """
        if self._splits_spec is not None and self._splits_spec.type == "lst":
            frame_set = self._lst_frame_filter(name)
        else:
            frame_set = self._split_layer_frame_filter(name)
        return _apply_lst_filter(self, frame_set)

    def _split_layer_frame_filter(self, name: str) -> set[tuple[str, str]]:
        """Frames belonging to a directory-layer split (its dir name in the path)."""
        if name not in self.splits:
            raise ValueError(
                f"Split '{name}' not found. Available: {self.splits or '(none)'}."
            )
        anchor = self._files.get(self._ref_key) if self._ref_key is not None else None
        if not anchor:
            raise ValueError(
                f"{type(self).__name__}.filter_split needs a per-frame anchor channel."
            )
        return {
            (self._seq_root(f).name, f.stem)
            for f in anchor
            if name in f.relative_to(self._root).parts
        }

    def _lst_frame_filter(self, name: str) -> set[tuple[str, str]]:
        if self._splits_spec is None or self._splits_spec.type != "lst":
            raise ValueError(f"{type(self).__name__} has no LST-based splits defined.")
        lst_rel = self._splits_spec.files.get(name)
        if lst_rel is None:
            available = list(self._splits_spec.files)
            raise ValueError(f"Split '{name}' not found. Available: {available}")
        return _read_lst_frame_set(self._root / lst_rel)

    @property
    def sequences(self) -> list[SequenceView]:
        """One view per sequence, in ``sequence_ids`` order.

        A property, as on the asynchronous family (``RawDataset(root).sequences``).
        It was a method until 0.10.0: ``ds.sequences()`` still works and warns.
        """
        return _Sequences(self.sequence(sid) for sid in self.sequence_ids)

    def sequence(self, seq_id: str) -> SequenceView:
        if seq_id not in self._seq_groups:
            raise KeyError(
                f"Sequence '{seq_id}' not found. Available: {self.sequence_ids}"
            )
        from apairo.core.sequence_view import SequenceView

        return SequenceView(self, self._seq_groups[seq_id], seq_id)

    def _load(self, idx) -> Sample:
        if isinstance(idx, tuple):
            seq_id, local_idx = idx
            view = self.sequence(seq_id)
            return self._load(view._indices[local_idx])
        if not 0 <= idx < len(self):
            raise IndexError(f"Index {idx} out of range [0, {len(self)})")
        return Sample(
            data={key: self._loaders[key][idx] for key in self._keys},
            timestamp=None if self.timestamps is None else float(self.timestamps[idx]),
        )
