from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import socket
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from apairo.core.channel_files import (
    IN_PROGRESS,
    channels_sharing,
    is_incomplete,
)
from apairo.core.config import CONFIG_DIR, config_lock, remove_channel
from apairo.core.formats import Format, find_format, formats, get_format
from apairo.core.naming import FRAME_ORDER
from apairo.core.preprocessor import (
    FramePreprocessor,
    SequencePreprocessor,
    as_output_dict,
)
from apairo.core.sample import Sample
from apairo.preprocess import sync as _sync

if TYPE_CHECKING:
    from apairo.core.preprocessor import Preprocessor

logger = logging.getLogger(__name__)

# apairo's own array formats: they hold any numeric array, so an output no
# other choice can store is written in them -- one file per frame, or one array.
_PER_FRAME_DEFAULT = "npys"
_STACKED_DEFAULT = "npy"


# Marks an output directory whose run has not registered its channel yet.
_IN_PROGRESS = IN_PROGRESS
# In a channel's directory whatever its format, or left there by the system.
_NEUTRAL = frozenset(
    {
        "timestamps.txt",
        "timestamps.txt.tmp",
        _IN_PROGRESS,
        CONFIG_DIR,
        ".DS_Store",
        "Thumbs.db",
    }
)


def _writable(name: str, label: str) -> Format:
    fmt = get_format(name)
    if not fmt.writes:
        writable = ", ".join(f.name for f in formats() if f.writes)
        raise ValueError(
            f"{label}: the '{name}' format is read-only. Formats that write: "
            f"{writable}."
        )
    return fmt


def _ext(fmt: Format) -> str:
    """The extension ``derived_path`` places a frame file under; a stacked
    format only uses the directory."""
    return fmt.write_suffix.lstrip(".") or fmt.name


class _OutputFormats:
    """The format each output channel is written in, decided on its first value
    -- one frame, or a sequence's whole result:

    1. the run's ``output_format``, else the preprocessor's ``output_loader``
       -- a format that cannot hold the output is refused, by name;
    2. otherwise the format of the input channel, when it can hold the output:
       an image mask stays an image, a cloud stays a cloud;
    3. otherwise ``npys`` (one ``.npy`` per frame) for a frame preprocessor,
       ``npy`` (one stacked array) for a sequence preprocessor -- ``npys``
       again when its rows differ in shape.

    An object array is never written: np.save would pickle it.

    A stacked format holds every frame of a sequence, so it is ruled out when
    the run selects frames within sequences (a split listing frames): refused
    if requested, skipped if chosen.
    """

    def __init__(
        self,
        preprocessor: Preprocessor,
        requested: str | None,
        input_format: str | None,
        *,
        stacked_ok: bool = True,
    ) -> None:
        self._label = type(preprocessor).__name__
        self._requested = _writable(requested, self._label) if requested else None
        self._input = find_format(input_format)
        self._stacked_ok = stacked_ok
        self._per_frame_default = get_format(_PER_FRAME_DEFAULT)
        self._default = get_format(
            _STACKED_DEFAULT
            if isinstance(preprocessor, SequencePreprocessor) and stacked_ok
            else _PER_FRAME_DEFAULT
        )
        self.chosen: dict[str, Format] = {}
        self.automatic: set[str] = set()

    @staticmethod
    def _fits(fmt: Format, value: np.ndarray, *, frame: bool) -> bool:
        # One frame against a stacked format is tried as a one-row channel; a
        # sequence's result against a per-frame format, as its first row. An
        # object array (rows of different shapes) is never written: np.save
        # would pickle it, and apairo does not read pickles back.
        if frame:
            stored = value if fmt.per_frame else value[None]
        elif len(value) == 0:
            return False
        else:
            stored = np.asarray(value[0]) if fmt.per_frame else value
        return stored.dtype != object and fmt.can_write(stored)

    def choose_all(self, results: dict[str, np.ndarray], *, frame: bool) -> dict:
        """Every output's format, decided before any of them is written: a
        refusal leaves nothing half-written."""
        return {
            key: self.choose(key, value, frame=frame) for key, value in results.items()
        }

    def choose(self, key: str, value: np.ndarray, *, frame: bool) -> Format:
        if key in self.chosen:
            return self.chosen[key]
        if self._requested is not None:
            fmt = self._requested
            if not fmt.per_frame and not self._stacked_ok:
                raise ValueError(
                    f"{self._label}: output '{key}' cannot be stored in the "
                    f"'{fmt.name}' format here: a stacked array holds every frame "
                    f"of a sequence, and this run covers a selection of them (a "
                    f"split). Run on every frame, or choose a per-frame format."
                )
            if not self._fits(fmt, value, frame=frame):
                self._refuse(key, value, fmt, frame=frame)
        else:
            self.automatic.add(key)
            candidate = self._input
            if (
                candidate is not None
                and candidate.writes
                and (candidate.per_frame or self._stacked_ok)
                and self._fits(candidate, value, frame=frame)
            ):
                fmt = candidate
            elif self._fits(self._default, value, frame=frame):
                fmt = self._default
            else:
                # Rows of different shapes cannot be stacked: one file each.
                fmt = self._per_frame_default
                if not self._fits(fmt, value, frame=frame):
                    self._refuse(key, value, fmt, frame=frame)
        logger.info("%-20s  '%s' written as %s", self._label, key, fmt.name)
        self.chosen[key] = fmt
        return fmt

    def _refuse(self, key: str, value: np.ndarray, fmt: Format, *, frame: bool):
        writable = ", ".join(f.name for f in formats() if f.writes)
        chosen = " (chosen to match the input)" if key in self.automatic else ""
        if value.dtype == object:
            raise ValueError(
                f"{self._label}: output '{key}' is an object array (rows of "
                f"different shapes{' per frame' if frame else ''}), which the "
                f"'{fmt.name}' format would pickle. Return one numeric array "
                f"per frame and write it per frame (output_format='npys')."
            )
        raise ValueError(
            f"{self._label}: output '{key}' ({value.dtype}, shape "
            f"{value.shape}{' per frame' if frame else ''}) cannot be "
            f"stored in the '{fmt.name}' format{chosen}. Choose another with "
            f"output_format= or output_loader ({writable})."
        )

    def check_frame(self, key: str, value: np.ndarray) -> None:
        """A per-frame format was chosen on the first frame; every later frame
        has to fit it too, or it would be cast or flattened without a word."""
        fmt = self.chosen[key]
        if fmt.per_frame and not self._fits(fmt, value, frame=True):
            self._refuse(key, value, fmt, frame=True)

    def check_sequence(self, key: str, value: np.ndarray) -> bool:
        """The same for a sequence's whole result, every row of it. ``False``
        when it does not fit the stacked format chosen automatically, which
        :meth:`per_frame_instead` then replaces."""
        fmt = self.chosen[key]
        if fmt.per_frame:
            for row in value:
                self.check_frame(key, _to_numpy(row))
            return True
        if value.dtype != object and fmt.can_write(value):
            return True
        if key not in self.automatic:
            self._refuse(key, value, fmt, frame=False)
        return False

    def per_frame_instead(self, key: str) -> Format:
        """A format chosen automatically that turns out unable to hold the
        output: fall back to one file per frame."""
        self.chosen[key] = self._per_frame_default
        logger.info(
            "%-20s  '%s' written as %s instead", self._label, key, _PER_FRAME_DEFAULT
        )
        return self._per_frame_default

    def name_of(self, key: str) -> str:
        fmt = self.chosen.get(key) or self._requested or self._default
        return fmt.name


def _output_targets(
    dataset: Any, keys: list[str], root_dir: Path, dataset_cls: type
) -> list[tuple[Path, Path, str]]:
    """``(channel directory, registry directory, key)`` of every output, in
    every sequence: the directory ``derived_path`` places its first frame in,
    and the directory whose ``.apairo`` registers it -- the sequence's for the
    asynchronous family, the dataset root's for a profiled dataset."""
    from apairo.dataset.async_layout.dataset import AsyncLayoutDataset

    groups = getattr(dataset, "_seq_groups", None) or {None: list(range(len(dataset)))}
    firsts = [indices[0] for indices in groups.values() if indices]
    per_sequence = issubclass(dataset_cls, AsyncLayoutDataset)
    targets = []
    for key in keys:
        for idx in firsts:
            directory = dataset.derived_path(idx, key, "npy").parent
            targets.append(
                (directory, directory.parent if per_sequence else root_dir, key)
            )
    return targets


def _declared_channels(registry: Path, declare: Any) -> dict:
    """The channels of *registry* as loading sees them: ``channels.yaml``
    overlaid with the declarations (the root's, the sequence's, ``declare=``)."""
    from apairo.core.config import (
        config_exists,
        declaration_exists,
        declaration_path,
        inherited_declaration,
        merge_declared_channels,
        read_config,
        read_declaration,
    )

    channels = (
        read_config(registry).get("channels", {}) if config_exists(registry) else {}
    )
    own = declaration_path(registry) if declaration_exists(registry) else None
    for decl in (inherited_declaration(registry), own, declare):
        if decl is None or not Path(decl).is_file():
            continue
        try:
            channels = merge_declared_channels(channels, read_declaration(decl))
        except ValueError:
            pass
    return channels


def _refuse_collision(key: str, channels: dict, registry: Path) -> None:
    """An output may replace an earlier output of the same name, never a raw
    channel, a suffixed or colocated sub-channel, or another channel's alias."""
    entry = channels.get(key)
    if isinstance(entry, dict) and entry.get("kind", "raw") != "preprocess":
        raise FileExistsError(
            f"'{key}' is a raw channel in {registry}: a preprocess output cannot "
            f"replace it. Choose another output_key."
        )
    for name, meta in channels.items():
        if isinstance(meta, dict) and meta.get("alias") == key and name != key:
            raise FileExistsError(
                f"'{key}' is the public name of channel '{name}' in {registry} (its "
                f"alias): a preprocess output cannot take it. Choose another "
                f"output_key."
            )


def _refuse_foreign(
    key: str,
    directory: Path,
    channels: dict,
    formats_: Sequence[Format | None],
    dataset: Any,
) -> None:
    """Replacing output *key* deletes what *directory* holds: refuse when that
    is not all the output's own. *formats_* are those it may be stored in."""
    if directory.is_symlink():
        raise FileExistsError(
            f"The output directory {directory} is a symbolic link to "
            f"{directory.resolve()}: apairo does not delete through it. Empty "
            f"that directory yourself, or choose another output_key."
        )
    # Whatever entry *key* has, its output is the directory of its own name.
    sharing = channels_sharing({**channels, key: {}}, key, directory.parent)
    if sharing:
        raise FileExistsError(
            f"Replacing '{key}' would delete the data of {', '.join(sharing)}, "
            f"stored in the same directory ({directory}). Choose another "
            f"output_key, or remove {'it' if len(sharing) == 1 else 'them'} first."
        )
    own = set(_NEUTRAL)
    for fmt in formats_:
        names = fmt.owned_names(directory, key) if fmt is not None else None
        if names is None:
            return  # the directory is the format's own store: it cannot be told
        own |= names
    foreign = {p.name for p in directory.iterdir()} - own
    if foreign:
        # The names of a profiled dataset's frames may hold a '_' themselves.
        stems = {dataset.derived_path(i, key, "x").stem for i in range(len(dataset))}
        foreign = {n for n in foreign if Path(n).stem not in stems}
    if foreign:
        shown = ", ".join(sorted(foreign)[:3]) + (", ..." if len(foreign) > 3 else "")
        raise FileExistsError(
            f"{directory} also holds files that are not part of the output "
            f"'{key}' ({shown}), and replacing it would delete them. Move them, "
            f"or choose another output_key."
        )


def _input_format(dataset: Any, preprocessor: Preprocessor) -> str | None:
    """The format the preprocessor's reference input is stored in -- its
    ``timestamps_from`` channel, else its first input -- when the dataset
    family stores channels in formats (the asynchronous one)."""
    inputs = list(preprocessor.input_keys)
    if not inputs:
        return None
    ref = (
        preprocessor.timestamps_from
        if preprocessor.timestamps_from in inputs
        else inputs[0]
    )
    target = dataset
    if getattr(dataset, "_is_root", False) and getattr(dataset, "sequences", None):
        target = dataset.sequences[0]
    channel_format = getattr(target, "channel_format", None)
    return channel_format(ref) if channel_format is not None else None


def _to_numpy(data) -> np.ndarray:
    if hasattr(data, "detach"):  # torch.Tensor
        return data.detach().cpu().numpy()
    if isinstance(data, (list, tuple)):
        try:
            return np.asarray(data)
        except ValueError:
            # Rows of different shapes (one label per point, say): kept as an
            # object array of rows, which only a per-frame format can write.
            rows = np.empty(len(data), dtype=object)
            for i, row in enumerate(data):
                rows[i] = _to_numpy(row)
            return rows
    return np.asarray(data)


def _outputs_to_numpy(preprocessor, result) -> dict[str, np.ndarray]:
    return {k: _to_numpy(v) for k, v in as_output_dict(preprocessor, result).items()}


def _recipe_key(
    preprocessor, output_format: str | None = None, sync: dict | None = None
) -> str:
    """A content hash of the preprocessor's *declared* configuration -- the
    identity of what it produces. Only explicit, serializable attributes go in
    (class name, declared I/O, and scalar constructor params -- never code, never
    array-valued attributes), so an identical recipe hits and a declared-param
    change mints a fresh one. A preprocessor with a ``get_config()`` -- what
    rebuilds it, private parameters included -- is hashed by that, in the form a
    chain declares it (a function by its path, a set sorted), instead of its
    public attributes. A value that cannot be declared that way falls back to
    them. *sync*, the parameters of the synchronization the run goes through, is
    part of the identity; without one the key is what it was before."""
    from apairo.core.chain_io import ChainDeclarationError, _encode

    scalar = (int, float, str, bool, type(None))
    params: Any = None
    get_config = getattr(preprocessor, "get_config", None)
    if callable(get_config):
        try:
            params = _encode(get_config(), "get_config()")
        except ChainDeclarationError:
            params = None
    if params is None:
        params = {
            k: v
            for k, v in sorted(vars(preprocessor).items())
            if not k.startswith("_") and isinstance(v, scalar)
        }
    spec = {
        "class": type(preprocessor).__qualname__,
        "input_keys": list(preprocessor.input_keys),
        "outputs": list(preprocessor.outputs),
        # Under its historical name, so a recipe recorded before formats were
        # pluggable still matches.
        "output_loader": output_format or getattr(preprocessor, "output_loader", None),
        "timestamps_from": preprocessor.timestamps_from,
        "sources": list(preprocessor.sources or []),
        "params": params,
    }
    if sync is not None:
        spec["sync"] = sync
    blob = json.dumps(spec, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class _GroupedFrames:
    """The input channels of an asynchronous dataset, together in one sample.

    An asynchronous dataset iterates its interleaved event timeline, one channel
    per sample, so a preprocessor with several inputs never sees them together.
    A subclass says which clock each sequence is served on, and what frame
    ``row`` of a sequence holds; outputs are placed and stamped by that row, the
    way a single-input run does.

    It exposes only what :func:`run` and its helpers use.
    """

    def __init__(self, dataset: Any, clocks: list[np.ndarray]) -> None:
        self._is_root: bool = bool(getattr(dataset, "_is_root", False))
        self.sequences: list[Any] = dataset.sequences if self._is_root else [dataset]
        self._clocks = clocks
        self._starts = np.concatenate([[0], np.cumsum([len(c) for c in self._clocks])])

    def __len__(self) -> int:
        return int(self._starts[-1])

    def _locate(self, idx: int) -> tuple[int, int]:
        if not 0 <= idx < len(self):
            raise IndexError(f"Index {idx} out of range [0, {len(self)})")
        seq_idx = int(np.searchsorted(self._starts[1:], idx, side="right"))
        return seq_idx, idx - int(self._starts[seq_idx])

    def __getitem__(self, idx: int) -> Sample:
        seq_idx, row = self._locate(idx)
        return Sample(
            data=self._frame(seq_idx, row),
            timestamp=float(self._clocks[seq_idx][row]),
        )

    def _frame(self, seq_idx: int, row: int) -> dict[str, Any]:
        raise NotImplementedError

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    @property
    def _seq_groups(self) -> dict[str, list[int]] | None:
        if not self._is_root:
            return None
        return {
            seq.root_dir.name: list(range(int(a), int(b)))
            for seq, a, b in zip(
                self.sequences, self._starts[:-1], self._starts[1:], strict=True
            )
        }

    def derived_path(self, idx: int, key: str, ext: str) -> Path:
        seq_idx, row = self._locate(idx)
        return self.sequences[seq_idx].derived_path(row, key, ext)


class _SameClockFrames(_GroupedFrames):
    """Inputs that all sit on the *same* clock -- identical timestamps, typically
    a derived channel and the channel it was derived from -- zipped row for row:
    row ``i`` of each is one moment."""

    def __init__(self, dataset: Any) -> None:
        root = getattr(dataset, "_is_root", False)
        sequences = dataset.sequences if root else [dataset]
        super().__init__(
            dataset,
            [np.asarray(s.timestamps[s.keys[0]], dtype=float) for s in sequences],
        )

    def _frame(self, seq_idx: int, row: int) -> dict[str, Any]:
        seq = self.sequences[seq_idx]
        return {key: seq.loaders[key][row] for key in seq.keys}


class _SynchronizedFrames(_GroupedFrames):
    """Inputs paired by a synchronization: one sample per reference tick it
    kept. Rows are numbered over the kept ticks, and each carries its own tick's
    time, so a dropped tick leaves a gap in the output's clock, never a shift."""

    def __init__(self, dataset: Any, views: list, input_keys: list[str]) -> None:
        super().__init__(dataset, [v.reference_timestamps for v in views])
        self.views = views
        self._input_keys = list(input_keys)

    def _frame(self, seq_idx: int, row: int) -> dict[str, Any]:
        view = self.views[seq_idx]
        return {key: view.load(key, row) for key in self._input_keys}


def _group_same_clock(dataset: Any, preprocessor: Preprocessor) -> Any:
    """Zip a multi-input preprocessor's inputs when they share one clock.

    Synchronous datasets and single-input runs are returned unchanged. On an
    asynchronous dataset, inputs on different clocks are refused: pairing them
    is a synchronisation, with a method and a tolerance to choose, not something
    the runner can guess.
    """
    if dataset.is_synchronous or len(preprocessor.input_keys) < 2:
        return dataset
    sequences = dataset.sequences if getattr(dataset, "_is_root", False) else [dataset]
    for seq in sequences:
        clocks = {key: np.asarray(seq.timestamps[key], dtype=float) for key in seq.keys}
        first = clocks[seq.keys[0]]
        if all(
            c.shape == first.shape and np.array_equal(c, first) for c in clocks.values()
        ):
            continue
        counts = ", ".join(f"'{key}' ({len(c)} frames)" for key, c in clocks.items())
        raise ValueError(
            f"{type(preprocessor).__name__} needs its inputs together in one "
            f"sample, but in '{seq.root_dir.name}' they are on different clocks: "
            f"{counts}. Inputs that share a clock -- identical timestamps, as "
            f"with a channel derived from another through timestamps_from -- are "
            f"grouped automatically. Channels on different clocks have to be "
            f"synchronized, with a method and a tolerance you choose: "
            f"run_preprocess(..., sync={{'reference': '{seq.keys[0]}', "
            f"'method': 'nearest', 'tolerance': <seconds>}})."
        )
    logger.info(
        "%-20s  inputs %s share one clock -- grouped row for row",
        preprocessor.__class__.__name__,
        ", ".join(preprocessor.input_keys),
    )
    return _SameClockFrames(dataset)


def run(
    preprocessor: Preprocessor,
    dataset_cls: type[Any],
    root_dir: str | Path,
    *,
    overwrite: bool = False,
    reuse: bool = False,
    output_format: str | None = None,
    sync: Any = None,
    **dataset_kwargs,
) -> None:
    """Run a preprocessor on a dataset and persist the output channel.

    Uses ``dataset.derived_path()`` to determine where each output file is
    written, so every dataset can control its own file layout.  Registration
    is written to ``root_dir/.apairo``.

    On an asynchronous dataset a preprocessor with several ``input_keys`` gets
    them in one sample when they share one clock (identical timestamps, as with
    a channel derived through ``timestamps_from``): they are zipped row for row,
    and the output is numbered and stamped by that clock. Inputs on different
    clocks are paired by *sync*, and the output is on the reference's clock.

    The output is written in *output_format* when given, else in the
    preprocessor's ``output_loader``, else in its input channel's format when
    that format can hold it, else in ``npys`` / ``npy`` -- see
    :class:`_OutputFormats`. Any registered format that writes is accepted, a
    plugin's included.

    Args:
        preprocessor: A :class:`~apairo.core.preprocessor.FramePreprocessor`
            or :class:`~apairo.core.preprocessor.SequencePreprocessor` instance.
        dataset_cls: Dataset class whose ``derived_path()`` defines file placement.
        root_dir: Dataset root directory (passed to ``dataset_cls.__init__``).
        overwrite: If ``False`` (default) and the output channel already holds
            data, raise :exc:`FileExistsError`.
        reuse: Recipe-addressed idempotency. When ``True``, an output already on
            disk whose registered recipe matches this preprocessor's declared
            config is left untouched (the run is a no-op); a *changed* recipe is
            regenerated, and a channel with no recipe, which this function did
            not write, is refused. The recipe hashes only declared attributes
            (never code) -- the public scalar ones, or ``get_config()`` when the
            preprocessor has one -- so it catches a parameter change but not an
            edit to ``__call__`` or an array-valued attribute -- use
            ``overwrite=True`` after changing the body.
        output_format: The format to write the output in, overriding the
            preprocessor's ``output_loader``.
        sync: How to pair inputs on different clocks of an asynchronous dataset:
            a dict of :meth:`~apairo.core.abstract_dataset.AbstractDataset.synchronize`
            arguments (``reference``, a channel name and required; ``method``;
            ``tolerance``), or the view ``synchronize()`` or ``load_view()``
            returned on the same data. Each output holds one frame per reference
            tick kept, with that tick's time. The parameters and a fingerprint
            of the channels are recorded under ``sync`` in ``.apairo``, and
            ``reuse`` compares both. Refused: an external clock, a matcher or
            interpolator that cannot be imported by name, and a view with
            further steps on it.

    Raises:
        FileExistsError: If output already exists and neither ``overwrite`` nor
            ``reuse`` is set, or whatever the flags when the run covers a split
            listing frames within sequences: run on the whole root instead.
            Also, before anything is deleted, if the output directory holds
            anything but the output, is a symbolic link, or is being written by
            another run.
        TypeError: If ``preprocessor`` is neither ``FramePreprocessor`` nor
            ``SequencePreprocessor``, or ``sync`` is neither a dict nor a
            synchronized view.
        ValueError: If a multi-input preprocessor's inputs are on different
            clocks of an asynchronous dataset and ``sync`` is not given, if
            ``sync`` cannot be applied or recorded, or if the output format is
            read-only or cannot hold the output.
    """
    root_dir = Path(root_dir)
    if not isinstance(preprocessor, (FramePreprocessor, SequencePreprocessor)):
        raise TypeError(
            f"preprocessor must be a FramePreprocessor or SequencePreprocessor, "
            f"got {type(preprocessor).__name__}."
        )
    requested = output_format or getattr(preprocessor, "output_loader", None)
    opened = list(preprocessor.input_keys)
    request = None
    if sync is not None:
        from apairo.dataset.async_layout.dataset import AsyncLayoutDataset

        if not issubclass(dataset_cls, AsyncLayoutDataset):
            raise ValueError(
                f"sync= pairs the channels of an asynchronous dataset; "
                f"{dataset_cls.__name__} is synchronous, its frames already hold "
                f"every channel. Run without it."
            )
        request = _sync.read_request(sync)
        opened = list(dict.fromkeys([*opened, *request.channels]))
    dataset = dataset_cls(root_dir, keys=opened, **dataset_kwargs)
    # A split listing frames within sequences selects some of each one's frames.
    frame_split = getattr(dataset, "_frame_filter", None) is not None
    outputs = _OutputFormats(
        preprocessor,
        requested,
        _input_format(dataset, preprocessor),
        # A stacked array, row i being frame i, could not hold them.
        stacked_ok=not frame_split,
    )
    # An input that is itself in the frame order of an older apairo passes it on:
    # this output is not in the current one either.
    seqs = dataset.sequences if getattr(dataset, "_is_root", False) else [dataset]
    in_old_order = getattr(type(seqs[0]), "_in_old_order", None)
    stale_input = in_old_order is not None and any(
        in_old_order(seq, key) for seq in seqs for key in seq.keys
    )
    label = type(preprocessor).__name__
    views: list = []
    if request is not None:
        views = _sync.synchronize(dataset, request, label)
        dataset = _SynchronizedFrames(dataset, views, preprocessor.input_keys)
    else:
        dataset = _group_same_clock(dataset, preprocessor)
    n = len(dataset)

    recipe = _recipe_key(
        preprocessor, requested, _sync.parameters(views) if views else None
    )
    targets = _output_targets(dataset, preprocessor.outputs, root_dir, dataset_cls)
    # What each sequence's registry keeps of the synchronization. The clocks are
    # the sequence's own, so this is too.
    sync_records: dict[Path, dict] = {}
    clock_owners: dict[Path, str | None] = {}
    for i, view in enumerate(views):
        directory = dataset.sequences[i].derived_path(0, preprocessor.outputs[0], "npy")
        registry = directory.parent.parent
        sync_records[registry] = _sync.record(view)
        clock_owners[registry] = _sync.shared_clock(view)
        total = len(view._channel_ts[view.reference])
        logger.info(
            "%-20s  %s  %d of %d '%s' frames kept",
            label,
            registry.name,
            len(view),
            total,
            view.reference,
        )
    registries = {
        registry: _declared_channels(registry, dataset_kwargs.get("declare"))
        for _, registry, _ in targets
    }
    for directory, registry, key in targets:
        # Only a run that had passed this check leaves a marker: an entry that
        # calls its leftover a raw channel comes from a scan made since.
        if not is_incomplete(directory):
            _refuse_collision(key, registries[registry], registry)
    # An input may be named by its alias, the output is named by its directory.
    read = set(opened) | {
        name
        for channels in registries.values()
        for name, meta in channels.items()
        if meta.get("alias") in opened
    }
    own = sorted(set(preprocessor.outputs) & read)
    if own:
        raise ValueError(
            f"{type(preprocessor).__name__}: output '{own[0]}' is also its own "
            f"input, and a recomputed output is removed before it is read. "
            f"Choose another output_key, then rename or remove the old channel."
        )

    # A run interrupted before it registered its output (Ctrl-C, a crash, an
    # exception in the preprocessor) leaves its marker behind: that output is
    # apairo's and incomplete, so it is removed, whatever the flags. Without
    # this the directory held data no channel entry accounted for, and neither
    # overwrite nor reuse could run again.
    leftover = {d for d, _, _ in targets if is_incomplete(d)}
    for directory, _, key in targets:
        if directory in leftover:
            _refuse_alive(directory, key)

    def holds_data(directory: Path) -> bool:
        return (
            directory not in leftover
            and directory.is_dir()
            and any(directory.iterdir())
        )

    def registered(key: str, registry: Path) -> dict | None:
        entry = registries[registry].get(key)
        return entry if isinstance(entry, dict) else None

    # A split listing frames covers part of each sequence, but an output is a
    # whole channel directory: reuse would skip the frames of this split, and
    # overwrite would delete those of the others.
    if frame_split:
        for directory, _, key in targets:
            if holds_data(directory):
                raise FileExistsError(
                    f"Output '{key}' already holds data ({directory}), and this "
                    f"run covers only the frames of a split: reusing it would "
                    f"skip them, replacing it would delete the other splits' "
                    f"frames. Run on the whole root (without split=), or delete "
                    f"the channel first."
                )

    # reuse: an output already on disk under an identical recipe is a no-op; a
    # changed recipe regenerates (the old output is stale). Without reuse, any
    # existing output still raises unless overwrite is set.
    def in_older_order(key: str) -> bool:
        if in_old_order is None:
            return False
        try:
            stored = dataset_cls(root_dir, keys=[key], **dataset_kwargs)
        except (OSError, ValueError, KeyError):
            return False
        sequences = stored.sequences if getattr(stored, "_is_root", False) else [stored]
        return any(in_old_order(seq, key) for seq in sequences)

    # With a sync, a channel whose clock or frame count changed since makes the
    # output stale too: the matching may not be the same any more.
    def up_to_date(directory: Path, registry: Path, key: str) -> bool:
        entry = registered(key, registry) or {}
        if not holds_data(directory) or entry.get("recipe") != recipe:
            return False
        if registry not in sync_records:
            return True
        was = entry.get("sync")
        return (
            isinstance(was, dict)
            and was.get("sources") == sync_records[registry]["sources"]
        )

    if (
        reuse
        and all(up_to_date(*target) for target in targets)
        and not any(in_older_order(key) for key in preprocessor.outputs)
    ):
        logger.info(
            "%-20s  %s  up to date (recipe match) -- skipped",
            preprocessor.__class__.__name__,
            root_dir.name,
        )
        return
    doomed: list[tuple[Path, Path, str]] = []
    for directory, registry, key in targets:
        if directory in leftover:
            # Of the run that was interrupted, or of the output it replaced.
            written = [f for f in formats() if f.writes]
            _refuse_foreign(key, directory, registries[registry], written, dataset)
            doomed.append((directory, registry, key))
            continue
        if not holds_data(directory):
            continue
        if not (overwrite or reuse):
            raise FileExistsError(
                f"Derived key '{key}' already exists (in {directory}). Pass "
                f"overwrite=True to recompute, or reuse=True to skip when the "
                f"recipe is unchanged."
            )
        if registered(key, registry) is None:
            raise FileExistsError(
                f"{directory} holds data apairo did not write as '{key}': it is "
                f"left alone. Delete it, or choose another output_key."
            )
        entry = registered(key, registry) or {}
        if not overwrite and "recipe" not in entry:
            raise FileExistsError(
                f"'{key}' already holds data that run_preprocess did not write (in "
                f"{directory}): reuse=True only recomputes its own outputs. Pass "
                f"overwrite=True to replace it, or choose another output_key."
            )
        stored = find_format(entry.get("loader"))
        _refuse_foreign(key, directory, registries[registry], [stored], dataset)
        doomed.append((directory, registry, key))
    seen = {d: _state(d, registries[r].get(key)) for d, r, key in targets}

    logger.info(
        "%-20s  %s  (%d frame%s)",
        preprocessor.__class__.__name__,
        root_dir.name,
        n,
        "s" if n != 1 else "",
    )

    # Every refusal is behind, save one: another run may have taken an output
    # since. The marker goes in first, so a run killed from here on, even while
    # it deletes the old output, leaves one known to be incomplete.
    _claim(targets)
    cleared: set[Path] = set()
    try:
        for registry in registries:
            registries[registry] = _declared_channels(
                registry, dataset_kwargs.get("declare")
            )
        for directory, registry, key in targets:
            if _state(directory, registries[registry].get(key)) != seen[directory]:
                raise FileExistsError(
                    f"Output '{key}' ({directory}) was written by another run "
                    f"while this one was starting. It is left as it is."
                )
        # Recomputed: the old output goes first, so files of a previous format
        # cannot be read back with the new ones.
        for directory, _, _ in doomed:
            cleared.add(directory)
            _clear(directory)
        cleared.update(directory for directory, _, _ in targets)
        if isinstance(preprocessor, FramePreprocessor):
            _run_frame(preprocessor, dataset, outputs)
        else:
            _run_sequence(preprocessor, dataset, outputs)
    except BaseException:
        # An error or Ctrl-C: nothing half-written stays behind. (A process
        # killed outright leaves the marker, and the next run removes it.)
        # An old output not reached yet is still whole, and stays.
        for directory, _, _ in targets:
            if directory in cleared:
                _discard(directory)
            elif directory in leftover:
                _abandon(directory)
            else:
                _release(directory)
        # The replaced outputs are gone: so is their declaration, or their key
        # would be declared with nothing behind it.
        for directory, registry, key in doomed:
            if directory not in cleared:
                continue
            try:
                remove_channel(registry, key)
            except (KeyError, FileNotFoundError):
                pass  # declared elsewhere (a declaration file), not in channels.yaml
        raise

    keys = preprocessor.outputs
    provenance: dict[str, Any] = {}
    logger.info("Done  ->  '%s' registered in %s", "', '".join(keys), root_dir)
    # Files land per sequence (derived_path routes each frame to its sub-sequence),
    # so on a root the channel must be declared in *each* sequence's channels.yaml
    # -- a single root-level registration would be unloadable. A single sequence
    # (root_dir is the sequence dir) registers once, unchanged.
    # Only the asynchronous family reads its frames by the versioned rule.
    versioned = in_old_order is not None and not stale_input
    marks = {"frame_order": FRAME_ORDER} if versioned else {}
    for seq_dir in dict.fromkeys(registry for _, registry, _ in targets):
        timestamps_from = preprocessor.timestamps_from
        if seq_dir in sync_records:
            # On the reference's clock, whatever the preprocessor declares; and
            # not shared with it once a frame was dropped.
            timestamps_from = clock_owners[seq_dir]
            provenance = {"sync": sync_records[seq_dir]}
        for key in keys:
            dataset_cls.register_channel(
                seq_dir,
                key,
                outputs.name_of(key),
                timestamps_from=timestamps_from,
                sources=preprocessor.sources,
                recipe=recipe,
                **marks,
                **provenance,
            )
    # Registered: the output is complete.
    for directory, _, _ in targets:
        (directory / _IN_PROGRESS).unlink(missing_ok=True)


def _refuse_alive(directory: Path, key: str) -> None:
    marker = directory / _IN_PROGRESS
    if _run_is_alive(marker):
        raise FileExistsError(
            f"Output '{key}' is being written by a run in progress "
            f"({directory}). Wait for it to finish, or choose another "
            f"output_key. If that run is gone, delete {marker}."
        )


def _state(directory: Path, entry: Any) -> tuple:
    """What a run checks of an output before it replaces it."""
    names = {p.name for p in directory.iterdir()} if directory.is_dir() else set()
    return names - {_IN_PROGRESS}, entry


def _claim(targets: list[tuple[Path, Path, str]]) -> None:
    """Mark every output directory as this run's, or none: a marker is created
    by one run only, and one left by a run that is gone is taken over under the
    registry's lock, so two runs cannot both take it."""
    undo: list[tuple[Any, Path]] = []
    try:
        for directory, registry, key in targets:
            directory.mkdir(parents=True, exist_ok=True)
            marker = directory / _IN_PROGRESS
            with config_lock(registry):
                if marker.exists():
                    _refuse_alive(directory, key)
                    logger.info(
                        "Removing the incomplete output '%s' of an interrupted "
                        "run (%s).",
                        key,
                        directory,
                    )
                    marker.write_text(_owner(), encoding="utf-8")
                    undo.append((_abandon, directory))
                else:
                    with open(marker, "x", encoding="utf-8") as f:
                        f.write(_owner())
                    undo.append((_release, directory))
    except BaseException:
        for back, directory in undo:
            back(directory)
        raise


def _owner() -> str:
    return f"{socket.gethostname()}\n{os.getpid()}\n"


def _release(directory: Path) -> None:
    """Take this run's marker back, and the directory if it was made for it."""
    with contextlib.suppress(OSError):
        (directory / _IN_PROGRESS).unlink(missing_ok=True)
        directory.rmdir()  # only when empty


def _abandon(directory: Path) -> None:
    """Leave an incomplete output as nobody's: the next run removes it, even if
    this process is still there."""
    with contextlib.suppress(OSError):
        (directory / _IN_PROGRESS).write_text("")


def _clear(directory: Path) -> None:
    """Empty *directory*, whose content was checked, but for the marker. A
    symbolic link in it is removed, never followed."""
    for path in list(directory.iterdir()):
        if path.name == _IN_PROGRESS:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def _discard(directory: Path) -> None:
    """Remove a half-written output; its marker last, so that what cannot be
    removed is still known to be incomplete."""
    try:
        _clear(directory)
    except OSError:
        _abandon(directory)
    else:
        _release(directory)


def _run_is_alive(marker: Path) -> bool:
    """Whether the run that wrote *marker* is still going: it ran on this host,
    and its process exists. A marker without a readable owner, or from another
    host, cannot be told from a leftover, and is taken for one. Nor can any
    marker on Windows, where ``os.kill(pid, 0)`` is a Ctrl+C, not a probe."""
    if os.name == "nt":
        return False
    try:
        host, pid = marker.read_text(encoding="utf-8").split()[:2]
        if host != socket.gethostname() or int(pid) == os.getpid():
            return False
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # the process exists, under another user
    except (OSError, ValueError):
        return False
    return True


def _run_frame(
    preprocessor: FramePreprocessor, dataset, outputs: _OutputFormats
) -> None:
    """One call per frame. A per-frame format gets each output as it comes; a
    stacked one gets each sequence's outputs stacked, once the run is over."""
    n = len(dataset)
    seq_timestamps: dict[Path, list] = {}
    stacks: dict[tuple[Path, str], tuple[Format, list[tuple[int, np.ndarray]]]] = {}

    # The sequence a frame belongs to is the directory its output lands in.
    probe = preprocessor.outputs[0]
    current: Path | None = None

    for idx, sample in enumerate(dataset):
        logger.debug("[%d/%d]", idx + 1, n)
        sequence = dataset.derived_path(idx, probe, ".npy").parent
        if sequence != current:
            current = sequence
            preprocessor.start_sequence()
        results = _outputs_to_numpy(preprocessor, preprocessor(sample))
        chosen = outputs.choose_all(results, frame=True)
        for key, result in results.items():
            fmt = chosen[key]
            outputs.check_frame(key, result)
            path = dataset.derived_path(idx, key, _ext(fmt))
            if fmt.per_frame:
                fmt.write_frame(path, result)
            else:
                # A copy: the preprocessor may return the same buffer again.
                stacks.setdefault((path.parent, key), (fmt, []))[1].append(
                    (idx, result.copy())
                )
            if sample.timestamp is not None:
                seq_timestamps.setdefault(path.parent, []).append(sample.timestamp)

    # One format for the channel: it is settled on every sequence before the
    # first one is written.
    for (_, key), (fmt, rows) in stacks.items():
        if outputs.chosen[key].per_frame:
            continue  # settled by an earlier sequence
        if len({row.shape for _, row in rows}) == 1:
            if not outputs.check_sequence(key, np.stack([row for _, row in rows])):
                outputs.per_frame_instead(key)
        elif key in outputs.automatic:
            # Chosen on frame 0, the stacked format cannot hold frames of
            # several shapes; nothing is written yet, so write them per frame.
            outputs.per_frame_instead(key)
        else:
            raise ValueError(
                f"{preprocessor.__class__.__name__}: output '{key}' changes shape "
                f"from frame to frame, so it cannot be stacked into one "
                f"'{fmt.name}' array; write it per frame (npys)."
            )
    for (directory, key), (_, rows) in stacks.items():
        fmt = outputs.chosen[key]
        if fmt.per_frame:
            for idx, row in rows:
                outputs.check_frame(key, row)
                fmt.write_frame(dataset.derived_path(idx, key, _ext(fmt)), row)
        else:
            fmt.write_channel(directory, key, np.stack([row for _, row in rows]))
    for directory, timestamps in seq_timestamps.items():
        np.savetxt(directory / "timestamps.txt", timestamps)


def _run_sequence(
    preprocessor: SequencePreprocessor, dataset, outputs: _OutputFormats
) -> None:
    """One call per sequence -- so it never crosses a sequence boundary. A
    stacked format gets the result as one array in the sequence's channel
    directory (``<seq>/<key>/``); a per-frame format gets one file per row, the
    layout a FramePreprocessor produces, which is what lets a multi-sequence
    ProfiledDataset (e.g. Rellis) find it per sequence."""
    # Per-sequence groups of global frame indices; datasets that do not expose a
    # sequence structure are treated as one sequence.
    groups = getattr(dataset, "_seq_groups", None) or {None: list(range(len(dataset)))}
    # Where each stacked output was written, in case a later sequence cannot be.
    stacked: dict[str, list[tuple[Path, list[int]]]] = {}

    for indices in groups.values():
        if not indices:
            continue
        # Per-sequence clock, taken from the frames as they are read, so each
        # sequence's output gets its own timestamps.txt of the right length.
        # Empty for a clockless dataset -> nothing written.
        seq_ts: list[float] = []

        def frames(indices=indices, seq_ts=seq_ts):
            # One frame at a time: the preprocessor receives an iterator, and
            # a sequence is not held in memory on its behalf.
            for i in indices:
                sample = dataset[i]
                if sample.timestamp is not None:
                    seq_ts.append(sample.timestamp)
                yield sample

        stream = frames()
        preprocessor.start_sequence()
        results = _outputs_to_numpy(preprocessor, preprocessor(stream))
        for _ in stream:  # frames the preprocessor did not read: their times
            pass
        chosen = outputs.choose_all(results, frame=False)
        for key, result in results.items():
            if not outputs.check_sequence(key, result):
                old, chosen[key] = chosen[key], outputs.per_frame_instead(key)
                outputs.check_sequence(key, result)
                for directory, rows in stacked.pop(key, []):
                    _unstack(dataset, directory, key, rows, old, chosen[key])
        for key, result in results.items():
            fmt = chosen[key]
            directory = dataset.derived_path(indices[0], key, _ext(fmt)).parent
            if fmt.per_frame:
                if len(result) != len(indices):
                    raise ValueError(
                        f"{preprocessor.__class__.__name__} returned {len(result)} "
                        f"rows for key '{key}' on a {len(indices)}-frame sequence; "
                        f"a sequence preprocessor written per frame ('{fmt.name}') "
                        f"must return one row per input frame."
                    )
                for row, idx in zip(result, indices, strict=True):
                    fmt.write_frame(
                        dataset.derived_path(idx, key, _ext(fmt)), _to_numpy(row)
                    )
                if seq_ts:
                    np.savetxt(directory / "timestamps.txt", seq_ts)
            else:
                if isinstance(dataset, _SynchronizedFrames) and len(result) != len(
                    indices
                ):
                    raise ValueError(
                        f"{preprocessor.__class__.__name__} returned {len(result)} "
                        f"rows for key '{key}' on {len(indices)} synchronized "
                        f"frames: with sync=, an output holds one row per kept "
                        f"reference frame, or it would have no clock."
                    )
                fmt.write_channel(directory, key, result)
                if seq_ts and len(seq_ts) == len(result):
                    np.savetxt(directory / "timestamps.txt", seq_ts)
                stacked.setdefault(key, []).append((directory, indices))


def _unstack(
    dataset, directory: Path, key: str, indices: list[int], old: Format, new: Format
) -> None:
    """Rewrite the output an earlier sequence stored stacked, in *old*, one file
    per frame in *new*: a channel has one format in all its sequences."""
    names = old.owned_names(directory, key)
    loader = old.open(directory, {"loader": old.name})
    if names is None or len(loader) != len(indices):
        raise ValueError(
            f"Output '{key}' was stored in the '{old.name}' format for "
            f"{directory.parent.name}, and a later sequence, whose rows differ in "
            f"shape, cannot be; nor can the first be rewritten one file per frame. "
            f"Choose a per-frame format with output_format=."
        )
    for row, idx in enumerate(indices):
        new.write_frame(
            dataset.derived_path(idx, key, _ext(new)), np.array(loader[row])
        )
    del loader  # closed before its files go
    for name in names:
        path = directory / name
        shutil.rmtree(path) if path.is_dir() else path.unlink()
