import copy
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
)

import numpy as np

if TYPE_CHECKING:
    from apairo.core.chain import InferenceView
    from apairo.core.filtered_view import FilteredView
    from apairo.core.synchronized_view import ChannelStrategy, Tolerance
from . import abstract_loader
from ._ops import Op, records
from .config import Calibration, read_calibration
from .sample import Sample
from .utils.exceptions import KeysDuplicateError, KeysEmptyError
from .utils.indexing import from_end
from .utils.typing import _Key


class FrameRef(NamedTuple):
    """Where a global frame index comes from -- for layout-aware tooling.

    Returned by :meth:`AbstractDataset.frame_info`. Lets a visualizer or splitter
    map a flat index back to its origin without reaching into private timeline
    state.

    Attributes:
        sequence: Sub-sequence the frame belongs to (``None`` for a single,
            unnamed sequence).
        channel: Channel that produced the event -- asynchronous datasets
            interleave channels, so one event is one channel. ``None`` for a
            synchronous frame, which is *all* channels at the same row.
        row: Frame index within that channel/sequence.
    """

    sequence: str | None
    channel: str | None
    row: int


class _ChannelStep:
    """Pipeline step for ``transform(key, fn)`` -- module-level (not a closure)
    so a transformed dataset stays picklable for spawn-based DataLoader workers."""

    __slots__ = ("key", "fn", "output")

    def __init__(self, key: str, fn: Callable, output: str | None) -> None:
        self.key, self.fn, self.output = key, fn, output

    def __call__(self, sample: Sample) -> Sample:
        if self.key in sample.data:
            result = self.fn(sample.data[self.key])
            sample.data[self.output if self.output is not None else self.key] = result
        return sample


class _PreprocessorStep:
    """Pipeline step for ``transform(preprocessor)`` -- lazy preview publishing
    the result under *output* (single-output, renameable) or under every
    declared ``output_keys`` (multi-output). Module-level for picklability,
    like _ChannelStep."""

    __slots__ = ("preprocessor", "output")

    def __init__(self, preprocessor, output: str | None) -> None:
        self.preprocessor, self.output = preprocessor, output

    def __call__(self, sample: Sample) -> Sample:
        from apairo.core.preprocessor import as_output_dict

        missing = [k for k in self.preprocessor.input_keys if k not in sample.data]
        if missing:
            raise KeyError(
                f"{type(self.preprocessor).__name__} needs input channels "
                f"{missing} absent from the sample (available: "
                f"{sorted(sample.data)})."
            )
        result = self.preprocessor(sample)
        if self.output is not None:
            sample.data[self.output] = result
        else:
            sample.data.update(as_output_dict(self.preprocessor, result))
        return sample


_IN_PLACE_DEFAULT_CHANGES = (
    "transform() modifies the dataset it is called on and returns it. In "
    "apairo 0.12 it will return a new dataset and leave this one unchanged. "
    "Assign the result (`ds = ds.transform(...)`) and pass in_place=False to "
    "adopt the new behaviour now, or in_place=True to keep modifying the "
    "dataset; either silences this warning."
)


class AbstractDataset(ABC):
    """Base class for all robot datasets.

    Subclasses must implement ``__len__`` and ``_load``.
    ``_load(idx)`` must return a :class:`~apairo.core.sample.Sample` with raw data
    (no transforms applied).  ``__getitem__`` and ``__iter__`` are provided by
    this base class: ``__getitem__`` applies registered transforms on top of
    ``_load``; iteration uses index-based access over ``__len__``.

    Attributes:
        available_keys: Frozenset of channel names this dataset type can provide.
        keys: Active channels loaded for this instance.
        timestamps: The dataset's clock. Per-channel timestamp arrays
            (asynchronous), a single shared per-frame array (synchronous with a
            clock), or ``None`` when the dataset carries no clock.
        synchronous: Structural flag -- ``True`` when index ``i`` is a co-captured
            frame across all channels. Backs :attr:`is_synchronous`; independent
            of whether :attr:`timestamps` is set.
        loaders: Per-channel loader objects.
        calibration: Sensor extrinsics -- see :attr:`calibration`.
    """

    available_keys: ClassVar[frozenset[str]] = frozenset()
    """Channels this dataset type can provide.  Override in each concrete class."""

    timestamps: dict | np.ndarray | None
    loaders: dict[_Key, abstract_loader.AbstractLoader]
    synchronous: bool
    profile: dict[_Key, str] | None
    # Lazily created by transform(); read via getattr with a default everywhere.
    _pipeline: list[Callable[[Sample], Sample]]
    _drop_keys: set[str]
    # The call that produced this dataset (see apairo.core._ops); None on a
    # dataset built directly, which the chain treats as a source.
    _op: Op | None = None

    def _set_keys(self, keys: list[_Key]) -> None:
        if len(keys) == 0:
            raise KeysEmptyError
        if len(set(keys)) != len(keys):
            raise KeysDuplicateError
        self._keys = keys

    @property
    def keys(self) -> list[_Key]:
        return self._keys

    @keys.setter
    def keys(self, keys: list[_Key]) -> None:
        self._set_keys(keys)

    @property
    def is_synchronous(self) -> bool:
        """True when index ``i`` addresses a co-captured frame across all channels
        (no cross-channel matching needed).

        This is a **structural** property -- it does *not* mean the frame is
        clockless. A synchronous dataset may still expose a per-frame clock via
        :attr:`timestamps` (e.g. Rellis-3D frames carry a timestamp yet
        ``lidar[i]`` and ``labels[i]`` are the same sample). Alignment and the
        presence of a clock are orthogonal.
        """
        synchronous = getattr(self, "synchronous", None)
        if synchronous is None:  # legacy leaves predating the explicit flag
            synchronous = getattr(self, "timestamps", None) is None
        return synchronous

    @property
    def calibration(self) -> Calibration:
        """Sensor extrinsics for this dataset, as a :class:`~apairo.core.config.Calibration`.

        Keys follow ``"<parent>_to_<child>"`` and values are 4x4 float64 matrices.
        Resolve any pair with ``ds.calibration.get_tf(source, target)``.

        Read from ``<root_dir>/.apairo/calibration.yaml`` -- every dataset with a
        ``root_dir`` exposes its extrinsics, not just :class:`RawDataset`. Empty when
        no calibration file exists, or the dataset has no on-disk root (e.g. a
        cached or concatenated view). The async family overrides this to merge
        per-sequence tables (see :class:`~apairo.core.root_sequence.RootSequenceMixin`).
        """
        root = getattr(self, "root_dir", None)
        return read_calibration(root) if root is not None else Calibration()

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __repr__(self) -> str:
        # Built from what the dataset already holds: printing never loads data.
        parts = [f"n={len(self)}"]
        # Absent on a single sequence and on data with no sequence structure.
        sequence_ids = getattr(self, "sequence_ids", None)
        if sequence_ids is not None:
            parts.append(f"sequences={len(sequence_ids)}")
        parts.append(f"keys={list(self.keys)}")
        root = getattr(self, "root_dir", None)
        if root is not None:
            parts.append(f"root={str(root)!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    def transform(
        self,
        key_or_fn,
        fn: Callable | None = None,
        output: str | None = None,
        keep: bool = True,
        in_place: bool | None = None,
    ) -> "AbstractDataset":
        """Register a transform in the pipeline, applied at access time.

        Use the returned dataset: ``ds = ds.transform(...)``. In 0.12
        ``transform()`` will return a new dataset and leave the one it is
        called on unchanged, like ``synchronize``, ``window``, ``filter``,
        ``select`` and ``cache`` already do (see *Returned dataset* below).

        Two forms:

        **Per-channel** -- ``transform(key, fn, output=None, keep=True)``

        ``fn`` receives ``sample.data[key]`` and returns the transformed value.
        By default the result overwrites ``key``.  Pass ``output`` to publish it
        as a new channel while leaving ``key`` untouched::

            ds = ds.transform("lidar", RangeFilter(max=50), output="lidar_f")
            ds = ds.transform("lidar_f", Normalize())     # reads published channel

        Set ``keep=False`` together with ``output`` to drop the published channel
        from the final sample (useful for intermediate results)::

            ds = ds.transform("lidar", compute_mask, output="_mask", keep=False)
            ds = ds.transform(lambda s: apply_mask(s, "_mask"))

        **Sample-level** -- ``transform(fn)``

        ``fn`` receives and returns the full :class:`~apairo.core.sample.Sample`.
        Use this when an operation must touch several channels consistently::

            def range_filter(sample):
                mask = sample.data["lidar"][:, :3].max(axis=1) < 50
                sample.data["lidar"]  = sample.data["lidar"][mask]
                sample.data["labels"] = sample.data["labels"][mask]
                return sample

            ds = ds.transform(range_filter)

        **Preprocessor** -- ``transform(preprocessor)``

        A :class:`~apairo.core.preprocessor.FramePreprocessor` runs lazily:
        its result is published under its declared ``output_key`` (override
        with ``output=``) at access time, nothing is written to disk.  This
        is how to preview a preprocess before materializing it::

            p = TravLabel()
            preview = ds.transform(p, in_place=False)   # lazy, nothing written
            preview[42].data["trav_label"]              # inspect, iterate on p
            ds.run_preprocess(p)                        # materialize once satisfied

        A multi-output preprocessor (``output_keys``) publishes every key of
        its returned dict; ``output=`` cannot rename it.

        A :class:`~apairo.core.preprocessor.SequencePreprocessor` is rejected:
        it needs the full sequence at once, materialization is the point.

        All forms compose in registration order.

        **Returned dataset** -- ``in_place``

        - ``in_place=False`` returns an independent copy that shares loaders
          and indices but owns its pipeline (the steps already registered are
          inherited), and leaves ``self`` untouched. This becomes the default
          in 0.12::

              base = Rellis3DDataset(root, keys=["lidar"])
              v1 = base.transform(augment_v1, in_place=False)
              v2 = base.transform(augment_v2, in_place=False)   # independent

        - ``in_place=True`` registers the step on ``self`` and returns
          ``self``.
        - Left unset, it behaves as ``in_place=True`` and emits a
          :class:`FutureWarning`, because the default changes in 0.12. Code
          that assigns the result (``ds = ds.transform(...)``) gives the same
          result either way; pass ``in_place`` to silence the warning.

        .. warning::
            Until 0.12, ``v1 = ds.transform(a)`` and ``v2 = ds.transform(b)``
            leave ``v1 is v2 is ds`` with *both* steps stacked. To build
            independent variants, pass ``in_place=False``.
        """
        step: Callable[[Sample], Sample]
        drop_key: str | list[str] | None = output
        if fn is None:
            from apairo.core.preprocessor import (
                FramePreprocessor,
                Preprocessor,
                SequencePreprocessor,
            )

            if isinstance(key_or_fn, type) and issubclass(key_or_fn, Preprocessor):
                raise TypeError(
                    f"transform() expects a preprocessor instance, not the "
                    f"class -- did you mean transform({key_or_fn.__name__}())?"
                )
            if isinstance(key_or_fn, SequencePreprocessor):
                raise TypeError(
                    f"{type(key_or_fn).__name__} is a SequencePreprocessor: "
                    f"it needs the full sequence at once and cannot run "
                    f"lazily. Materialize it with run_preprocess() instead."
                )
            if isinstance(key_or_fn, FramePreprocessor):
                if output is not None and key_or_fn.output_keys is not None:
                    raise TypeError(
                        f"output= cannot rename the multi-output "
                        f"{type(key_or_fn).__name__} (output_keys="
                        f"{key_or_fn.output_keys})."
                    )
                drop_key = [output] if output is not None else key_or_fn.outputs
                step = _PreprocessorStep(key_or_fn, output)
            elif not callable(key_or_fn):
                raise TypeError(
                    f"transform(fn) expects a callable sample->sample or a "
                    f"FramePreprocessor; got {key_or_fn!r}. For a "
                    f"per-channel transform use transform(key, fn)."
                )
            else:
                step = key_or_fn
        else:
            key = key_or_fn
            if not isinstance(key, str) or not callable(fn):
                raise TypeError(
                    f"transform(key, fn) expects a channel name then a callable; "
                    f"got transform({key_or_fn!r}, {fn!r}). Arguments reversed?"
                )
            step = _ChannelStep(key, fn, output)

        if in_place is None:
            warnings.warn(_IN_PLACE_DEFAULT_CHANGES, FutureWarning, stacklevel=2)
            in_place = True
        target = self if in_place else self._branch()

        if not hasattr(target, "_pipeline"):
            target._pipeline = []
        target._pipeline.append(step)

        if drop_key is not None and not keep:
            if not hasattr(target, "_drop_keys"):
                target._drop_keys = set()
            keys = drop_key if isinstance(drop_key, list) else [drop_key]
            target._drop_keys.update(keys)

        return target

    def _branch(self) -> "AbstractDataset":
        """Independent branch of this dataset: a shallow copy sharing loaders
        and indices but owning its transform pipeline."""
        clone = copy.copy(self)
        # copy() goes through __getstate__, which drops what a pickled copy
        # does without (the recipe behind a cache); a branch keeps it all.
        clone.__dict__.update(self.__dict__)
        clone._pipeline = list(getattr(self, "_pipeline", []))
        clone._drop_keys = set(getattr(self, "_drop_keys", set()))
        return clone

    def _apply_transforms(self, sample: Sample) -> Sample:
        for fn in getattr(self, "_pipeline", []):
            sample = fn(sample)
        for key in getattr(self, "_drop_keys", set()):
            sample.data.pop(key, None)
        return sample

    @records("select")
    def select(self, keys: list[str]) -> "AbstractDataset":
        """Return a view of this dataset restricted to *keys*.

        Calls ``self[idx]`` (transforms applied) then projects to the requested
        channels.  The primary use case is narrowing scope before caching::

            ds = ds.transform("lidar", expensive_ground_prior, output="ground_prior")
            ds_prior = ds.select(["ground_prior"]).cache()

        Returns:
            :class:`~apairo.core.channel_view.ChannelView`
        """
        from apairo.core.channel_view import ChannelView

        return ChannelView(self, keys)

    @records("cache")
    def cache(self) -> "AbstractDataset":
        """Materialise all samples into RAM and return a cached dataset.

        The full dataset is iterated once at call time; all subsequent accesses
        are served from memory with no I/O.  Use after ``.filter()`` or
        ``.select()`` to keep the memory footprint manageable::

            ds_prior = ds.select(["ground_prior"]).cache()

        .. warning::
            All samples are loaded into RAM.  Ensure the dataset fits in memory
            before calling.

        Returns:
            :class:`~apairo.core.cached_dataset.CachedDataset`
        """
        from apairo.core.cached_dataset import CachedDataset

        return CachedDataset(self)

    def export(
        self,
        dest: "str | Path",
        *,
        overwrite: bool = False,
        link: bool = False,
    ) -> "Path":
        """Copy this dataset's sequences x channels into *dest* as a new root.

        The write-side dual of loading: a structural subset (sequences from
        :meth:`filter_sequences`, channels from the ``keys=`` a ``RawDataset``
        was opened with) is copied out to a fresh, self-contained root, with the
        ``.apairo`` sidecars regenerated so ``apairo status`` on the copy reports
        exactly the exported channels -- unlike an ``rsync``, which leaves the
        sidecars referencing channels that were not copied::

            (RawDataset(root, keys=["lidar", "trav_gt"])
                .filter_sequences(["s1", "s2"])
                .export("/data/subset"))

        Terminal (returns the destination path), not a chainable view.

        v1 covers the asynchronous ``RawDataset`` family, whole sequences x
        whole channels: a pure file copy plus regenerated sidecars. A re-clocked
        (``synchronize``), cached, windowed, transformed or frame-filtered view is
        rejected -- rewriting samples through the writers is a separate regime.

        Args:
            dest: Destination root directory. Created if absent; must be empty
                unless *overwrite* is set.
            overwrite: Replace a previous export at *dest*, deleted once nothing
                can refuse the new one any more. Any other non-empty directory is
                refused, and so is an export to which a file, a sequence or a
                channel was added since.
            link: Hardlink data files when *dest* is on the source filesystem
                (near-free), falling back to a copy otherwise. Hardlinks share
                inodes -- safe for apairo's write-once frames.

        Returns:
            The destination :class:`~pathlib.Path`.
        """
        from apairo.dataset.export import export_dataset

        return export_dataset(self, dest, overwrite=overwrite, link=link)

    @records("concat")
    def concat(self, *others: "AbstractDataset") -> "AbstractDataset":
        """Concatenate this dataset with *others* along the frame axis.

        Sugar for ``ConcatDataset([self, *others])``.  Symmetric counterpart
        to :meth:`join`, which merges along the channel axis::

            # frame axis  — more samples, same channels
            combined = ds_kitti.concat(ds_goose)

            # channel axis — same samples, more channels
            combined = ds_base.join(ds_prior)

        Returns:
            :class:`~apairo.dataset.concat.ConcatDataset`
        """
        from apairo.dataset.concat import ConcatDataset

        return ConcatDataset([self, *others])

    @records("repeat")
    def repeat(self, n: int) -> "AbstractDataset":
        """Repeat this dataset *n* times along the frame axis.

        Sugar for ``ConcatDataset([self] * n)``.  With stochastic transforms
        each copy produces independently-augmented samples, effectively giving
        *n* times more gradient updates per epoch::

            ds_aug = ds_train.transform(SparseAugment(...)).repeat(4)

        Args:
            n: Number of repetitions (must be >= 1).

        Returns:
            :class:`~apairo.dataset.concat.ConcatDataset`
        """
        from apairo.dataset.concat import ConcatDataset

        if not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        return ConcatDataset([self] * n)

    @records("join")
    def join(
        self,
        *others: "AbstractDataset",
        on_collision: 'Literal["raise", "last"]' = "raise",
    ) -> "AbstractDataset":
        """Merge channels from this dataset and *others* into a single dataset.

        Sugar for ``ZipDataset(self, *others)``.  All datasets must have the
        same length.  Transforms registered on each parent are applied before
        merging::

            combined = ds_base.join(ds_prior)
            combined[0].data  # union of both datasets' channels

        Args:
            others: One or more datasets of the same length as ``self``.
            on_collision: ``"raise"`` (default) or ``"last"``.

        Returns:
            :class:`~apairo.dataset.zip.ZipDataset`
        """
        from apairo.dataset.zip import ZipDataset

        return ZipDataset(self, *others, on_collision=on_collision)

    @records("filter_sequences")
    def filter_sequences(self, seq_ids) -> "FilteredView":
        """Return a FilteredView restricted to frames from *seq_ids*.

        Requires ``frame_sequence_ids`` to be available on this dataset
        (provided by :class:`~apairo.core.profiled_dataset.ProfiledDataset`
        and :class:`~apairo.core.filtered_view.FilteredView`)::

            ds_train = ds_filtered.filter_sequences(train_seqs)
            ds_val   = ds_filtered.filter_sequences([val_seq])

        Args:
            seq_ids: Sequence names, in any collection (one name alone is
                accepted). A sequence that an earlier filter emptied gives no
                frame.

        Raises:
            KeyError: If a name is not a sequence of this dataset.
        """
        ids = self.frame_sequence_ids
        names = {seq_ids} if isinstance(seq_ids, str) else set(seq_ids)
        # The frames answer for most calls; what they do not show may be a
        # sequence with no frame left.
        unknown = names - set(ids.tolist())
        if unknown:
            known = self._sequence_names()
            unknown -= known
            if unknown:
                raise KeyError(
                    f"filter_sequences(): no sequence "
                    f"{sorted(map(str, unknown))} in this dataset. Available: "
                    f"{sorted(map(str, known))}."
                )
        return self.filter(np.flatnonzero([i in names for i in ids.tolist()]))

    @records("filter")
    def filter(
        self,
        key_or_fn_or_indices,
        fn: Callable | None = None,
    ) -> "FilteredView":
        """Return a filtered view of this dataset.

        Three forms:

        **Pre-computed indices or mask** -- ``filter(indices)``

        Pass a previously saved index array directly — no sweep::

            np.save("valid.npy", view.indices)
            # later:
            view = ds.filter(np.load("valid.npy"))

        A boolean array is a mask, one entry per frame: ``True`` keeps the
        frame (``ds.filter(scores > 0.5)``).

        **Sample-level** -- ``filter(fn)``

        ``fn`` receives the full :class:`~apairo.core.sample.Sample` (transforms
        applied) and returns ``True`` to keep the frame.  Sweeps the full
        dataset once::

            ds.filter(lambda s: s.data["lidar"].shape[0] > 100)

        **Per-channel** -- ``filter(key, fn)``

        ``fn`` receives *key*'s value and returns ``True`` to keep the frame. The
        predicate evaluates the channel's **stored data, before access-time
        transforms** -- filtering operates on channels, not on transformed
        views -- and it does so on a filtered or selected view as on the
        dataset itself. To filter on a *derived* version of a channel, publish
        it under its own name (``transform(key, fn, output="derived")``) and
        filter on that channel, which is then computed for each frame::

            ds.filter("trav_gt", lambda gt: (gt == 1).sum() >= 50)

        Only available on synchronous datasets -- in an asynchronous timeline
        each index holds a single channel, so a per-channel sweep is undefined.
        Call :meth:`synchronize` first.

        Returns:
            :class:`~apairo.core.filtered_view.FilteredView`
        """
        from apairo.core.filtered_view import FilteredView

        if isinstance(key_or_fn_or_indices, (np.ndarray, list)):
            return FilteredView(self, key_or_fn_or_indices)
        if fn is None and isinstance(key_or_fn_or_indices, (range, tuple)):
            return FilteredView(self, np.asarray(key_or_fn_or_indices, dtype=int))

        if fn is None:
            indices = [i for i in range(len(self)) if key_or_fn_or_indices(self[i])]
        else:
            key = key_or_fn_or_indices
            if not self.is_synchronous:
                raise ValueError(
                    "Per-channel filter is undefined on an asynchronous dataset: "
                    "each timeline index holds a single channel. Call "
                    ".synchronize() first, or use the sample-level form "
                    "filter(fn)."
                )
            indices = [i for i in range(len(self)) if fn(self._stored_channel(key, i))]

        return FilteredView(self, indices)

    def _stored_channel(self, key: str, idx: int) -> Any:
        """Channel *key* of frame *idx* as it is stored, before the transforms
        registered on this dataset -- what ``filter(key, fn)`` evaluates.

        A channel that is not stored but published by a transform
        (``output=``) is computed. Views that only select frames or channels
        delegate to their parent, so the answer does not depend on the view.
        """
        if self._reads_channel(key):
            return self.load(key, idx)
        data = self._load(idx).data
        if key in data:
            return data[key]
        data = self[idx].data
        if key not in data:
            raise KeyError(
                f"filter(): no channel {key!r} in this dataset (it holds "
                f"{sorted(data)})."
            )
        return data[key]

    def inference(
        self, outputs: "str | list[str]", causal: bool = False
    ) -> "InferenceView":
        """The chain of this dataset as deployed: what *outputs* need, no more.

        Reads back how the dataset was built (every dataset method records its
        call, every dataset keeps its transform steps) and returns a new
        dataset running that chain without:

        - steps that do not lead to *outputs* -- pruned from what each step
          reads and writes (``transform(key, fn, output=...)`` and
          preprocessors declare it; a sample-level function can declare
          ``input_keys`` / ``output_keys``, otherwise it is opaque and kept);
        - steps marked ``inference = False`` -- augmentations;
        - ``cache()`` and ``repeat()``, which change speed or epoch length.

        Frame filters (``filter``, ``filter_sequences``, ``filter_split``) are
        kept, so a validation split stays a validation split::

            train = RawDataset(root, keys=["lidar", "pose", "trav_gt"])
            train = train.synchronize(reference="lidar")
            train = train.transform("lidar", RangeFilter(max=40.0))
            train = train.transform("lidar", RandomRotation(axis="z"))
            train = train.transform(TravModel(ckpt))   # writes trav_pred

            val = train.filter_sequences(val_ids).inference(["trav_pred", "trav_gt"])
            print(val.summary)       # kept / removed / flagged, step by step
            infer = train.inference(["trav_pred"]).on(other_recording)

        The result holds only *outputs* in its samples. It is a snapshot:
        steps added to ``self`` afterwards do not reach it.

        Args:
            outputs: The channel(s) the deployed chain must produce.
            causal: Refuse a chain that needs future events (a
                ``synchronize`` strategy other than ``"previous"``, an
                interpolator) instead of flagging it.

        Returns:
            :class:`~apairo.core.chain.InferenceView`, with ``.summary``,
            ``.on(source)`` and ``.save(path)``.

        Raises:
            ValueError: If an output is not produced by the chain, or if
                *causal* and the chain is not.
        """
        from apairo.core.chain import inference

        return inference(self, outputs, causal=causal)

    @records("window")
    def window(
        self,
        size: int,
        stride: int = 1,
        reduce: Callable | None = None,
        boundary: str = "clip",
    ) -> "AbstractDataset":
        """Group each frame with its temporal neighbours, then reduce to one sample.

        Returns a view whose frame ``j`` is the reduction of a causal window
        ending at an *anchor* frame: the anchor plus the ``size - 1`` preceding
        frames spaced ``stride`` apart, ordered oldest -> newest. Membership is
        index arithmetic computed at construction; the window's samples are read
        lazily and handed to ``reduce`` at access time.

        This is the random-access counterpart to the stateful
        ``AccumulateFrames`` transform: windows are addressed by index, so the
        result stays correct under ``.split()``, shuffling and multi-worker
        ``DataLoader``. It works on any ordered dataset -- a natively synchronous
        one, or a synchronous view from :meth:`synchronize`::

            ds = (TartanKittiDataset(seq, keys=["lidar", "pose"])
                    .synchronize(reference="lidar", method={"pose": Se3Interp()})
                    .window(size=5, stride=1, reduce=StackByPose()))

        Windows never cross a sequence boundary (``frame_sequence_ids``); when the
        parent has none, the whole dataset is treated as one sequence.

        Args:
            size: Frames per window, including the anchor (``>= 1``).
            stride: Gap, in frames, between two window members.
            reduce: Callable ``list[Sample] -> Sample``. **Required** -- a
                windowed frame holds several samples and is not a valid sample
                until reduced (see ``StackByPose`` in ``apairo_transform``).
            boundary: ``"clip"`` -- shorter windows near a sequence start, one
                output per frame; ``"drop"`` -- keep only full windows.

        Returns:
            :class:`~apairo.core.window_view.WindowView`
        """
        from apairo.core.window_view import WindowView

        return WindowView(self, size, stride, reduce, boundary)

    @records("synchronize")
    def synchronize(
        self,
        reference: "str | np.ndarray | None" = None,
        method: "ChannelStrategy | dict[str, ChannelStrategy]" = "previous",
        tolerance: "Tolerance" = None,
    ) -> "AbstractDataset":
        """Resample this asynchronous dataset onto a single reference clock.

        Returns a synchronous view where index ``i`` is the *i*-th tick of the
        reference clock, with every channel matched by timestamp.  The result
        behaves like any synchronous dataset: complete samples, random access,
        and the full chaining API (``filter``, ``select``, ``cache``,
        ``join``, PyTorch ``DataLoader`` with shuffling)::

            ds = TartanKittiDataset(seq, keys=["velodyne_0", "image_left"])
            ds_sync = ds.synchronize(reference="velodyne_0", tolerance=0.05)
            ds_sync[0].data   # {"velodyne_0": ..., "image_left": ...}

        The clock can also be external -- fixed-rate or distance-based::

            # one frame every 100 ms
            ds_10hz = ds.synchronize(reference=np.arange(t0, t1, 0.1))

            # one frame every 0.5 m travelled (from odometry)
            from apairo.utils import clock_from_distance
            clock = clock_from_distance(odom_ts, odom_xy, step=0.5)
            ds_spatial = ds.synchronize(reference=clock)

        Continuous signals (poses, IMU, commands) can be interpolated at the
        reference instant instead of matched, with per-channel strategies::

            from apairo_transform.interp import Se3Interp

            ds_sync = ds.synchronize(
                reference="velodyne_0",
                method={"gicp_poses": Se3Interp()},   # others -> "previous"
            )

        Args:
            reference: Channel name providing the clock; ``None`` for the
                lowest-frequency channel (so every frame sees fresh data); or
                an ascending array of timestamps to use as an external clock.
            method: Strategy for every channel, or a dict of per-channel
                strategies (unlisted channels default to ``"previous"``).
                ``"previous"`` -- last event with ``t <= t_ref`` (zero-order
                hold, online-style; ``"latest"`` is a deprecated alias);
                ``"next"`` -- first event with ``t >= t_ref``; ``"nearest"``
                -- event closest in time, either side (ties favour the
                earlier event); a callable ``(channel_ts, ref_ts) ->
                indices`` implementing a custom matching strategy (negative
                index = no match); or an
                :class:`~apairo.core.interpolator.Interpolator` synthesizing
                the value at ``t_ref`` from the two bracketing events.
            tolerance: Maximum ``|t - t_ref|`` in seconds, for every channel;
                or a dict of per-channel tolerances, like ``method`` (unlisted
                channels, and channels mapped to ``None``, are unconstrained).
                Reference frames where any channel has no match within its
                tolerance are dropped (for interpolated channels, both
                bracketing events count)::

                    ds.synchronize(
                        reference="camera",
                        method={"lidar": "nearest", "poses": Se3Interp()},
                        tolerance={"lidar": 0.05, "poses": 0.15},
                    )

                A gap equal to the tolerance is kept: the comparison allows a
                few ulp of the timestamps (about 1 us at epoch scale), so
                ``tolerance=0`` matches events that close, not only equal ones.

        Returns:
            :class:`~apairo.core.synchronized_view.SynchronizedView`
        """
        from apairo.core.synchronized_view import SynchronizedView

        return SynchronizedView(
            self, reference=reference, method=method, tolerance=tolerance
        )

    def load(self, key: str, idx: int):
        """The stored value of channel *key* at *idx*, read alone (no
        transform applied). Only a dataset that reads one channel without the
        others has it: an on-disk dataset, a synchronized view."""
        loaders = getattr(self, "loaders", None)
        if loaders is None:
            raise AttributeError(
                f"{type(self).__name__} cannot load one channel alone; read "
                f"the frame, ds[idx].data[{key!r}]."
            )
        return loaders[key][idx]

    def _reads_channel(self, key: str) -> bool:
        """Whether :meth:`load` reads *key* alone, cheaper than a frame."""
        loaders = getattr(self, "loaders", None)
        return loaders is not None and key in loaders

    @abstractmethod
    def _load(self, idx: int) -> "Sample": ...

    def __getitem__(self, idx: int) -> "Sample":
        # Integers only: profiled datasets also take a (sequence, index) tuple.
        if isinstance(idx, slice):
            raise TypeError(
                f"A dataset is indexed by one frame at a time, not by a slice. "
                f"For a range of frames use a view: "
                f"ds.filter(range({idx.start or 0}, {idx.stop if idx.stop is not None else 'len(ds)'}))."
            )
        if isinstance(idx, (int, np.integer)) and idx < 0:
            idx = from_end(idx, len(self))
        return self._apply_transforms(self._load(idx))

    def frame_info(self, idx: int) -> "FrameRef":
        """Provenance of global frame *idx* as ``FrameRef(sequence, channel, row)``.

        Lets layout-aware tooling (e.g. a visualizer) map a flat index back to the
        channel and frame-within-channel it came from, instead of reaching into
        private timeline state. Read-only.

        Default (synchronous datasets): a frame is *all* channels at row ``idx``
        of its sequence, so ``channel`` is ``None`` and ``row`` is ``idx``. The
        asynchronous family overrides this with the single channel + row each
        interleaved event came from."""
        try:
            sequence = self.frame_sequence_ids[idx]
        except (AttributeError, NotImplementedError, RuntimeError):
            sequence = None
        return FrameRef(sequence=sequence, channel=None, row=int(idx))

    # What a view knows of its frames beyond their public provenance goes
    # through one hook, _frame_source: a view that says which frames it shows
    # keeps the seams, the origins and the sequence names of the data behind it.

    def _frame_source(self) -> "tuple[AbstractDataset, np.ndarray | None] | None":
        """The dataset whose frames this view shows, and their indices in it
        (``None``: all, in order). ``None`` when the frames are its own."""
        return None

    @property
    def _frame_segment_ids(self) -> np.ndarray | None:
        """Which concatenated recording each frame comes from, so ``window()``
        stops at the seams; ``None`` when there is no concatenation."""
        return self._from_source("_frame_segment_ids")

    @property
    def _frame_origins(self) -> np.ndarray:
        """The folder of the sequence each frame comes from, as a string, or
        ``None`` where unknown (data in memory). Two views of one recording
        have one origin. Raises ``AttributeError`` like
        :attr:`frame_sequence_ids`, which it goes with."""
        if self._frame_source() is not None:
            return self._from_source("_frame_origins")
        ids = self.frame_sequence_ids
        root = getattr(self, "root_dir", None)
        if root is None:
            return np.full(len(ids), None, dtype=object)
        root = Path(root).resolve()
        folder = {name: str(root / str(name)) for name in set(ids.tolist())}
        return np.array([folder[name] for name in ids.tolist()], dtype=object)

    def _from_source(self, name: str) -> Any:
        """Per-frame array *name* of :meth:`_frame_source`, at this view's
        frames."""
        source = self._frame_source()
        if source is None:
            return None
        parent, indices = source
        value = getattr(parent, name)
        return value if value is None or indices is None else value[indices]

    def _sequence_names(self) -> set:
        """The sequences this dataset is made of, with or without a frame left
        in it."""
        source = self._frame_source()
        if source is not None:
            return source[0]._sequence_names()
        listed = getattr(self, "sequence_ids", None) or ()
        return set(self.frame_sequence_ids.tolist()) | set(listed)

    @property
    def frame_sequence_ids(self) -> np.ndarray:
        """Sequence id per global frame, shape ``(len(self),)``.

        Provided by datasets and views with a sequence structure. The base
        raises ``AttributeError`` so ``getattr(ds, "frame_sequence_ids", None)``
        keeps working as an availability probe."""
        raise AttributeError(f"{type(self).__name__} exposes no frame_sequence_ids")

    @property
    def frame_stems(self) -> np.ndarray:
        """Filename stem backing each global frame, shape ``(len(self),)``.

        Provided by on-disk datasets and index views; raises ``AttributeError``
        when unavailable, like :attr:`frame_sequence_ids`."""
        raise AttributeError(f"{type(self).__name__} exposes no frame_stems")

    @property
    def frame_channel_ids(self) -> np.ndarray:
        """Channel that produced each global frame, shape ``(len(self),)``.

        Provided by asynchronous datasets and views over them, where a frame
        is one channel's event. Raises ``AttributeError`` on synchronous data
        (a frame there is *all* channels) and on composite frames (e.g. a
        synchronized view, which has no single origin channel), like
        :attr:`frame_sequence_ids`."""
        raise AttributeError(f"{type(self).__name__} exposes no frame_channel_ids")

    @abstractmethod
    def __len__(self) -> int: ...
