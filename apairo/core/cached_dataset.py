from __future__ import annotations

import copy
import logging
from pathlib import Path

from apairo.core._ops import records
from apairo.core.abstract_dataset import AbstractDataset
from apairo.core.sample import Sample

logger = logging.getLogger(__name__)


class CachedDataset(AbstractDataset):
    """An in-memory cache of a dataset.

    Materialises every sample at construction time by iterating the parent
    once.  Subsequent accesses are served from RAM with no I/O.

    Created by :meth:`~apairo.core.abstract_dataset.AbstractDataset.cache`.
    Supports full chaining: ``.transform()``, ``.filter()``, ``.join()``.

    .. warning::
        All samples are loaded into RAM.  Only use on datasets that fit in
        memory — typically after a ``.filter()`` or ``.select()`` that has
        already reduced the volume.

    Args:
        parent: Dataset to materialise.

    Example::

        # Cache only the expensive channel — transforms applied before storing
        ds = ds.transform("lidar", expensive_ground_prior, output="ground_prior")
        ds_prior = ds.select(["ground_prior"]).cache()

        # Reuse across different training runs — no re-read, no re-compute
        ds_v1 = base.join(ds_prior).transform(augment_v1)
        ds_v2 = base.join(ds_prior).transform(augment_v2)
    """

    def __init__(self, parent: AbstractDataset) -> None:
        n = len(parent)
        logger.info("Caching %d samples from %s...", n, parent.__class__.__name__)
        self._cache: list[Sample] = [parent[i] for i in range(n)]
        logger.info("Cache ready (%d samples).", n)

        # The steps of the datasets behind the cache, as they were stored:
        # inference() replays these, not what is registered on them later.
        from apairo.core.chain import _pipelines_behind

        self._upstream_pipelines = _pipelines_behind(parent)
        # the parent's channels: an asynchronous sample holds one channel, and a
        # concat projects on these keys. A synchronous sample also holds the
        # channels a step wrote (a model's "pred"), which the cache serves too.
        self._keys = list(parent.keys)
        self._synchronous = parent.is_synchronous
        if self._synchronous and self._cache:
            self._keys += [k for k in self._cache[0].data if k not in self._keys]
        # Snapshot the parent's provenance + clock (like is_synchronous). Without
        # this a cached dataset loses its sequence boundaries, so window(),
        # filter_sequences() and frame_info() silently treat the whole cache as a
        # single sequence -- building windows that reach across sequence seams.
        self._frame_sequence_ids = getattr(parent, "frame_sequence_ids", None)
        self._frame_stems = getattr(parent, "frame_stems", None)
        self._frame_channel_ids = getattr(parent, "frame_channel_ids", None)
        # the seams of a concatenation, so window() still stops at them; which
        # recordings the frames come from, and the names filter_sequences() takes
        self._segments = getattr(parent, "_frame_segment_ids", None)
        named = self._frame_sequence_ids is not None
        self._origins = parent._frame_origins if named else None
        self._names = parent._sequence_names() if named else set()
        self.timestamps = getattr(parent, "timestamps", None)
        # Also snapshotted, not delegated -- the parent isn't kept (that's the
        # whole point of caching), so root_dir must be captured here or
        # .calibration silently returns empty on every cached dataset.
        self._root_dir = getattr(parent, "root_dir", None)

    @property
    def is_synchronous(self) -> bool:
        return self._synchronous

    @property
    def root_dir(self) -> Path | None:
        return self._root_dir

    def _snapshot(self, name: str):
        """A provenance array snapshotted from the parent, or ``AttributeError``
        when the parent had none -- the base class's contract, so
        ``getattr(ds, name, None)`` stays an availability probe."""
        value = getattr(self, f"_{name}")
        if value is None:
            raise AttributeError(
                f"This cached dataset exposes no {name}: the dataset it was "
                f"cached from had none."
            )
        return value

    @property
    def frame_sequence_ids(self):
        return self._snapshot("frame_sequence_ids")

    @property
    def frame_stems(self):
        return self._snapshot("frame_stems")

    @property
    def frame_channel_ids(self):
        return self._snapshot("frame_channel_ids")

    @property
    def _frame_segment_ids(self):
        return self._segments

    @property
    def _frame_origins(self):
        if self._origins is None:
            raise AttributeError("This cached dataset exposes no sequence ids.")
        return self._origins

    def _sequence_names(self) -> set:
        return self._names

    def __getstate__(self) -> dict:
        # _op keeps the parent so inference() can read the recipe behind the
        # cache; a pickled copy (a DataLoader worker) serves from RAM only.
        state = self.__dict__.copy()
        state.pop("_op", None)
        state.pop("_upstream_pipelines", None)
        return state

    def _branch(self) -> AbstractDataset:
        # A copy goes through __getstate__, but this one stays in the process.
        clone = super()._branch()
        for name in ("_op", "_upstream_pipelines"):
            if name in self.__dict__:
                clone.__dict__[name] = self.__dict__[name]
        return clone

    def __len__(self) -> int:
        return len(self._cache)

    def _load(self, idx: int) -> Sample:
        if not 0 <= idx < len(self):
            raise IndexError(f"Index {idx} out of range [0, {len(self)})")
        s = self._cache[idx]
        return Sample(
            data={k: copy.copy(v) for k, v in s.data.items()}, timestamp=s.timestamp
        )

    @records("cache")
    def cache(self) -> AbstractDataset:
        logger.warning(
            "cache() called on an already-cached dataset — "
            "this duplicates the data in RAM. Cache before branching."
        )
        return CachedDataset(self)

    def __repr__(self) -> str:
        return f"CachedDataset(n={len(self)}, keys={self._keys})"
