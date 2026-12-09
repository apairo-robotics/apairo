from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np

from apairo.core import AbstractDataset
from apairo.core.sample import Sample
from apairo.core.utils.exceptions import KeysEmptyError
from apairo.core.utils.indexing import from_end

if TYPE_CHECKING:
    from apairo.core.abstract_dataset import FrameRef


class ConcatDataset(AbstractDataset):
    """Concatenates multiple dataset instances into one.

    Takes the intersection of keys across all datasets so every index returns
    the same set of modalities regardless of which underlying dataset is hit.
    Indexing is O(log n) via binary search over cumulative lengths.

    Args:
        datasets: Non-empty list of dataset instances to concatenate.

    Example::

        sequences = [
            SemanticKittiDataset(f"/data/kitti/seq_{i:02d}", keys=["lidar", "labels"])
            for i in range(11)
        ]
        combined = ConcatDataset(sequences)
        sample = combined[0]

    Raises:
        ValueError: If ``datasets`` is empty.
    """

    def __init__(self, datasets: list[AbstractDataset]) -> None:
        if not datasets:
            raise ValueError("datasets must be non-empty")
        self.datasets = datasets
        self._check_sequence_ids()
        self._resolve_keys()
        self._lengths = np.array([len(ds) for ds in self.datasets], dtype=np.intp)
        self._cumulative = np.cumsum(self._lengths)

    def _check_sequence_ids(self) -> None:
        # Two datasets of different roots with a sequence of the same name;
        # the same root twice is the same data, not an ambiguity.
        seen: dict[str, tuple[int, object]] = {}
        for i, ds in enumerate(self.datasets):
            try:
                names = set(ds.sequence_ids)  # type: ignore[attr-defined]
            except AttributeError:
                continue
            root = getattr(ds, "root_dir", None)
            for name in sorted(names & seen.keys()):
                if root is not None and seen[name][1] == root:
                    continue
                raise ValueError(
                    f"Datasets {seen[name][0]} and {i} both hold a sequence named "
                    f"{name!r}: after concat() frame_sequence_ids and "
                    f"filter_sequences() could not tell them apart. Rename the "
                    f"sequence directories of one of them."
                )
            seen.update(dict.fromkeys(names, (i, root)))

    def _resolve_keys(self) -> None:
        keys = set(self.datasets[0].keys)
        for ds in self.datasets[1:]:
            keys &= set(ds.keys)
        if not keys:
            raise KeysEmptyError(
                f"The datasets share no channel (they hold "
                f"{[sorted(ds.keys) for ds in self.datasets]}): nothing to "
                f"concatenate. Open them on a common set of keys."
            )
        if not all(ds.is_synchronous for ds in self.datasets) and any(
            set(ds.keys) != keys for ds in self.datasets
        ):
            raise ValueError(
                "Asynchronous datasets with different channels cannot be "
                "concatenated: the events of the channels not shared would be "
                "empty samples. Open every dataset on the same keys "
                f"(shared: {sorted(keys)}), or synchronize them first."
            )
        self._keys = sorted(keys)

    @property
    def keys(self) -> list[str]:
        return self._keys

    @keys.setter
    def keys(self, keys) -> None:
        self._set_keys(list(keys))
        self.__dict__.pop("timestamps", None)

    @functools.cached_property
    def timestamps(self) -> dict[str, np.ndarray] | np.ndarray | None:  # type: ignore[override]
        """The concatenated clock. Gated on the structural ``is_synchronous``
        protocol -- every view implements it, whereas the view wrappers do not
        all define a bare ``.timestamps`` attribute. A synchronous child exposes a
        shared per-frame ndarray clock (or ``None``); an asynchronous child a
        per-channel dict."""
        if self.is_synchronous:
            clocks = []
            for ds in self.datasets:
                ts = getattr(ds, "timestamps", None)
                if ts is None:  # a clockless synchronous child -> clockless concat
                    return None
                clocks.append(ts)
            return np.concatenate(clocks)
        result: dict[str, list[np.ndarray]] = {k: [] for k in self._keys}
        for ds in self.datasets:
            ts = getattr(ds, "timestamps", None)
            if ts is None:  # an async child without a clock -> clockless concat
                return None
            for k in self._keys:
                result[k].append(ts[k])
        return {k: np.concatenate(v) for k, v in result.items()}

    @property
    def is_synchronous(self) -> bool:
        # Structural, delegated to the children (mirrors ZipDataset) -- NOT
        # `timestamps is None`, which misreads a clocked synchronous dataset as
        # asynchronous now that synchronous datasets can carry a per-frame clock.
        return all(ds.is_synchronous for ds in self.datasets)

    def _dataset_idx_and_offset(self, idx: int) -> tuple[int, int]:
        if idx < 0 or idx >= self._cumulative[-1]:
            raise IndexError(f"Index {idx} out of range [0, {self._cumulative[-1]})")
        ds_idx = int(np.searchsorted(self._cumulative, idx, side="right"))
        offset = int(self._cumulative[ds_idx - 1]) if ds_idx > 0 else 0
        return ds_idx, offset

    def __len__(self) -> int:
        return int(self._cumulative[-1])

    def frame_info(self, idx: int) -> FrameRef:
        """Provenance of frame *idx*, delegated to the dataset that owns it."""
        ds_idx, offset = self._dataset_idx_and_offset(idx)
        return self.datasets[ds_idx].frame_info(idx - offset)

    @functools.cached_property
    def frame_sequence_ids(self) -> np.ndarray:
        """Sequence id per global frame, concatenated from the children.

        Ids are forwarded verbatim; roots with a common sequence name are
        refused at construction. Raises ``AttributeError`` when any child exposes
        none, so the availability probe keeps working."""
        return np.concatenate([ds.frame_sequence_ids for ds in self.datasets])

    @functools.cached_property
    def _frame_segment_ids(self) -> np.ndarray:
        """Which child -- recursively, which leaf recording -- each global
        frame comes from. Unlike :attr:`frame_sequence_ids` it tells apart two
        children that share an id (or have none), so ``window()`` never
        reaches across the seam between two concatenated recordings."""
        parts = []
        base = 0
        for ds in self.datasets:
            inner = getattr(ds, "_frame_segment_ids", None)
            if inner is None:
                inner = np.zeros(len(ds), dtype=np.intp)
            parts.append(inner + base)
            base += int(inner.max()) + 1 if len(inner) else 0
        return np.concatenate(parts)

    @functools.cached_property
    def frame_stems(self) -> np.ndarray:
        """Filename stem per global frame, concatenated from the children."""
        return np.concatenate([ds.frame_stems for ds in self.datasets])

    @functools.cached_property
    def frame_channel_ids(self) -> np.ndarray:
        """Channel that produced each global frame, concatenated from the
        children."""
        return np.concatenate([ds.frame_channel_ids for ds in self.datasets])

    def load(self, key: str, idx: int):
        """Channel *key* of frame *idx*, read alone by the dataset that owns
        the frame (see :meth:`AbstractDataset.load`)."""
        if key not in self._keys:
            raise KeyError(f"{key!r} is not a channel of this dataset: {self._keys}.")
        if not self.is_synchronous:
            # idx counts events of the timeline here, a child's load() counts
            # frames of one channel: the two index spaces cannot be mixed.
            raise AttributeError(
                f"{type(self).__name__} of asynchronous datasets cannot load one "
                f"channel alone; read the event, ds[idx].data[{key!r}], or "
                f"synchronize first."
            )
        if idx < 0:
            idx = from_end(idx, len(self))
        ds_idx, offset = self._dataset_idx_and_offset(idx)
        return self.datasets[ds_idx].load(key, idx - offset)

    def _reads_channel(self, key: str) -> bool:
        return (
            self.is_synchronous
            and key in self._keys
            and all(ds._reads_channel(key) for ds in self.datasets)
        )

    def _load(self, idx: int) -> Sample:
        ds_idx, offset = self._dataset_idx_and_offset(idx)
        sample = self.datasets[ds_idx][idx - offset]
        return Sample(
            data={k: sample.data[k] for k in self._keys if k in sample.data},
            timestamp=sample.timestamp,
        )


class SynchronizedSequences(ConcatDataset):
    """The synchronized views of a root's sequences, one after the other --
    what ``synchronize`` returns on a root. Each sequence keeps its own clock;
    :meth:`persist` freezes each view in its own sequence."""

    def persist(self, name: str, *, overwrite: bool = False) -> list:
        """Persist every sequence's view under *name*; the index files written."""
        from apairo.core.synchronized_view import SynchronizedView
        from apairo.core.views import read_views

        views = [view for view in self.datasets if isinstance(view, SynchronizedView)]
        if not overwrite:  # all or nothing: check every sequence before writing
            for view in views:
                seq_dir = view.root_dir
                if seq_dir is not None and name in read_views(seq_dir):
                    raise FileExistsError(
                        f"A view named '{name}' is already persisted in {seq_dir}: "
                        f"no sequence was written. Pass overwrite=True to replace "
                        f"it in every sequence."
                    )
        return [view.persist(name, overwrite=overwrite) for view in views]
