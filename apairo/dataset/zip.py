from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from apairo.core import AbstractDataset
from apairo.core.sample import Sample

if TYPE_CHECKING:
    from apairo.core.abstract_dataset import FrameRef


class ZipDataset(AbstractDataset):
    """Merges channels from multiple datasets of the same length.

    The dual of :class:`~apairo.dataset.concat.ConcatDataset`: where
    ``ConcatDataset`` concatenates along the **frame** axis,
    ``ZipDataset`` merges along the **channel** axis.
    ``zip_ds[i].data`` is the union of ``ds[i].data`` for each parent.

    Transforms registered on each parent are applied before merging.

    The frame provenance (``frame_sequence_ids``, ``frame_stems``,
    ``frame_channel_ids``, ``frame_info``) and ``root_dir`` come from the first
    parent that exposes them, so ``window()`` still stops at sequence
    boundaries and ``filter_sequences()`` still works after a join.

    Args:
        datasets: Two or more datasets of identical length.
        on_collision: What to do when two parents declare the same key.
            ``"raise"`` (default) raises at construction time.
            ``"last"`` lets the last dataset win silently.

    Example::

        ds_base  = Rellis3DDataset(root, keys=["lidar", "trav_gt"])
        ds_prior = Rellis3DDataset(root, keys=["ground_height"])
        combined = ZipDataset(ds_base, ds_prior)
        combined[0].data  # {"lidar": ..., "trav_gt": ..., "ground_height": ...}

        # Or via the fluent API:
        combined = ds_base.join(ds_prior)

    Raises:
        ValueError: If fewer than two datasets are given, or lengths differ.
        KeyError: If ``on_collision="raise"`` and two datasets share a key.
    """

    def __init__(
        self,
        *datasets: AbstractDataset,
        on_collision: Literal["raise", "last"] = "raise",
    ) -> None:
        if len(datasets) < 2:
            raise ValueError("ZipDataset requires at least two datasets.")

        lengths = [len(ds) for ds in datasets]
        if len(set(lengths)) != 1:
            raise ValueError(f"All datasets must have the same length. Got: {lengths}")

        if on_collision not in ("raise", "last"):
            raise ValueError(
                f"on_collision must be 'raise' or 'last', got {on_collision!r}"
            )

        if on_collision == "raise":
            seen: dict[str, int] = {}
            for i, ds in enumerate(datasets):
                for key in ds.keys:
                    if key in seen:
                        raise KeyError(
                            f"Key {key!r} appears in dataset {seen[key]} and dataset {i}. "
                            f"Use on_collision='last' to allow overwriting."
                        )
                    seen[key] = i

        self._datasets = list(datasets)
        self._on_collision = on_collision
        self._keys = self._merged_keys()

    def _merged_keys(self) -> list[str]:
        seen: set[str] = set()
        keys: list[str] = []
        source = (
            reversed(self._datasets) if self._on_collision == "last" else self._datasets
        )
        for ds in source:
            for key in ds.keys:
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        return keys if self._on_collision != "last" else list(reversed(keys))

    def __len__(self) -> int:
        return len(self._datasets[0])

    @property
    def is_synchronous(self) -> bool:
        return all(ds.is_synchronous for ds in self._datasets)

    @property
    def timestamps(self) -> dict | np.ndarray | None:  # type: ignore[override]
        """The merged clock: the first parent that carries one, mirroring
        :meth:`_load` (which stamps a sample with the first non-``None`` parent
        timestamp).  ``None`` when no parent is clocked.  Read through
        ``getattr`` -- not every view wrapper defines a bare ``.timestamps``."""
        for ds in self._datasets:
            ts = getattr(ds, "timestamps", None)
            if ts is not None:
                return ts
        return None

    def _first_with(self, name: str):
        """The value of attribute *name* on the first parent that exposes it,
        or ``None`` -- an availability probe, as ``getattr(ds, name, None)``."""
        for ds in self._datasets:
            value = getattr(ds, name, None)
            if value is not None:
                return value
        return None

    @property
    def root_dir(self) -> Path | None:
        """The first parent's ``root_dir`` that has one, so ``.calibration``
        still resolves on a joined dataset."""
        return self._first_with("root_dir")

    def _provenance(self, name: str) -> np.ndarray:
        value = self._first_with(name)
        if value is None:
            raise AttributeError(
                f"{name} is unavailable: none of the joined datasets exposes it."
            )
        return value

    @property
    def frame_sequence_ids(self) -> np.ndarray:
        """Sequence id per frame, from the first parent that exposes them."""
        return self._provenance("frame_sequence_ids")

    @property
    def frame_stems(self) -> np.ndarray:
        """Filename stem per frame, from the first parent that exposes them."""
        return self._provenance("frame_stems")

    @property
    def frame_channel_ids(self) -> np.ndarray:
        """Channel id per frame, from the first parent that exposes them."""
        return self._provenance("frame_channel_ids")

    def _frame_source(self) -> tuple[AbstractDataset, None] | None:
        """The first parent that has sequence ids."""
        for ds in self._datasets:
            if getattr(ds, "frame_sequence_ids", None) is not None:
                return ds, None
        return None

    @property
    def _frame_segment_ids(self) -> np.ndarray | None:
        """The seams of the first parent that has some, with or without
        sequence ids."""
        return self._first_with("_frame_segment_ids")

    def frame_info(self, idx: int) -> FrameRef:
        """Provenance of frame *idx*, from the first parent that has sequence
        ids (the default otherwise)."""
        source = self._frame_source()
        return super().frame_info(idx) if source is None else source[0].frame_info(idx)

    def _stored_channel(self, key: str, idx: int):
        """The parent's that provides the channel, the last one if several do:
        joining does not change what a channel holds."""
        for ds in reversed(self._datasets):
            if key in ds.keys:
                return ds._stored_channel(key, idx)
        return super()._stored_channel(key, idx)

    def _load(self, idx: int) -> Sample:
        merged: dict = {}
        timestamp = None
        for ds in self._datasets:
            sample = ds[idx]
            merged.update(sample.data)
            if timestamp is None:
                timestamp = sample.timestamp
        return Sample(data=merged, timestamp=timestamp)

    def __repr__(self) -> str:
        names = ", ".join(ds.__class__.__name__ for ds in self._datasets)
        return f"ZipDataset(n={len(self)}, datasets=[{names}])"
