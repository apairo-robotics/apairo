from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from apairo.core.abstract_dataset import AbstractDataset

if TYPE_CHECKING:
    from apairo.core.sample import Sample


class ChannelView(AbstractDataset):
    """A view over a dataset restricted to a subset of channels.

    Created by :meth:`~apairo.core.abstract_dataset.AbstractDataset.select`.
    Calls ``parent[idx]`` (parent transforms applied) then projects to the
    requested keys.  Supports full chaining: ``.transform()``, ``.filter()``,
    ``.cache()``, ``.join()``.

    The primary use case is targeting what goes into a cache::

        ds = ds.transform("lidar", expensive_ground_prior, output="ground_prior")
        ds_prior = ds.select(["ground_prior"]).cache()

    Args:
        parent: The underlying dataset.
        keys: Channel names to keep.  A ``KeyError`` is raised at access time
            if a key is absent from the parent sample.
    """

    def __init__(self, parent: AbstractDataset, keys: list[str]) -> None:
        self._parent = parent
        self._keys = list(keys)

    def __len__(self) -> int:
        return len(self._parent)

    def _stored_channel(self, key: str, idx: int):
        """The parent's: selecting channels does not change what one holds."""
        if key not in self._keys:
            raise KeyError(
                f"filter(): channel {key!r} is not in this view (it keeps {self._keys})."
            )
        return self._parent._stored_channel(key, idx)

    @property
    def is_synchronous(self) -> bool:
        return self._parent.is_synchronous

    @property
    def root_dir(self) -> Path | None:
        """Delegates to the parent's ``root_dir`` (or ``None`` if it has
        none), so ``.calibration`` still resolves on a channel-selected view."""
        return getattr(self._parent, "root_dir", None)

    @property
    def frame_sequence_ids(self) -> np.ndarray:
        return self._parent.frame_sequence_ids

    @property
    def frame_stems(self) -> np.ndarray:
        return self._parent.frame_stems

    @property
    def frame_channel_ids(self) -> np.ndarray:
        return self._parent.frame_channel_ids

    @property
    def _frame_segment_ids(self) -> np.ndarray | None:
        """The concatenation seams of the parent, so ``window()`` still stops
        at them (``None`` when not a concat)."""
        return getattr(self._parent, "_frame_segment_ids", None)

    def frame_info(self, idx: int):
        """Provenance of frame *idx* -- unchanged from the parent (same frames)."""
        return self._parent.frame_info(idx)

    def _load(self, idx: int) -> Sample:
        from apairo.core.sample import Sample

        sample = self._parent[idx]
        return Sample(
            data={k: sample.data[k] for k in self._keys},
            timestamp=sample.timestamp,
        )

    def __repr__(self) -> str:
        return (
            f"ChannelView(keys={self._keys}, parent={self._parent.__class__.__name__})"
        )
