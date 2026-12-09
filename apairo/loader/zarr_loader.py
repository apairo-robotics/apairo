from __future__ import annotations

from pathlib import Path

import numpy as np

from apairo.core.abstract_loader import AbstractLoader

_WINDOW_BYTES = 8 << 20  # a chunk bigger than this is read in several windows


class ZarrLoader(AbstractLoader):
    """Loader for a Zarr array directory.

    Opens the array at construction time (memory-mapped) and returns
    ``arr[idx]`` as a numpy array on each access.

    Args:
        zarr_path: Path to the Zarr array directory (e.g. ``trajectory.zarr/positions.zarr``).
    """

    def __init__(self, zarr_path: str | Path) -> None:
        try:
            import zarr
        except ImportError as exc:
            raise ImportError(
                "zarr is required for ZarrLoader. Install with: pip install 'apairo[zarr]'"
            ) from exc
        self._path = Path(zarr_path)
        self._array = zarr.open_array(str(self._path), mode="r")
        # Reading one row decodes its whole chunk: keep the rows of the chunk of
        # the last one read, so a sequential pass decodes each chunk once and a
        # random one never decodes more than the chunk asked for.
        row_bytes = max(1, int(np.prod(self._array.shape[1:], dtype=np.int64))) * (
            self._array.dtype.itemsize
        )
        chunk_rows = int(self._array.chunks[0]) if self._array.ndim else 1
        self._window_rows = max(1, min(chunk_rows, _WINDOW_BYTES // row_bytes))
        self._window: tuple[int, np.ndarray] | None = None

    def __getstate__(self):  # the window is rebuilt in each process
        return {**self.__dict__, "_window": None}

    def __len__(self) -> int:
        return int(self._array.shape[0])

    def __getitem__(self, idx: int) -> np.ndarray:
        n = len(self)
        i = int(idx)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"frame {idx} out of range for {n} frames")
        window = self._window
        if window is None or not window[0] <= i < window[0] + len(window[1]):
            start = i - i % self._window_rows
            window = self._window = (
                start,
                np.asarray(self._array[start : start + self._window_rows]),
            )
        return np.array(window[1][i - window[0]])

    @property
    def shape(self) -> tuple[int, ...]:
        if self._array.ndim <= 1:
            return (1,)
        return tuple(self._array.shape[1:])

    @property
    def array(self):
        """The underlying Zarr array (lazy, sliceable without a full load)."""
        return self._array
