"""Loader for one array of an HDF5 container file: frame ``i`` is row ``i``.

``h5py`` is imported when a channel is first read (``pip install apairo[hdf5]``),
and a file handle is opened lazily, once per process: an ``h5py`` handle does
not survive a ``fork``, so each ``DataLoader`` worker opens its own. Only the
most recently read files stay open (:mod:`apairo.loader._bounded`).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

from apairo.core.abstract_loader import AbstractLoader
from apairo.loader import _bounded

# Files a forked child inherited: kept referenced, so that it never closes them.
_INHERITED: list = []

EXTENSIONS = frozenset({".h5", ".hdf5", ".he5", ".hdf"})


def locate(directory: Path, array_file: str | None) -> Path:
    """The container file of a channel: ``array_file`` (a name or a glob that
    matches one file), else the only HDF5 file in ``directory``."""
    directory = Path(directory)
    if array_file:
        matches = sorted(directory.glob(array_file))
        if len(matches) != 1:
            found = ", ".join(p.name for p in matches) or "none"
            raise FileNotFoundError(
                f"array_file '{array_file}' must match one file in {directory}, found: {found}"
            )
        return matches[0]
    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in EXTENSIONS)
    if len(files) != 1:
        found = ", ".join(p.name for p in files) or "none"
        raise FileNotFoundError(
            f"{directory} must hold one HDF5 file, or the channel must name it with "
            f"'array_file'; found: {found}"
        )
    return files[0]


class _Handle:
    """An ``h5py.File`` opened on first use, again after a fork or after it was
    closed to make room. ``lock`` is held while the file is read, so that
    another thread does not close it meanwhile."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.__setstate__({"_file": None, "_pid": None, "_datasets": {}})

    def __call__(self):
        if self._file is None or self._pid != os.getpid():
            try:
                import h5py  # heavy: imported when a channel is read, not at lookup
            except ImportError as exc:
                raise ImportError(
                    "an hdf5 channel needs h5py: pip install 'apairo[hdf5]'"
                ) from exc

            self._file = h5py.File(self.path, "r")
            self._pid = os.getpid()
            self._datasets = {}
        _bounded.OPEN.use(self)
        return self._file

    def dataset(self, name: str):
        """The array ``name``, looked up once per open handle."""
        f = self()  # first: after a fork it reopens the file and drops the cache
        found = self._datasets.get(name)
        if found is None:
            if name not in f:
                raise KeyError(f"{self.path.name} has no array '{name}'")
            found = self._datasets[name] = f[name]
        return found

    def close(self) -> None:
        if self._file is not None and self._pid == os.getpid():
            self._file.close()
        self._file = None
        self._datasets = {}

    def _release(self) -> bool:
        if not self.lock.acquire(blocking=False):
            return False
        try:
            self.close()
        finally:
            self.lock.release()
        return True

    def _forked(self) -> None:
        self.lock = threading.Lock()
        if self._file is not None:
            _INHERITED.append((self._file, self._datasets))
        self._file = None
        self._datasets = {}

    def __getstate__(self):  # pickled into DataLoader workers without the handle
        return {"path": self.path, "_file": None, "_pid": None, "_datasets": {}}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.lock = threading.Lock()
        _bounded.register(self)


class Hdf5ArrayLoader(AbstractLoader):
    """Frame ``i`` is row ``i`` of the array ``array`` of an HDF5 file."""

    def __init__(
        self,
        directory: str,
        array: str,
        array_file: str | None = None,
        decode: str | None = None,
    ) -> None:
        self.directory = Path(directory)
        self.path = locate(self.directory, array_file)
        self.array = array
        self._handle = _Handle(self.path)
        self._video = None
        self._shape: tuple[int, ...]
        # Read the metadata and let go of the file: a root of thousands of
        # recordings must not hold one descriptor each from construction.
        with self._open_file() as f:
            if self.array not in f:
                raise KeyError(f"{self.path.name} has no array '{self.array}'")
            dataset = f[self.array]
            ndim, dshape = dataset.ndim, tuple(dataset.shape)
        if decode is not None:
            if decode != "video":
                raise ValueError(f"decode: only 'video' is known, got {decode!r}")
            if ndim != 0:
                raise ValueError(
                    f"{self.path.name}:{array} is an array of shape {dshape}; "
                    f"decode: video reads one value holding an encoded video."
                )
            self._video = self._make_video()
            self._len = len(self._video)
            self._shape = (self._video.height, self._video.width, 3)
            return
        if ndim == 0:
            raise ValueError(
                f"{self.path.name}:{array} is a scalar, not an array of frames; "
                f"a per-recording value is metadata, not a channel."
            )
        self._len = int(dshape[0])
        self._shape = tuple(int(s) for s in dshape[1:])

    def _open_file(self):
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "an hdf5 channel needs h5py: pip install 'apairo[hdf5]'"
            ) from exc
        return h5py.File(self.path, "r")

    def _make_video(self):
        from apairo.loader.video_loader import VideoReader

        # A bound method, not a lambda: the loader pickles into workers.
        video = VideoReader(self._encoded)
        self._handle.close()  # the encoded bytes were read through it
        return video

    def _dataset(self, path: str | None = None):
        return self._handle.dataset(path or self.array)

    def _encoded(self) -> bytes:
        with self._handle.lock:
            value = self._dataset()[()]
        return value.tobytes() if hasattr(value, "tobytes") else bytes(value)

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> np.ndarray:
        if self._video is not None:
            return self._video[idx]
        if idx < 0:
            idx += self._len
        if not 0 <= idx < self._len:
            raise IndexError(f"frame {idx} out of range for {self._len} frames")
        with self._handle.lock:
            return np.asarray(self._dataset()[idx])

    def read(self, path: str) -> np.ndarray:
        """A whole array of the same file (a clock, an index)."""
        with self._handle.lock:
            if self._handle._file is not None and self._handle._pid == os.getpid():
                return np.asarray(self._dataset(path)[()])
        # Not in use for frames yet: read through a short-lived handle.
        with self._open_file() as f:
            if path not in f:
                raise KeyError(f"{self.path.name} has no array '{path}'")
            return np.asarray(f[path][()])

    @property
    def dtype(self) -> np.dtype:
        with self._handle.lock:
            return self._dataset().dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape
