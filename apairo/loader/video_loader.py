"""Frames of an encoded video, with random access: frame ``i`` is the ``i``-th
frame in presentation order, an ``(H, W, 3)`` uint8 RGB array.

A video is decoded with PyAV (``pip install apairo[video]``), imported when a
frame is first read. Its packets are indexed once, without decoding: their
presentation timestamps give the frame order and the clock, and the keyframes
are where a seek can land. Reading frame ``i`` then seeks to the last keyframe
at or before it and decodes forward; reading frame ``i + 1`` next continues the
same decoder, so a sequential pass decodes each frame once.

The source is a file or the encoded bytes themselves (a video stored inside a
container, as REASSEMBLE's cameras are in its HDF5 files). A decoder is opened
lazily, once per process: it does not survive a ``fork``. Reads are serialized
by a lock, so a reader can be shared by several threads.
"""

from __future__ import annotations

import gc
import io
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from apairo.core.abstract_loader import AbstractLoader

EXTENSIONS = frozenset({".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"})


# Containers inherited through a ``fork``, kept alive on purpose: freeing one in
# the child makes FFmpeg join frame threads that exist only in the parent, and
# the child blocks forever. The cyclic collector is frozen there for the same
# reason: it would free what the parent left as garbage. The hook is registered
# at the first real open, so a program that never reads a video forks untouched.
_INHERITED: list[Any] = []
_FORK_HOOK = False

# PyAV releases before 16 (at least) do not know ``threads`` in ``reformat``;
# cleared by the first call that finds it out.
_REFORMAT_THREADS = True


def _av():
    try:
        import av
    except ImportError as exc:
        raise ImportError(
            "a video channel needs PyAV: pip install 'apairo[video]'"
        ) from exc
    return av


class VideoReader:
    """Random access to the frames of one video stream.

    Args:
        source: A path, or a callable returning the encoded bytes (called once
            per process, so bytes inside a container are read lazily).
        stream: Index of the video stream in the file.
    """

    def __init__(
        self, source: str | Path | Callable[[], bytes], stream: int = 0
    ) -> None:
        self._source = source
        self._stream_index = stream
        self._pid: int | None = None
        self._container: Any = None
        self._stream: Any = None
        self._decoder: Any = None
        self._next = -1  # index of the frame the open decoder yields next
        self._checked = False  # pts matched against the decoded frames, at first read
        self._lock = threading.RLock()
        self._index()

    # -------------------------------------------------------------- opening

    def _open(self):
        if self._container is None or self._pid != os.getpid():
            global _FORK_HOOK
            av = _av()
            if not _FORK_HOOK and hasattr(os, "register_at_fork"):
                os.register_at_fork(after_in_child=gc.freeze)
                _FORK_HOOK = True
            if self._container is not None:  # inherited through a fork
                _INHERITED.append((self._container, self._stream, self._decoder))
            src = self._source
            target = io.BytesIO(src()) if callable(src) else str(src)
            self._container = av.open(target)
            self._stream = self._container.streams.video[self._stream_index]
            self._stream.thread_type = "AUTO"
            self._decoder = None
            self._next = -1
            self._pid = os.getpid()
        return self._container, self._stream

    def _index(self) -> None:
        container, stream = self._open()
        pts, keys = [], []
        for packet in container.demux(stream):
            if packet.pts is None:  # the flush packet
                continue
            if packet.is_keyframe:  # a seek lands there, shown or not
                keys.append(packet.pts)
            if not packet.is_discard:  # pre-roll an edit list hides is no frame
                pts.append(packet.pts)
        if not pts:
            raise ValueError("the video holds no frame")
        self.pts = np.sort(np.asarray(pts, dtype=np.int64))
        self._keyframes = np.sort(np.asarray(keys or [self.pts[0]], dtype=np.int64))
        self.time_base = float(stream.time_base) if stream.time_base else 1.0
        self.width, self.height = (
            stream.codec_context.width,
            stream.codec_context.height,
        )
        self._container.seek(0, stream=stream)  # demuxing consumed the file
        self._decoder = None
        self._next = -1

    def _check_pts(self, probe: int = 32) -> None:
        """Refuse a file whose packet timestamps differ from its decoded frames'
        (H.264 with B-frames in an AVI): frames could not be matched by pts."""
        container, stream = self._open()
        container.seek(0, stream=stream)
        for k, frame in zip(range(probe), container.decode(stream), strict=False):
            if frame.pts != self.pts[k]:
                raise ValueError(
                    f"{self._source if isinstance(self._source, (str, Path)) else 'the video'}: "
                    "packet timestamps do not match the decoded frames (typical of "
                    "H.264 with B-frames in an AVI), so frames cannot be indexed "
                    "reliably; re-encode it, e.g. to .mp4 or .mkv"
                )
        container.seek(0, stream=stream)
        self._decoder = None
        self._next = -1

    # -------------------------------------------------------------- reading

    def __len__(self) -> int:
        return len(self.pts)

    def seconds(self) -> np.ndarray:
        """Presentation time of every frame, in seconds from the stream's origin."""
        return self.pts.astype(np.float64) * self.time_base

    def __getitem__(self, idx: int) -> np.ndarray:
        n = len(self.pts)
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError(f"frame {idx} out of range for {n} frames")
        with self._lock:  # one decoder and one cursor: a single reader at a time
            container, stream = self._open()
            if not self._checked:  # on the first read, not on every open
                self._check_pts()
                self._checked = True
            target = int(self.pts[idx])
            if self._decoder is None or idx != self._next:
                key = int(
                    self._keyframes[
                        np.searchsorted(self._keyframes, target, side="right") - 1
                    ]
                )
                container.seek(key, stream=stream, backward=True, any_frame=False)
                self._decoder = container.decode(stream)
            for frame in self._decoder:
                if frame.pts is None or frame.pts < target:
                    continue
                if frame.pts > target:  # the requested frame was not decodable
                    break
                self._next = idx + 1
                return self._rgb(frame)
            self._decoder = None
            raise ValueError(f"frame {idx} (pts {target}) could not be decoded")

    @staticmethod
    def _rgb(frame) -> np.ndarray:
        global _REFORMAT_THREADS
        if _REFORMAT_THREADS:
            try:
                # one scaling thread: a pool inherited through a fork would hang
                return frame.reformat(format="rgb24", threads=1).to_ndarray()
            except TypeError:  # an older PyAV: no such argument
                _REFORMAT_THREADS = False
        return frame.reformat(format="rgb24").to_ndarray()

    def __getstate__(self):  # pickled into DataLoader workers without a decoder
        state = self.__dict__.copy()
        state.update(_container=None, _stream=None, _decoder=None, _pid=None, _next=-1)
        del state["_lock"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.RLock()


def locate_video(directory: Path, name: str | None) -> Path:
    """The video file of a channel: ``name`` (a name or a glob matching one
    file), else the only video file in ``directory``."""
    directory = Path(directory)
    if name:
        matches = sorted(directory.glob(name))
    else:
        matches = sorted(
            p for p in directory.iterdir() if p.suffix.lower() in EXTENSIONS
        )
    if len(matches) != 1:
        found = ", ".join(p.name for p in matches) or "none"
        what = f"'{name}' must match one file" if name else "must hold one video file"
        raise FileNotFoundError(f"{directory}: {what}; found: {found}")
    return matches[0]


class VideoLoader(AbstractLoader):
    """A channel stored as one video file: frame ``i`` is its ``i``-th frame."""

    def __init__(self, directory: str, array_file: str | None = None) -> None:
        self.directory = Path(directory)
        self.path = locate_video(self.directory, array_file)
        self.reader = VideoReader(self.path)

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, idx: int) -> np.ndarray:
        return self.reader[idx]

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.reader.height, self.reader.width, 3)
