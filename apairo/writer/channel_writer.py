"""ChannelWriter -- write a per-frame channel in the on-disk format apairo reads.

Frames are written through the format contract (:mod:`apairo.core.formats`):
any registered per-frame format that writes -- ``npys``, ``bin``, ``img``, or a
plugin's -- stores them, and refuses a frame it could not read back unchanged.

External producers (annotation tools, or preprocessors that already *hold* the
data rather than expose a deterministic ``process(sample)`` function) use this
instead of hand-writing the layout.  It owns the three things that make a channel
loadable, so they stay in apairo rather than drifting in every tool:

1. the **frame-naming policy** the loader reads back (no ``_`` in a stem),
2. a ``timestamps.txt`` kept in the frame order the loader sorts to,
3. **registration** in ``.apairo/channels.yaml`` on :meth:`close`.

Deterministic derived channels still belong in
:meth:`~apairo.core.configurable_dataset.ConfigurableDataset.run_preprocess`;
this is the path for data produced *outside* apairo (e.g. a labeling tool).

Usage::

    with apairo.ChannelWriter(seq_dir, "ground_truth", loader="npys",
                              timestamps_from="ouster_points",
                              sources=["ouster_points"]) as w:
        w.add(labels, stem="001813", timestamp=t)   # -> seq/ground_truth/001813.npy
    # channels.yaml now declares ground_truth (kind: preprocess)
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from apairo.core.channel_files import incomplete_message, is_incomplete
from apairo.core.config import register_channel
from apairo.core.formats import Format, formats, get_format
from apairo.core.naming import frame_order, frame_stem_is_valid, require_frame_stem


def _frame_format(loader: str) -> Format:
    """The registered format *loader*, if it writes one file per frame."""
    fmt = get_format(loader)
    if fmt.per_frame and fmt.writes:
        return fmt
    writable = sorted(f.name for f in formats() if f.per_frame and f.writes)
    why = (
        f"format '{loader}' is read-only"
        if fmt.per_frame
        else f"format '{loader}' stores a channel in one object, not one file per frame"
    )
    raise ValueError(
        f"ChannelWriter writes one file per frame: {why}. Formats it can write: "
        f"{', '.join(writable)}."
    )


class ChannelWriter:
    """Write per-frame frames into ``<seq_dir>/<channel>/`` and register them.

    Args:
        seq_dir: The sequence directory the channel lives in.
        channel: Channel name (its on-disk sub-directory and registry key).
        loader: The format to write, any registered per-frame format that
            writes: ``"npys"`` (``.npy``, any dtype), ``"bin"`` (``(N, 4)``
            ``float32``), ``"img"`` (PNG: ``uint8`` grey, RGB or RGBA, or a
            ``uint16`` depth map), or a plugin's.
        timestamps_from: Channel whose timestamps this one shares (provenance).
        sources: Channels this one is derived from (provenance).
        frame: Coordinate frame of the data (descriptive metadata).

    An existing channel is resumed: its frames stay, a rewritten one is
    replaced, and it keeps its ``alias``, ``latency`` and ``frame``.
    """

    def __init__(
        self,
        seq_dir,
        channel: str,
        *,
        loader: str = "npys",
        timestamps_from: str | None = None,
        sources: list[str] | None = None,
        frame: str | None = None,
    ) -> None:
        self._format = _frame_format(loader)
        self._ext = self._format.write_suffix
        self._seq_dir = Path(seq_dir)
        self._channel = channel
        self._loader = loader
        self._timestamps_from = timestamps_from
        self._sources = list(sources) if sources else None
        self._frame = frame
        self._cdir = self._seq_dir / channel
        self._closed = False
        if is_incomplete(self._cdir):
            raise ValueError(f"Channel '{channel}': {incomplete_message(self._cdir)}")
        # The file each frame is in: an ``img`` channel may hold .jpg frames.
        self._names: dict[str, str] = {}
        # Resume an existing channel so incremental annotation across runs stays
        # consistent: pick up the frames already on disk and their timestamps.
        self._ts: dict[str, float | None] = self._read_existing()

    def _read_existing(self) -> dict[str, float | None]:
        if not self._cdir.is_dir():
            return {}
        # The frames the format reads back, in the order it reads them, which
        # timestamps.txt must follow.
        frames = [
            p
            for p in self._format.data_files(self._cdir)
            if frame_stem_is_valid(p.stem)
        ]
        self._names = {p.stem: p.name for p in frames}
        stems = [p.stem for p in frames]
        if not stems:
            return {}
        ts_path = self._cdir / "timestamps.txt"
        if ts_path.exists():
            rows = np.atleast_1d(np.loadtxt(ts_path)).tolist()
            if len(rows) == len(stems):
                return dict(zip(stems, rows, strict=True))
        return {s: None for s in stems}

    def add(self, data, stem, timestamp: float | None = None) -> ChannelWriter:
        """Write one frame as ``<seq>/<channel>/<stem><ext>`` and record its
        timestamp.  *stem* is the frame id (no extension) and must not contain
        ``_``.  Returns ``self`` for chaining.

        Raises:
            ValueError: The format cannot hold *data* so that it reads back
                unchanged (a float image as ``img``); nothing is written.
        """
        if self._closed:
            raise RuntimeError("ChannelWriter is closed.")
        stem = require_frame_stem(str(stem))
        frame = np.asarray(data)
        if not self._format.can_write(frame):
            raise ValueError(
                f"Frame '{stem}' of '{self._channel}': format "
                f"'{self._format.name}' cannot hold a {frame.dtype} array of "
                f"shape {frame.shape} so that it reads back unchanged. Convert "
                f"it, or choose another loader (npys holds any dtype)."
            )
        self._cdir.mkdir(parents=True, exist_ok=True)
        path = self._cdir / f"{stem}{self._ext}"
        # A frame shared with another tree (``export(link=True)`` hardlinks) is
        # replaced, not rewritten in place: the other tree keeps its bytes.
        if path.is_file() and path.stat().st_nlink > 1:
            path.unlink()
        self._format.write_frame(path, frame)
        # Rewritten under another extension (.jpg, then .png): one frame, one file.
        old = self._cdir / self._names.get(stem, path.name)
        if old != path and old.exists() and not old.samefile(path):
            old.unlink()
        self._names[stem] = path.name
        self._ts[stem] = None if timestamp is None else float(timestamp)
        return self

    def close(self) -> None:
        """Commit: write ``timestamps.txt`` in the loader's frame order and
        register the channel in ``.apairo/channels.yaml``.  Idempotent."""
        if self._closed:
            return
        if not self._ts:
            raise RuntimeError("ChannelWriter.close() with no frames written.")
        # timestamps.txt must follow, row for row, the order the loader reads
        # the frames in: the same rule, not a second sort.
        names = frame_order(f"{s}{self._ext}" for s in self._ts)
        stems = [n[: len(n) - len(self._ext)] for n in names]
        have = [self._ts[s] is not None for s in stems]
        if any(have) and not all(have):
            missing = [s for s in stems if self._ts[s] is None]
            raise ValueError(
                "timestamps must be given for all frames or none; "
                f"missing for {missing}."
            )
        if all(have):
            # Written aside then swapped in, so a hardlinked timestamps.txt
            # (``export(link=True)``) is replaced, not rewritten in place.
            tmp = self._cdir / "timestamps.txt.tmp"
            np.savetxt(tmp, np.array([self._ts[s] for s in stems]))
            os.replace(tmp, self._cdir / "timestamps.txt")
        # Here, not at module level: the datasets import the writers.
        from apairo.dataset.raw import RawDataset

        RawDataset._seed_registry(self._seq_dir)
        register_channel(
            self._seq_dir,
            self._channel,
            self._loader,
            timestamps_from=self._timestamps_from,
            sources=self._sources,
            frame=self._frame,
        )
        self._closed = True

    def __enter__(self) -> ChannelWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Commit only on a clean exit; a failed run leaves the written frames on
        # disk but unregistered (a later run resumes them, or `apairo init` finds
        # them), rather than registering a half-written channel.
        if exc_type is None:
            self.close()
