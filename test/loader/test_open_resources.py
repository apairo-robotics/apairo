"""What the loaders keep open or in memory is bounded for the whole process,
and video random access returns the frame asked for or none."""

import multiprocessing
import os
import threading
import tracemalloc
from fractions import Fraction

import numpy as np
import pytest

from apairo.loader.hdf5_loader import Hdf5ArrayLoader
from apairo.loader.video_loader import VideoReader
from apairo.loader.zarr_loader import ZarrLoader

FDS = "/proc/self/fd"
needs_proc = pytest.mark.skipif(not os.path.isdir(FDS), reason="needs /proc")


def _fds() -> int:
    return len(os.listdir(FDS))


def _hdf5(directory, rows=3):
    h5py = pytest.importorskip("h5py")
    directory.mkdir(parents=True, exist_ok=True)
    with h5py.File(directory / "a.h5", "w") as f:
        f["x"] = np.arange(rows * 2.0).reshape(rows, 2)
    return directory


def _encode(path, frames, codec="libx264", options=None):
    """Write ``frames`` (RGB arrays of one size), one tick apart."""
    av = pytest.importorskip("av")
    height, width = frames[0].shape[:2]
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=25, options=options or {})
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuvj420p" if codec == "mjpeg" else "yuv420p"
        for i, image in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 25)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def _flat(n=6):
    return [np.full((48, 64, 3), 10 + 20 * i, np.uint8) for i in range(n)]


def _panning(n=64, size=64):
    base = np.random.default_rng(20).integers(0, 255, (size, size * 4, 3), np.uint8)
    return [np.ascontiguousarray(np.roll(base, -3 * i, 1)[:, :size]) for i in range(n)]


def _sequential(path):
    av = pytest.importorskip("av")
    with av.open(str(path)) as container:
        return [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]


# ------------------------------------------------------------- descriptors


@needs_proc
def test_reading_many_hdf5_recordings_keeps_few_files_open(tmp_path):
    loaders = [
        Hdf5ArrayLoader(str(_hdf5(tmp_path / f"d{k:02d}")), array="/x")
        for k in range(48)
    ]
    before = _fds()
    for loader in loaders:
        loader[0]
    assert _fds() - before <= 40
    for loader in loaders:  # a file closed to make room is reopened
        np.testing.assert_array_equal(loader[2], [4.0, 5.0])


@needs_proc
def test_videos_hold_no_descriptor_until_read_and_few_after(tmp_path):
    path = _encode(tmp_path / "v.mp4", _flat())
    truth = _sequential(path)
    before = _fds()
    readers = [VideoReader(path) for _ in range(48)]
    assert _fds() - before == 0
    for reader in readers:
        reader[0]
    assert _fds() - before <= 40
    for reader in readers:  # a closed one seeks again to where it was
        np.testing.assert_array_equal(reader[1], truth[1])


# ------------------------------------------------------------- zarr windows


def _zarr(path, shape, chunk_rows):
    zarr = pytest.importorskip("zarr")
    array = zarr.create_array(
        store=str(path), shape=shape, chunks=(chunk_rows, *shape[1:]), dtype="u1"
    )
    for start in range(0, shape[0], chunk_rows):
        stop = min(start + chunk_rows, shape[0])
        array[start:stop] = np.arange(start, stop, dtype="u1")[:, None]
    return path


def test_zarr_windows_are_bounded_over_all_loaders(tmp_path):
    _zarr(tmp_path / "z", (8, 1 << 20), 8)
    loaders = [ZarrLoader(tmp_path / "z") for _ in range(48)]
    tracemalloc.start()
    try:
        for loader in loaders:
            assert loader[3][0] == 3
        held = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert held < 300 << 20
    assert loaders[0][5][0] == 5  # a dropped window is read again


@pytest.mark.parametrize(
    "shape, chunk_rows",
    [((30, 480 * 640 * 3), 10), ((80, 1 << 20), 40)],
    ids=["chunk-of-10-images", "chunk-larger-than-a-window"],
)
def test_zarr_windows_stay_inside_a_chunk(tmp_path, monkeypatch, shape, chunk_rows):
    _zarr(tmp_path / "z", shape, chunk_rows)
    loader = ZarrLoader(tmp_path / "z")
    reads = []
    original = type(loader._array).__getitem__
    monkeypatch.setattr(
        type(loader._array),
        "__getitem__",
        lambda self, k: (reads.append(k), original(self, k))[1],
    )
    for i in range(shape[0]):
        assert loader[i][0] == i
    for read in reads:
        assert read.start // chunk_rows == (read.stop - 1) // chunk_rows, reads
    if shape[1] < 1 << 20:
        assert len(reads) == shape[0] // chunk_rows


# ------------------------------------------------------------- video access


@pytest.mark.parametrize("name", ["v.mkv", "v.mp4", "v.ts"])
def test_intra_refresh_video_returns_the_frame_asked_for(tmp_path, name):
    path = _encode(
        tmp_path / name,
        _panning(),
        options={"x264-params": "intra-refresh=1:keyint=20"},
    )
    truth = _sequential(path)
    wrong = [
        i
        for i in range(len(truth))
        if not np.array_equal(VideoReader(path)[i], truth[i])
    ]
    assert wrong == []


def test_open_gop_keyframes_stay_seek_points(tmp_path):
    """Only recovery points that need earlier frames are refused: without the
    others, every read of such a video would decode from its start."""
    options = {"x264-params": "open-gop=1:keyint=15:bframes=3"}
    path = _encode(tmp_path / "v.mkv", _panning(), options=options)
    truth = _sequential(path)
    reader = VideoReader(path)
    assert len(reader._keyframes) >= 4
    for i in np.random.default_rng(0).permutation(len(truth)):
        np.testing.assert_array_equal(reader[int(i)], truth[i])


@pytest.mark.parametrize("codec", ["mjpeg", "mpeg4"])
def test_frames_sharing_a_timestamp_are_told_apart(tmp_path, codec):
    av = pytest.importorskip("av")
    path = tmp_path / "v.mkv"
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=25)
        stream.width, stream.height = 64, 48
        stream.pix_fmt = "yuvj420p" if codec == "mjpeg" else "yuv420p"
        packets = []
        for i, image in enumerate(_flat(8)):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 25)
            packets += stream.encode(frame)
        packets += stream.encode()
        for i, packet in enumerate(packets):
            packet.pts = packet.dts = (i - (i >= 3) - (i >= 6)) * 2
            packet.time_base = Fraction(1, 50)
            out.mux(packet)
    reader = VideoReader(path)
    assert len(np.unique(reader.pts)) == 6  # 2 and 3, 5 and 6 share theirs
    truth = _sequential(path)
    assert len(truth) == 8
    for i in range(8):
        np.testing.assert_array_equal(VideoReader(path)[i], truth[i], err_msg=str(i))
    for i in (3, 6, 2, 5, 4, 3):
        np.testing.assert_array_equal(reader[i], truth[i], err_msg=str(i))


# ------------------------------------------------------- processes, threads


def _in_forked_child(read) -> int:
    """Exit status of a child running ``read``; a child stuck on a lock is killed."""
    pid = os.fork()
    if pid == 0:
        import signal

        signal.alarm(10)
        try:
            read()
        except BaseException:
            os._exit(1)
        os._exit(0)
    status = os.waitpid(pid, 0)[1]
    return os.waitstatus_to_exitcode(status)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_fork_while_another_thread_reads_a_video(tmp_path):
    path = _encode(tmp_path / "v.mp4", _flat())
    reader = VideoReader(path)
    truth = [reader[i] for i in range(6)]
    held, done = threading.Event(), threading.Event()

    def mid_read():
        with reader._lock:
            held.set()
            done.wait(30)

    thread = threading.Thread(target=mid_read)
    thread.start()
    held.wait()
    try:
        status = _in_forked_child(
            lambda: np.testing.assert_array_equal(reader[2], truth[2])
        )
    finally:
        done.set()
        thread.join()
    assert status == 0


def _read(loader):
    return np.asarray(loader[1])


def test_loaders_that_have_read_go_into_spawned_workers(tmp_path):
    path = _encode(tmp_path / "v.mp4", _flat())
    loaders = [
        Hdf5ArrayLoader(str(_hdf5(tmp_path / "h")), array="/x"),
        ZarrLoader(_zarr(tmp_path / "z", (8, 16), 4)),
        VideoReader(path),
    ]
    expected = [_read(loader) for loader in loaders]
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        for got, want in zip(pool.map(_read, loaders), expected, strict=True):
            np.testing.assert_array_equal(got, want)


def test_threads_reading_more_files_than_stay_open(tmp_path):
    path = _encode(tmp_path / "v.mp4", _flat())
    truth = _sequential(path)
    videos = [VideoReader(path) for _ in range(24)]
    arrays = [
        Hdf5ArrayLoader(str(_hdf5(tmp_path / f"d{k:02d}")), array="/x")
        for k in range(24)
    ]
    errors = []

    def work(seed):
        rng = np.random.default_rng(seed)
        try:
            for _ in range(150):
                k, i = rng.integers(24), rng.integers(3)
                np.testing.assert_array_equal(videos[k][i], truth[i])
                np.testing.assert_array_equal(arrays[k][i], [2 * i, 2 * i + 1])
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(s,)) for s in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not errors and not any(t.is_alive() for t in threads)
