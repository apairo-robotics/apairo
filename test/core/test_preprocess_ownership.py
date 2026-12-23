"""What a preprocess run may delete, and when: every refusal comes before the
first deletion, and only the output's own files go. Review 2026-12-23."""

from __future__ import annotations

import multiprocessing
import os
import shutil
import signal

import numpy as np
import pytest

from apairo import ChannelWriter, RawDataset
from apairo.core.config import (
    read_config,
    register_raw_channel,
    remove_channel,
    set_alias,
    verify_config,
    write_config,
)
from apairo.core.preprocessor import FramePreprocessor, SequencePreprocessor
from apairo.preprocess import runner

N = 6
MARKER = ".apairo-incomplete"

posix = pytest.mark.skipif(os.name == "nt", reason="fork, kill and symlinks")


def _seq(path, n=N):
    d = path / "lidar"
    d.mkdir(parents=True)
    for i in range(n):
        np.save(d / f"{i:06d}.npy", np.full((3, 4), i, np.float32))
    np.savetxt(d / "timestamps.txt", np.arange(n) * 1.0)
    return path


class Feat(FramePreprocessor):
    output_key = "feat"
    input_keys = ["lidar"]
    timestamps_from = "lidar"
    output_loader = "npys"

    def __init__(self, value: float = 1.0, source: str = "lidar", die_at: int = -1):
        self.value = value
        self.input_keys = [source]
        self._source = source
        self._die_at, self._calls = die_at, 0

    def __call__(self, sample):
        self._calls += 1
        if self._calls == self._die_at:
            os.kill(os.getpid(), signal.SIGKILL)
        return np.full(3, self.value + sample.data[self._source].flat[0], np.float32)


def _files(root):
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and ".apairo" not in p.parts
    }


def _killed(fn):
    """Run *fn* in a child that dies by SIGKILL before the end."""
    p = multiprocessing.get_context("fork").Process(target=fn)
    p.start()
    p.join()
    assert p.exitcode == -signal.SIGKILL


# ------------------------------------------------------------ refused in time


def test_an_input_named_by_its_alias_is_still_the_output(tmp_path):
    seq = _seq(tmp_path / "seq")
    RawDataset.run_preprocess(Feat(), seq)
    set_alias(seq, "feat", "scan")
    before = _files(seq)
    with pytest.raises(ValueError, match="own input"):
        RawDataset.run_preprocess(Feat(source="scan"), seq, overwrite=True)
    assert _files(seq) == before


@pytest.mark.parametrize("flag", ["overwrite", "reuse"])
def test_a_sub_channel_stored_in_the_output_is_not_deleted(tmp_path, flag):
    seq = _seq(tmp_path / "seq")
    RawDataset.run_preprocess(Feat(), seq)
    for i in range(N):
        np.save(seq / "feat" / f"{i:06d}_hand.npy", np.full(2, i))
    register_raw_channel(seq, "feat_hand", "npys", directory="feat", suffix="hand")
    before = _files(seq)
    with pytest.raises(FileExistsError, match="feat_hand"):
        RawDataset.run_preprocess(Feat(2.0), seq, **{flag: True})
    assert _files(seq) == before


@pytest.mark.parametrize("name", ["notes.txt", "000001_hand.npy", "extra/a.npy"])
def test_a_file_of_the_user_in_the_output_is_not_deleted(tmp_path, name):
    seq = _seq(tmp_path / "seq")
    RawDataset.run_preprocess(Feat(), seq)
    mine = seq / "feat" / name
    mine.parent.mkdir(exist_ok=True)
    mine.write_bytes(b"by hand")
    before = _files(seq)
    with pytest.raises(FileExistsError, match=name.split("/")[0]):
        RawDataset.run_preprocess(Feat(2.0), seq, overwrite=True)
    assert _files(seq) == before


@pytest.mark.parametrize("fmt", ["npys", "npy", "csv", "zarr"])
def test_an_output_in_any_format_is_still_replaced(tmp_path, fmt):
    if fmt == "zarr":
        pytest.importorskip("zarr")

    class Row(Feat):
        def __call__(self, sample):
            return super().__call__(sample).astype(np.float64)

    seq = _seq(tmp_path / "seq")
    RawDataset.run_preprocess(Row(), seq, output_format=fmt)
    RawDataset.run_preprocess(Row(2.0), seq, output_format="npys", overwrite=True)
    assert len(list((seq / "feat").iterdir())) == N + 1
    assert RawDataset(seq, keys=["feat"])[1].data["feat"][0] == 3


def test_reuse_does_not_replace_what_the_runner_did_not_write(tmp_path):
    seq = _seq(tmp_path / "seq")
    RawDataset(seq)
    with ChannelWriter(seq, "feat", timestamps_from="lidar") as w:
        for i in range(N):
            w.add(np.full(3, 100 + i), f"{i:06d}")
    before = _files(seq)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        RawDataset.run_preprocess(Feat(), seq, reuse=True)
    assert _files(seq) == before
    RawDataset.run_preprocess(Feat(), seq, overwrite=True)  # asked for
    assert RawDataset(seq, keys=["feat"])[0].data["feat"][0] == 1


@posix
def test_a_symlinked_output_is_refused_before_anything_is_deleted(tmp_path):
    root, disk = tmp_path / "root", tmp_path / "disk"
    for s in ("s1", "s2"):
        _seq(root / s)
    RawDataset.run_preprocess(Feat(), root)
    disk.mkdir()
    shutil.move(root / "s2" / "feat", disk / "feat")
    (root / "s2" / "feat").symlink_to(disk / "feat")
    before = _files(tmp_path)
    with pytest.raises(FileExistsError, match="symbolic link"):
        RawDataset.run_preprocess(Feat(2.0), root, overwrite=True)
    assert _files(tmp_path) == before


@posix
def test_a_channel_linked_to_the_output_keeps_its_data(tmp_path):
    seq = _seq(tmp_path / "seq")
    RawDataset.run_preprocess(Feat(), seq)
    (seq / "shared").symlink_to(seq / "feat")
    register_raw_channel(seq, "shared", "npys")
    before = _files(seq)
    with pytest.raises(FileExistsError, match="shared"):
        RawDataset.run_preprocess(Feat(2.0), seq, overwrite=True)
    assert _files(seq) == before


# -------------------------------------------------------- remove_channel, same


def test_purging_a_container_channel_keeps_the_file_another_one_reads(tmp_path):
    seq = tmp_path / "seq"
    seq.mkdir()
    (seq / "a.h5").write_bytes(b"both")
    entry = {"loader": "hdf5", "directory": ".", "array_file": "a.h5"}
    write_config(
        seq,
        {
            "version": 1,
            "channels": {"x": {**entry, "array": "/x"}, "y": {**entry, "array": "/y"}},
        },
    )
    with pytest.raises(ValueError, match="storage of y"):
        remove_channel(seq, "x", data=True)
    assert (seq / "a.h5").exists() and "x" in read_config(seq)["channels"]


def test_purging_a_channel_keeps_one_nested_in_its_directory(tmp_path):
    seq = _seq(tmp_path / "seq")
    (seq / "lidar" / "poses").mkdir()
    np.save(seq / "lidar" / "poses" / "p.npy", np.zeros((N, 7)))
    register_raw_channel(seq, "lidar", "npys")
    register_raw_channel(seq, "poses", "npy", directory="lidar/poses")
    with pytest.raises(ValueError, match="storage of poses"):
        remove_channel(seq, "lidar", data=True)
    assert (seq / "lidar" / "poses" / "p.npy").exists()


@posix
def test_purging_a_symlinked_channel_keeps_the_data_it_points_to(tmp_path):
    seq = _seq(tmp_path / "seq")
    (seq / "copy").symlink_to(seq / "lidar")
    register_raw_channel(seq, "copy", "npys")
    with pytest.raises(ValueError, match="symbolic link"):
        remove_channel(seq, "copy", data=True)
    assert len(list((seq / "lidar").iterdir())) == N + 1


# --------------------------------------------------------- what the user set


def test_recomputing_keeps_the_alias_latency_and_frame(tmp_path):
    seq = _seq(tmp_path / "seq")
    RawDataset.run_preprocess(Feat(), seq)
    cfg = read_config(seq)
    cfg["channels"]["feat"] |= {"alias": "f", "latency": 0.5, "frame": "base"}
    write_config(seq, cfg)
    for kwargs in ({"overwrite": True}, {"reuse": True}):
        RawDataset.run_preprocess(Feat(2.0 + len(kwargs)), seq, **kwargs)
        entry = read_config(seq)["channels"]["feat"]
        assert (entry["alias"], entry["latency"], entry["frame"]) == ("f", 0.5, "base")


# ------------------------------------------------------------------ killed runs


@posix
def test_a_killed_run_is_not_registered_as_a_raw_channel(tmp_path):
    seq = _seq(tmp_path / "seq")
    RawDataset(seq)
    _killed(lambda: RawDataset.run_preprocess(Feat(die_at=4), seq))
    with pytest.raises(ValueError, match="No new recognizable"):
        RawDataset.init(seq, merge=True)
    assert "feat" not in read_config(seq)["channels"]
    assert any("unfinished" in i for i in verify_config(seq))
    RawDataset.run_preprocess(Feat(), seq)
    assert verify_config(seq) == []


@posix
def test_a_leftover_already_taken_for_a_raw_channel_is_recovered(tmp_path):
    seq = _seq(tmp_path / "seq")
    RawDataset(seq)
    _killed(lambda: RawDataset.run_preprocess(Feat(die_at=4), seq))
    register_raw_channel(seq, "feat", "npys")  # what an older init --merge wrote
    RawDataset.run_preprocess(Feat(), seq)
    assert read_config(seq)["channels"]["feat"]["kind"] == "preprocess"
    assert len(RawDataset(seq, keys=["feat"])) == N


@posix
def test_loading_says_an_output_is_unfinished(tmp_path):
    root = tmp_path / "root"
    for s in ("s1", "s2"):
        _seq(root / s)
    RawDataset.run_preprocess(Feat(), root)
    _killed(
        lambda: RawDataset.run_preprocess(Feat(5.0, die_at=N + 3), root, overwrite=True)
    )
    # s1 is wholly rewritten, under the old declaration: unfinished all the same.
    for s in ("s1", "s2"):
        with pytest.raises(ValueError, match="unfinished output.*again"):
            RawDataset(root / s, keys=["feat"])
        with pytest.warns(UserWarning, match="unfinished output"):
            assert RawDataset(root / s).keys == ["lidar"]
        assert any("unfinished" in i for i in verify_config(root / s))
    with pytest.raises(ValueError, match="unfinished"):
        ChannelWriter(root / "s1", "feat")
    RawDataset.run_preprocess(Feat(), root)  # recovers without a flag
    assert len(RawDataset(root, keys=["feat"])) == 2 * N


@posix
def test_a_kill_while_the_old_output_is_deleted_is_not_reused(tmp_path):
    seq = _seq(tmp_path / "seq")
    RawDataset.run_preprocess(Feat(), seq)

    def dies():
        real, calls = os.unlink, []

        def unlink(*a, **kw):
            if "00000" in str(a[0]):
                calls.append(1)
                if len(calls) > 3:
                    os.kill(os.getpid(), signal.SIGKILL)
            return real(*a, **kw)

        os.unlink = unlink
        RawDataset.run_preprocess(Feat(), seq, overwrite=True)

    _killed(dies)
    assert len(list((seq / "feat").glob("*.npy"))) < N
    RawDataset.run_preprocess(Feat(), seq, reuse=True)
    assert len(RawDataset(seq, keys=["feat"])) == N


def test_a_refused_run_leaves_the_leftover_of_an_earlier_one(tmp_path):
    root = tmp_path / "root"
    for s in ("s1", "s2"):
        RawDataset(_seq(root / s))
        (root / s / "feat").mkdir()
    np.save(root / "s1" / "feat" / "000000.npy", np.zeros(3))
    (root / "s1" / "feat" / MARKER).touch()
    np.save(root / "s2" / "feat" / "mine.npy", np.zeros(3))
    before = _files(root)
    with pytest.raises(FileExistsError):
        RawDataset.run_preprocess(Feat(), root)
    assert _files(root) == before


# ------------------------------------------------------------- two runs at once


def _once_checked(monkeypatch, then):
    """Call *then* when a run has passed every check, before it writes."""
    report = runner.logger.info

    def info(msg, *a):
        if "frame%s" in msg:  # the line logged at that point
            then()
        report(msg, *a)

    monkeypatch.setattr(runner.logger, "info", info)


def test_a_run_that_started_meanwhile_is_not_written_over(tmp_path, monkeypatch):
    """The other run writes the whole output between this one's checks and its
    marker."""
    seq = _seq(tmp_path / "seq")
    RawDataset(seq)

    def other():
        monkeypatch.undo()
        RawDataset.run_preprocess(Feat(7.0), seq)

    _once_checked(monkeypatch, other)
    with pytest.raises(FileExistsError, match="another run"):
        RawDataset.run_preprocess(Feat(), seq)
    assert RawDataset(seq, keys=["feat"])[0].data["feat"][0] == 7


@posix
def test_the_marker_is_taken_by_one_run_only(tmp_path, monkeypatch):
    """Both runs have passed every check when they reach the marker."""
    ctx = multiprocessing.get_context("fork")
    seq = _seq(tmp_path / "seq")
    RawDataset(seq)
    barrier, results = ctx.Barrier(2), ctx.Queue()

    class Slow(Feat):
        def __call__(self, sample):
            import time

            time.sleep(0.02)
            return super().__call__(sample)

    def go(value):
        _once_checked(monkeypatch, lambda: barrier.wait(20))
        try:
            RawDataset.run_preprocess(Slow(value), seq)
            results.put("ok")
        except FileExistsError:
            results.put("refused")

    ps = [ctx.Process(target=go, args=(v,)) for v in (1.0, 2.0)]
    for p in ps:
        p.start()
    got = sorted(results.get(timeout=30) for _ in ps)
    for p in ps:
        p.join()
    assert got == ["ok", "refused"]
    frames = [float(s.data["feat"][0]) for s in RawDataset(seq, keys=["feat"])]
    assert len(frames) == N and frames[0] in (1, 2)
    assert frames == [frames[0] + i for i in range(N)]


# ------------------------------------------- every frame against its format


class PerSequence(SequencePreprocessor):
    output_key = "out"
    input_keys = ["lidar"]
    timestamps_from = "lidar"

    def __init__(self, *results):
        self._results = list(results)

    def __call__(self, frames):
        return self._results.pop(0)


F32 = np.ones((N, 3, 4), np.float32)


@pytest.mark.parametrize(
    "second", [np.ones((N, 2, 6), np.float32), np.full((N, 3, 4), 1 / 3)]
)
def test_a_later_sequence_is_checked_against_the_format(tmp_path, second):
    root = tmp_path / "root"
    for s in ("s1", "s2"):
        _seq(root / s)
    with pytest.raises(ValueError, match="cannot be stored in the 'bin' format"):
        RawDataset.run_preprocess(PerSequence(F32, second), root, output_format="bin")
    assert not (root / "s1" / "out").exists()


def test_a_later_row_is_checked_against_the_format(tmp_path):
    rows = [np.ones((3, 4), np.float32)] * (N - 1) + [np.ones((3, 5), np.float32)]
    with pytest.raises(ValueError, match="cannot be stored in the 'bin' format"):
        RawDataset.run_preprocess(
            PerSequence(rows), _seq(tmp_path / "seq"), output_format="bin"
        )


RAGGED = [np.arange(3 + i, dtype=np.float32) for i in range(N)]


@pytest.mark.parametrize("stacked", ["npy", "zarr"])
def test_a_later_ragged_sequence_falls_back_for_all(tmp_path, stacked):
    from apairo.preprocess import Convert

    if stacked == "zarr":
        pytest.importorskip("zarr")
    root = tmp_path / "root"
    for s in ("s1", "s2"):
        _seq(root / s)
    # The output takes the format its input is stored in.
    RawDataset.run_preprocess(Convert("lidar", to=stacked, output_key="src"), root)
    first = np.arange(N * 5, dtype=np.float32).reshape(N, 5)
    p = PerSequence(first, RAGGED)
    p.input_keys, p.timestamps_from = ["src"], None
    RawDataset.run_preprocess(p, root)
    for s, rows in (("s1", first), ("s2", RAGGED)):
        assert read_config(root / s)["channels"]["out"]["loader"] == "npys"
        ds = RawDataset(root / s, keys=["out"])
        assert len(list((root / s / "out").iterdir())) == N + 1
        for i, row in enumerate(rows):
            np.testing.assert_array_equal(ds.loaders["out"][i], row)


def test_a_later_ragged_sequence_is_refused_in_a_requested_format(tmp_path):
    root = tmp_path / "root"
    for s in ("s1", "s2"):
        _seq(root / s)
    with pytest.raises(ValueError, match="rows of different shapes"):
        RawDataset.run_preprocess(PerSequence(F32, RAGGED), root, output_format="npy")
    assert not (root / "s1" / "out").exists()


def test_a_frame_output_ragged_in_one_sequence_falls_back_for_all(tmp_path):
    root = tmp_path / "root"
    for s in ("s1", "s2"):
        d = _seq(root / s) / "imu"
        d.mkdir()
        np.save(d / "imu.npy", np.arange(N * 3.0).reshape(N, 3))
        np.savetxt(d / "timestamps.txt", np.arange(N) * 1.0)

    class Crop(FramePreprocessor):
        output_key = "crop"
        input_keys = ["imu"]

        def __init__(self):
            self._n = 0

        def __call__(self, sample):
            self._n += 1
            return sample.data["imu"][: 3 if self._n <= N else 1 + self._n % 2]

    RawDataset.run_preprocess(Crop(), root)
    for s in ("s1", "s2"):
        assert len(RawDataset(root / s, keys=["crop"])) == N


@pytest.mark.parametrize("fmt", ["npys", "npy", "zarr"])
def test_a_preprocessor_may_reuse_its_buffer(tmp_path, fmt):
    if fmt == "zarr":
        pytest.importorskip("zarr")

    class Buffered(FramePreprocessor):
        output_key = "out"
        input_keys = ["lidar"]

        def __init__(self):
            self._buffer = np.zeros(3, np.float32)

        def __call__(self, sample):
            self._buffer[:] = sample.data["lidar"][0, 0]
            return self._buffer

    seq = _seq(tmp_path / "seq")
    RawDataset.run_preprocess(Buffered(), seq, output_format=fmt)
    ds = RawDataset(seq, keys=["out"])
    assert [s.data["out"][0] for s in ds] == list(range(N))


def test_an_old_output_that_was_not_reached_stays(tmp_path, monkeypatch):
    root = tmp_path / "root"
    for s in ("s1", "s2"):
        _seq(root / s)
    RawDataset.run_preprocess(Feat(), root)
    clear, before = runner._clear, _files(root / "s2")

    def fails_once(directory):
        monkeypatch.setattr(runner, "_clear", clear)
        raise PermissionError("read-only disk")

    monkeypatch.setattr(runner, "_clear", fails_once)
    with pytest.raises(PermissionError):
        RawDataset.run_preprocess(Feat(2.0), root, overwrite=True)
    assert "feat" not in read_config(root / "s1")["channels"]
    assert _files(root / "s2") == before
    assert len(RawDataset(root / "s2", keys=["feat"])) == N


def test_a_profiled_dataset_says_an_output_is_unfinished(tmp_path):
    from pathlib import Path

    from apairo.dataset import Rellis3DDataset

    root = tmp_path / "rellis"
    shutil.copytree(Path(__file__).parent.parent / "assets" / "mini_rellis", root)

    class Count(FramePreprocessor):
        output_key = "npts"
        input_keys = ["lidar"]

        def __call__(self, sample):
            return np.array([len(sample.data["lidar"])])

    Rellis3DDataset.run_preprocess(Count(), root)
    Rellis3DDataset.run_preprocess(Count(), root, overwrite=True)
    (next(root.rglob("npts")) / MARKER).touch()
    with pytest.raises(ValueError, match="unfinished output"):
        Rellis3DDataset(root, keys=["npts"])
    Rellis3DDataset.run_preprocess(Count(), root, reuse=True)
    assert len(Rellis3DDataset(root, keys=["npts"])) > 0
