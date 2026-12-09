"""A preprocess run never corrupts what is already there.

An output may replace an earlier output of its own name -- wholly, so files of
a previous format are never read back with the new ones -- and nothing else: not
a raw channel, a sub-channel, another channel's public name, nor data apairo
did not write. Every output's format is decided before any is written, and a
stacked format is not chosen where it could not hold the run's frames.
"""

from __future__ import annotations

import numpy as np
import pytest

from apairo.core.config import read_config, write_config
from apairo.core.preprocessor import FramePreprocessor, SequencePreprocessor
from apairo.core.sample import Sample
from apairo.dataset.raw import RawDataset
from apairo.preprocess import Convert

N = 4


def _seq(path, *, suffix=False, **extra):
    d = path / "lidar"
    d.mkdir(parents=True)
    for i in range(N):
        np.save(d / f"{i:06d}.npy", np.full((3, 3), i, np.float32))
        if suffix:
            np.save(d / f"{i:06d}_intensity.npy", np.full(3, i, np.uint8))
    np.savetxt(d / "timestamps.txt", 100 + np.arange(N) * 0.1)
    channels = {"lidar": {"kind": "raw", "loader": "npys", **extra}}
    if suffix:
        channels["lidar_intensity"] = {
            "kind": "raw",
            "loader": "npys",
            "directory": "lidar",
            "suffix": "intensity",
        }
    write_config(path, {"version": 1, "channels": channels})
    return path


def test_overwrite_replaces_the_output_wholly(tmp_path):
    seq = _seq(tmp_path / "seq")
    RawDataset.run_preprocess(Convert("lidar", to="npys", output_key="copy"), seq)
    RawDataset.run_preprocess(
        Convert("lidar", to="npy", output_key="copy"), seq, overwrite=True
    )
    assert sorted(p.name for p in (seq / "copy").iterdir()) == [
        "copy.npy",
        "timestamps.txt",
    ]
    ds = RawDataset(seq, keys=["lidar", "copy"])
    for i in range(N):
        np.testing.assert_array_equal(ds.loaders["copy"][i], ds.loaders["lidar"][i])


@pytest.mark.parametrize("name", ["lidar", "lidar_intensity"])
def test_an_output_never_replaces_a_raw_channel(tmp_path, name):
    seq = _seq(tmp_path / "seq", suffix=True)
    with pytest.raises(FileExistsError, match=f"'{name}' is a raw channel"):
        RawDataset.run_preprocess(Convert("lidar", to="npy", output_key=name), seq)
    assert read_config(seq)["channels"][name]["kind"] == "raw"


def test_an_output_never_takes_a_channel_s_public_name(tmp_path):
    seq = _seq(tmp_path / "seq")
    (seq / "apairo.yaml").write_text(
        "version: 1\nchannels:\n  lidar: {alias: points}\n"
    )
    with pytest.raises(
        FileExistsError, match="'points' is the public name of channel 'lidar'"
    ):
        RawDataset.run_preprocess(Convert("points", to="npy", output_key="points"), seq)
    RawDataset(seq)  # still loads


def test_every_sequence_of_a_root_is_checked(tmp_path):
    root = tmp_path / "root"
    _seq(root / "a")
    _seq(root / "b")
    depth = root / "b" / "depth"
    depth.mkdir()
    for i in range(N):
        np.save(depth / f"{i:06d}.npy", np.zeros(2))
    np.savetxt(depth / "timestamps.txt", 100 + np.arange(N) * 0.1)
    cfg = read_config(root / "b")
    cfg["channels"]["depth"] = {"kind": "raw", "loader": "npys"}
    write_config(root / "b", cfg)
    with pytest.raises(FileExistsError, match="'depth' is a raw channel in .*b"):
        RawDataset.run_preprocess(Convert("lidar", to="npys", output_key="depth"), root)
    assert sorted(p.name for p in depth.iterdir())[0] == "000000.npy"


def test_data_apairo_did_not_write_is_left_alone(tmp_path):
    seq = _seq(tmp_path / "seq")
    (seq / "notes").mkdir()
    (seq / "notes" / "field_log.txt").write_text("kept by hand")
    with pytest.raises(FileExistsError, match="holds data apairo did not write"):
        RawDataset.run_preprocess(
            Convert("lidar", to="npys", output_key="notes"), seq, overwrite=True
        )
    assert (seq / "notes" / "field_log.txt").read_text() == "kept by hand"


def test_a_refused_output_leaves_no_other_half_written(tmp_path):
    class Two(FramePreprocessor):
        output_keys = ["a", "b"]
        input_keys = ["lidar"]
        output_loader = "bin"

        def __call__(self, sample: Sample):
            return {"a": np.zeros((5, 4), np.float32), "b": np.zeros(3)}

    seq = _seq(tmp_path / "seq")
    with pytest.raises(ValueError, match="output 'b'"):
        RawDataset.run_preprocess(Two(), seq)
    assert not (seq / "a").exists()


class _Crop(FramePreprocessor):
    output_key = "crop"
    input_keys = ["imu"]

    def __call__(self, sample: Sample):
        rows = sample.data["imu"]
        return rows[: 1 + int(rows[0, 0]) // 6 % 3]  # frame i: 1 + i % 3 rows


def _stacked_input(path):
    d = path / "imu"
    d.mkdir(parents=True)
    np.save(d / "imu.npy", np.arange(N * 3 * 2, dtype=np.float64).reshape(N, 3, 2))
    np.savetxt(d / "timestamps.txt", 100 + np.arange(N) * 0.1)
    write_config(
        path, {"version": 1, "channels": {"imu": {"kind": "raw", "loader": "npy"}}}
    )
    return path


def test_a_stacked_format_chosen_for_its_input_falls_back_when_ragged(tmp_path):
    seq = _stacked_input(tmp_path / "seq")
    RawDataset.run_preprocess(_Crop(), seq)
    assert read_config(seq)["channels"]["crop"]["loader"] == "npys"
    ds = RawDataset(seq, keys=["crop"])
    assert {ds.loaders["crop"][i].shape[0] for i in range(N)} == {1, 2, 3}


def test_a_stacked_format_asked_for_still_refuses_ragged_output(tmp_path):
    seq = _stacked_input(tmp_path / "seq")
    with pytest.raises(ValueError, match="changes shape from frame to frame"):
        RawDataset.run_preprocess(_Crop(), seq, output_format="npy")
    assert not (seq / "crop").exists()


def test_a_stacked_format_is_not_used_for_a_split_run(tmp_path):
    """A split listing frames selects some of each sequence's: a stacked array,
    row i being frame i, could not hold them."""
    import shutil
    from pathlib import Path

    from apairo.dataset import Rellis3DDataset

    root = tmp_path / "rellis"
    shutil.copytree(Path(__file__).parent.parent / "assets" / "mini_rellis", root)

    class Mean(FramePreprocessor):
        output_key = "mean_height"
        input_keys = ["lidar"]

        def __call__(self, sample: Sample):
            return sample.data["lidar"][:, 2].mean(keepdims=True)

    with pytest.raises(ValueError, match="covers a selection of them"):
        Rellis3DDataset.run_preprocess(Mean(), root, split="val", output_format="npy")
    Rellis3DDataset.run_preprocess(Mean(), root, split="val")  # per frame
    val = Rellis3DDataset(root, keys=["lidar", "mean_height"], split="val")
    for i in range(len(val)):
        np.testing.assert_allclose(
            val.loaders["mean_height"][i],
            val.loaders["lidar"][i][:, 2].mean(keepdims=True),
        )


def _bin_seq(path):
    d = path / "velodyne"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(3):
        (rng.normal(size=(8, 4)) * 10).astype(np.float32).tofile(d / f"{i:06d}.bin")
    np.savetxt(d / "timestamps.txt", np.arange(3) * 0.1)
    return path


class _Drift(FramePreprocessor):
    output_key = "drift"
    input_keys = ["velodyne"]

    def __call__(self, sample: Sample):
        cloud = sample.data["velodyne"]
        i = int(round(sample.timestamp * 10))
        if i == 1:
            return cloud.astype(np.float64) + np.array([4.48e6, 0, 0, 0])
        return cloud[:, :3] if i == 2 else cloud


def test_the_format_is_checked_on_every_frame_not_only_the_first(tmp_path):
    """Review 2026-12-09: a bin output chosen on frame 0 silently cast or
    flattened later frames it could not hold; the run now refuses and names
    the way out, and leaves nothing behind."""
    seq = _bin_seq(tmp_path / "seq")
    with pytest.raises(ValueError, match=r"cannot be stored in the 'bin' format"):
        RawDataset.run_preprocess(_Drift(), seq)
    assert not (seq / "drift").exists()
    RawDataset.run_preprocess(_Drift(), seq, output_format="npys")


def _count_on_rellis(tmp_path):
    import shutil
    from pathlib import Path

    root = tmp_path / "rellis"
    shutil.copytree(Path(__file__).parent.parent / "assets" / "mini_rellis", root)

    class Count(FramePreprocessor):
        output_key = "npts"
        output_loader = "npys"
        input_keys = ["lidar"]

        def __call__(self, sample: Sample):
            return np.array([len(sample.data["lidar"])])

    return root, Count


@pytest.mark.parametrize("flag", ["reuse", "overwrite"])
def test_a_split_run_does_not_reuse_or_replace_a_channel_with_data(tmp_path, flag):
    """Review 2026-12-09: a second split sharing sequences with the first was
    skipped as up to date (reuse) or deleted the first split's frames
    (overwrite); it is now refused, and the first split's output stays."""
    from apairo.dataset import Rellis3DDataset

    root, Count = _count_on_rellis(tmp_path)
    Rellis3DDataset.run_preprocess(Count(), root, split="test")
    before = sorted(root.rglob("npts/*.npy"))
    with pytest.raises(FileExistsError, match="without split="):
        Rellis3DDataset.run_preprocess(Count(), root, split="val", **{flag: True})
    assert sorted(root.rglob("npts/*.npy")) == before
    # On the whole root, the channel is filled for every split.
    Rellis3DDataset.run_preprocess(Count(), root, **{flag: True})
    val = Rellis3DDataset(root, keys=["lidar", "npts"], split="val")
    assert len(val) == 3


class _PointLabels(SequencePreprocessor):
    """One label per point: rows of a different length in every frame."""

    output_key = "labels"
    input_keys = ["velodyne"]
    timestamps_from = "velodyne"

    def __init__(self, as_list: bool = False) -> None:
        self.as_list = as_list

    def __call__(self, frames):
        rows = [
            np.zeros(len(s.data["velodyne"]) - i, np.uint8)
            for i, s in enumerate(frames)
        ]
        if self.as_list:
            return rows
        out = np.empty(len(rows), dtype=object)
        out[:] = rows
        return out


@pytest.mark.parametrize("as_list", [False, True])
def test_a_ragged_sequence_output_is_written_per_frame(tmp_path, as_list):
    """Review 2026-12-09: rows of different lengths were stacked into one
    object array, pickled into a .npy that apairo then refused to read."""
    seq = _bin_seq(tmp_path / "seq")
    RawDataset.run_preprocess(_PointLabels(as_list), seq)
    assert read_config(seq)["channels"]["labels"]["loader"] == "npys"
    ds = RawDataset(seq, keys=["labels"])
    assert [len(ds.loaders["labels"][i]) for i in range(3)] == [8, 7, 6]


def test_an_object_array_is_refused_in_a_stacked_format(tmp_path):
    """Review 2026-12-09: np.save pickles an object array; nothing is written."""
    seq = _bin_seq(tmp_path / "seq")
    with pytest.raises(ValueError, match="rows of different shapes"):
        RawDataset.run_preprocess(_PointLabels(), seq, output_format="npy")
    assert not (seq / "labels").exists()
