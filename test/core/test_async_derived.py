"""Integration tests: async derived channels are self-contained (own timestamps.txt)."""

import numpy as np
import pytest

from apairo.core.preprocessor import FramePreprocessor
from apairo.core.sample import Sample
from apairo.dataset.tartan_kitti import TartanKittiDataset


class _Identity(FramePreprocessor):
    output_key = "voxel"
    output_loader = "npys"
    input_keys = ["velodyne_0"]
    timestamps_from = "velodyne_0"
    sources = ["velodyne_0"]

    def __call__(self, sample: Sample) -> np.ndarray:
        return sample.data["velodyne_0"]


@pytest.fixture
def tartan_seq(tmp_path):
    n = 4
    vel_dir = tmp_path / "velodyne_0"
    vel_dir.mkdir()
    for i in range(n):
        np.save(vel_dir / f"{i:06d}.npy", np.random.rand(10, 4).astype(np.float32))
    np.savetxt(vel_dir / "timestamps.txt", np.arange(n, dtype=float))
    return tmp_path


def test_runner_writes_own_timestamps(tartan_seq):
    TartanKittiDataset.run_preprocess(_Identity(), tartan_seq)
    assert (tartan_seq / "voxel" / "timestamps.txt").exists()


def test_derived_loads_without_source_in_keys(tartan_seq):
    TartanKittiDataset.run_preprocess(_Identity(), tartan_seq)
    ds = TartanKittiDataset(tartan_seq, keys=["voxel"])
    assert len(ds) == 4
    s = ds[0]
    assert "voxel" in s.data
    assert "velodyne_0" not in s.data
    assert s.timestamp is not None


def test_derived_timestamps_match_source(tartan_seq):
    TartanKittiDataset.run_preprocess(_Identity(), tartan_seq)
    ds_derived = TartanKittiDataset(tartan_seq, keys=["voxel"])
    ds_source = TartanKittiDataset(tartan_seq, keys=["velodyne_0"])
    np.testing.assert_array_equal(
        ds_derived.timestamps["voxel"],
        ds_source.timestamps["velodyne_0"],
    )


def _borrowing_seq(root, names):
    """camera (clock in its file names) and the channels in *names* ({name:
    timestamps_from}); each channel holds five frames."""
    from apairo.core.config import write_config

    channels = {"camera": {"kind": "raw", "loader": "npys", "key": {"name": r"f(\d+)"}}}
    for name, src in names.items():
        channels[name] = {
            "kind": "preprocess",
            "loader": "npys",
            "timestamps_from": src,
        }
    for name in ("camera", *names):
        (root / name).mkdir()
        for i in range(5):
            np.save(
                root / name / (f"f{i}.npy" if name == "camera" else f"{i}.npy"),
                np.zeros(2),
            )
    write_config(root, {"version": 1, "channels": channels})


def test_borrowed_clock_from_unloaded_key_source(tmp_path):
    """Review 2026-12-09: a source whose clock is a `key:` need not be in keys."""
    from apairo.dataset.raw import RawDataset

    _borrowing_seq(tmp_path, {"masks": "camera"})
    ds = RawDataset(tmp_path, keys=["masks"])
    assert list(ds.timestamps) == ["masks"]
    assert ds.timestamps["masks"].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("derived", ["trav", "a_trav"])
def test_borrowed_clock_chain_any_name_order(tmp_path, derived):
    """Review 2026-12-09: a chain of borrowed clocks resolves whatever the names."""
    from apairo.dataset.raw import RawDataset

    _borrowing_seq(tmp_path, {"ground": "camera", derived: "ground"})
    for keys in (None, [derived]):
        ds = RawDataset(tmp_path, keys=keys)
        assert ds.timestamps[derived].tolist() == [0, 1, 2, 3, 4]


def test_borrowed_clock_cycle_errors(tmp_path):
    """Review 2026-12-09: a timestamps_from cycle is an error, not a recursion."""
    from apairo.dataset.raw import RawDataset

    _borrowing_seq(tmp_path, {"a": "b", "b": "a"})
    with pytest.raises(ValueError, match="cycle"):
        RawDataset(tmp_path, keys=["a"])
