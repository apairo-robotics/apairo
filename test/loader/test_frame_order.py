"""Frames named by plain integers are read in numeric order, padded or not:
by name, 10 would come before 2 and take its timestamp."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from apairo import RawDataset
from apairo.core.config import read_config, write_config
from apairo.core.naming import frame_order
from apairo.core.preprocessor import FramePreprocessor

N = 12


def _write(d, i, ext):
    if ext == "npy":
        np.save(d / f"{i}.npy", np.full(2, float(i)))
    elif ext == "bin":
        np.full((1, 4), float(i), dtype=np.float32).tofile(d / f"{i}.bin")
    else:
        (d / f"{i}.pcd").write_text(
            "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nWIDTH 1\nHEIGHT 1\nPOINTS 1\n"
            f"DATA ascii\n{i} {i} {i}\n"
        )


@pytest.mark.parametrize("ext", ["npy", "bin", "pcd"])
def test_unpadded_frames_keep_their_own_timestamp(tmp_path, ext):
    d = tmp_path / "lidar"
    d.mkdir()
    for i in range(N):
        _write(d, i, ext)
    np.savetxt(d / "timestamps.txt", np.arange(N) * 0.1)
    ds = RawDataset(tmp_path)
    read = [int(np.asarray(ds.loaders["lidar"][i]).flat[0]) for i in range(N)]
    assert read == list(range(N))
    assert list(ds.frame_stems) == [str(i) for i in range(N)]


def test_suffixed_variants_follow_the_same_order(tmp_path):
    d = tmp_path / "lidar"
    d.mkdir()
    for i in range(N):
        np.save(d / f"{i}.npy", np.full(2, float(i)))
        np.save(d / f"{i}_intensity.npy", np.full(1, float(i)))
    np.savetxt(d / "timestamps.txt", np.arange(N) * 0.1)
    ds = RawDataset(tmp_path)
    variant = next(k for k in ds.keys if k.endswith("intensity"))
    assert [int(ds.loaders[variant][i][0]) for i in range(N)] == list(range(N))


def test_base_channel_keeps_numeric_order_beside_variants(tmp_path):
    """Review 2026-12-09: with suffixed variants beside the frames, the base
    channel is still read in numeric order, each frame with its own timestamp."""
    d = tmp_path / "lidar"
    d.mkdir()
    for i in range(N):
        np.save(d / f"{i}.npy", np.full(2, float(i)))
        np.save(d / f"{i}_intensity.npy", np.full(1, float(i)))
    np.savetxt(d / "timestamps.txt", np.arange(N) * 0.1)
    ds = RawDataset(tmp_path)
    assert [int(ds.loaders["lidar"][i][0]) for i in range(N)] == list(range(N))


def test_frame_order_rules():
    assert frame_order(["10.npy", "2.npy", "1.npy"]) == ["1.npy", "2.npy", "10.npy"]
    assert frame_order(["000010.npy", "000002.npy"]) == ["000002.npy", "000010.npy"]
    # Not all integers: by name, as before.
    assert frame_order(["b10.npy", "b2.npy"]) == ["b10.npy", "b2.npy"]
    assert frame_order(["10.npy", "x.npy", "2.npy"]) == ["10.npy", "2.npy", "x.npy"]
    assert frame_order([]) == []


def test_key_regex_leaves_variant_files_to_their_sub_channel(tmp_path):
    """Review 2026-12-09: a `key: {name: '(\\d+)'}` on a directory that holds
    suffixed variants reads only the base frames, not `*_intensity.npy`."""
    d = tmp_path / "lidar"
    d.mkdir()
    for i in range(3):
        np.save(d / f"{i:06d}.npy", np.zeros((4, 3)))
        np.save(d / f"{i:06d}_intensity.npy", np.zeros(4))
    np.savetxt(d / "timestamps.txt", np.arange(3) * 0.1)
    RawDataset(tmp_path)  # first opening registers lidar and lidar_intensity
    (tmp_path / "apairo.yaml").write_text(
        "version: 1\nchannels:\n  lidar:\n    key: {name: '(\\d+)'}\n"
    )
    ds = RawDataset(tmp_path)
    assert len(ds.loaders["lidar"]) == 3
    assert [ds.loaders["lidar"][i].shape for i in range(3)] == [(4, 3)] * 3
    assert list(ds.timestamps["lidar"]) == [0.0, 1.0, 2.0]
    assert len(ds.loaders["lidar_intensity"]) == 3


# ── one order rule (review 2026-12-23, CFG-03, 04, 05, 07) ───────────────────


def _frames(d, names):
    d.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        np.save(d / f"{name}.npy", np.full(2, float(i)))


def _values(ds, key):
    return [int(ds.loaders[key][i][0]) for i in range(len(ds.loaders[key]))]


_SEC_MS = [f"{100 + i}_{(i * 137) % 1000:03d}" for i in range(10)]
_CAM = "  cam: {loader: npys, key: {name: '(\\d+)_(\\d+)', units: [s, ms]}}\n"


@pytest.mark.parametrize("n_before", [4, 10])
def test_opening_before_declaring_the_key_loses_no_frame(tmp_path, n_before):
    """CFG-03: the scan took the milliseconds for suffixes (`cam_137`)."""
    _frames(tmp_path / "imu", ["0", "1"])
    np.savetxt(tmp_path / "imu" / "timestamps.txt", [0.0, 1.0])
    _frames(tmp_path / "cam", _SEC_MS[:n_before])
    with pytest.warns(UserWarning, match="cam_137"):
        RawDataset(tmp_path)
    _frames(tmp_path / "cam", _SEC_MS)
    (tmp_path / "apairo.yaml").write_text("version: 1\nchannels:\n" + _CAM)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nor are the junk channels brought up
        ds = RawDataset(tmp_path)
    assert ds.keys == ["cam", "imu"]
    assert _values(ds, "cam") == list(range(10))


_DECIMALS = ["1305031102.175304", "1305031102.2", "1305031102.25", "1305031103.1"]


@pytest.mark.parametrize("field", ["key", "order"])
def test_a_decimal_fraction_sorts_as_a_fraction(tmp_path, field):
    """CFG-04: `.2` comes after `.175304`, as in the number it writes."""
    _frames(tmp_path / "rgb", _DECIMALS)
    np.savetxt(tmp_path / "rgb" / "timestamps.txt", np.arange(4.0))
    (tmp_path / "apairo.yaml").write_text(
        "version: 1\nchannels:\n"
        f"  rgb: {{loader: npys, {field}: {{name: '(\\d+)\\.(\\d+)'}}}}\n"
    )
    assert _values(RawDataset(tmp_path), "rgb") == [0, 1, 2, 3]


@pytest.mark.parametrize("field", ["key", "order"])
def test_a_variant_follows_the_regex_of_its_base_channel(tmp_path, field):
    """CFG-07: both channels share a clock, so row i is the same frame in both."""
    _frames(tmp_path / "lidar", [f"f{i}" for i in range(12)])
    _frames(tmp_path / "lidar", [f"f{i}_intensity" for i in range(12)])
    np.savetxt(tmp_path / "lidar" / "timestamps.txt", np.arange(12.0))
    (tmp_path / "apairo.yaml").write_text(
        "version: 1\nchannels:\n"
        f"  lidar: {{loader: npys, {field}: {{name: 'f(\\d+)'}}}}\n"
        "  lidar_intensity: {loader: npys, directory: lidar, suffix: intensity}\n"
    )
    ds = RawDataset(tmp_path)
    assert _values(ds, "lidar") == list(range(12))
    assert _values(ds, "lidar_intensity") == list(range(12))


class _Copy(FramePreprocessor):
    output_loader = "npy"

    def __init__(self, source, output, **declared):
        self.input_keys, self.output_key = [source], output
        for name, value in declared.items():
            setattr(self, name, value)

    def __call__(self, sample):
        return np.asarray(sample.data[self.input_keys[0]])


def _written_by_0_11(seq, **declared):
    """`feat`, a copy of `lidar`, as apairo 0.11 stored it: its rows follow the
    order by name, and its entry has no `frame_order`."""
    names = [str(i) for i in range(12)]
    _frames(seq / "lidar", names)
    _frames(seq / "lidar", [f"{n}_intensity" for n in names])
    np.savetxt(seq / "lidar" / "timestamps.txt", np.arange(12.0))
    RawDataset(seq, keys=["lidar"]).run_preprocess(_Copy("lidar", "feat", **declared))
    rows = np.array([[float(n)] * 2 for n in sorted(names)])
    np.save(seq / "feat" / "feat.npy", rows)
    config = read_config(seq)
    config["channels"]["feat"].pop("frame_order", None)
    write_config(seq, config)


@pytest.mark.parametrize("declared", [{}, {"timestamps_from": "lidar"}])
def test_an_output_stored_in_the_old_order_is_reported(tmp_path, declared):
    """CFG-05: row i of `feat` came from another frame than row i of `lidar`."""
    _written_by_0_11(tmp_path, **declared)
    with pytest.warns(UserWarning, match="'feat'.*another order.*overwrite=True"):
        ds = RawDataset(tmp_path, keys=["lidar"])
        ds.keys = ["lidar", "feat"]

    # reuse=True does not keep it either, whatever its recipe says.
    ds = RawDataset(tmp_path, keys=["lidar"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds.run_preprocess(_Copy("lidar", "feat", **declared), reuse=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds = RawDataset(tmp_path, keys=["lidar", "feat"])
    assert _values(ds, "feat") == _values(ds, "lidar") == list(range(12))


def test_an_output_derived_from_a_stale_one_is_reported_too(tmp_path):
    """CFG-05: computed today, from rows in the old order."""
    _written_by_0_11(tmp_path)
    with pytest.warns(UserWarning, match="'feat'"):
        RawDataset(tmp_path, keys=["feat"]).run_preprocess(
            _Copy("feat", "feat2", timestamps_from="feat")
        )
    with pytest.warns(UserWarning, match="'feat2'"):
        RawDataset(tmp_path, keys=["feat2"])


def test_a_root_reports_old_outputs_once(tmp_path):
    for s in ("s1", "s2"):
        _written_by_0_11(tmp_path / s)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        RawDataset(tmp_path, keys=["feat"])
    assert [str(w.message).split(" was")[0] for w in caught] == [
        "Preprocessed channel 'feat' in 's1', 's2'"
    ]
    assert caught[0].filename == __file__


def test_an_output_of_padded_frames_is_not_reported(tmp_path):
    _frames(tmp_path / "lidar", [f"{i:06d}" for i in range(12)])
    _frames(tmp_path / "lidar", [f"{i:06d}_intensity" for i in range(12)])
    np.savetxt(tmp_path / "lidar" / "timestamps.txt", np.arange(12.0))
    RawDataset(tmp_path, keys=["lidar"]).run_preprocess(_Copy("lidar", "feat"))
    config = read_config(tmp_path)
    config["channels"]["feat"].pop("frame_order", None)
    write_config(tmp_path, config)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        RawDataset(tmp_path)
