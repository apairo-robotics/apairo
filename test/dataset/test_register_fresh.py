"""Registering a channel in a sequence that has no ``.apairo`` yet keeps the
raw channels: the registry is the sole list of what loading opens."""

import numpy as np
import pytest

import apairo
from apairo.core.config import read_config


def _sequence(path):
    for channel in ("velodyne_0", "multisense_imu"):
        directory = path / channel
        directory.mkdir(parents=True)
        for i in range(3):
            np.save(directory / f"{i:06d}.npy", np.full((4, 4), i, dtype=np.float32))
        np.savetxt(directory / "timestamps.txt", np.arange(3.0))
    return path


def _labels(sequence):
    directory = sequence / "ground"
    directory.mkdir()
    for i in range(3):
        np.save(directory / f"{i:06d}.npy", np.array([i]))
    np.savetxt(directory / "timestamps.txt", np.arange(3.0))


@pytest.mark.parametrize("cls", [apairo.TartanKittiDataset, apairo.RawDataset])
def test_register_channel_on_a_fresh_sequence_keeps_the_raw_channels(tmp_path, cls):
    seq = _sequence(tmp_path / "seq")
    _labels(seq)

    cls.register_channel(seq, "ground", "npys", sources=["velodyne_0"])

    channels = read_config(seq)["channels"]
    assert set(channels) == {"velodyne_0", "multisense_imu", "ground"}
    assert channels["ground"]["kind"] == "preprocess"
    assert len(cls(seq, keys=["velodyne_0", "ground"])) == 6


def test_channel_writer_on_a_fresh_sequence_keeps_the_raw_channels(tmp_path):
    seq = _sequence(tmp_path / "seq")

    with apairo.ChannelWriter(seq, "ground", frame="base") as writer:
        for i in range(3):
            writer.add(np.array([i]), stem=f"{i:06d}", timestamp=float(i))

    channels = read_config(seq)["channels"]
    assert set(channels) == {"velodyne_0", "multisense_imu", "ground"}
    assert channels["ground"]["frame"] == "base"
    assert len(apairo.TartanKittiDataset(seq, keys=["velodyne_0", "ground"])) == 6


def test_register_channel_before_any_data_still_registers(tmp_path):
    seq = tmp_path / "seq"
    seq.mkdir()

    apairo.RawDataset.register_channel(seq, "ground", "npys")

    assert set(read_config(seq)["channels"]) == {"ground"}


def test_a_channel_on_disk_but_unregistered_is_named(tmp_path):
    seq = _sequence(tmp_path / "seq")
    (seq / ".apairo").mkdir()
    (seq / ".apairo" / "channels.yaml").write_text(
        "version: 1\nchannels:\n  multisense_imu: {kind: raw, loader: npys}\n"
    )

    with pytest.raises(KeyError, match=r"velodyne_0.*not registered.*apairo init"):
        apairo.RawDataset(seq, keys=["velodyne_0"])
