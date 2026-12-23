from unittest.mock import MagicMock

import numpy as np
import pytest

from apairo.core.sample import Sample
from apairo.dataset.concat import ConcatDataset


def _make_mock_dataset(n: int, key: str = "imu"):
    ds = MagicMock()
    ds.keys = [key]
    ds.timestamps = {key: np.arange(n, dtype=float)}
    ds.is_synchronous = False  # per-channel timestamps -> asynchronous
    ds.__len__ = MagicMock(return_value=n)
    ds.__getitem__ = MagicMock(
        side_effect=lambda i: Sample(data={key: np.zeros(3)}, timestamp=float(i))
    )
    ds.__iter__ = MagicMock(
        return_value=iter(
            [Sample(data={key: np.zeros(3)}, timestamp=float(i)) for i in range(n)]
        )
    )
    return ds


def test_len():
    a, b = _make_mock_dataset(5), _make_mock_dataset(3)
    cd = ConcatDataset([a, b])
    assert len(cd) == 8


def test_getitem_first_dataset():
    a, b = _make_mock_dataset(5), _make_mock_dataset(3)
    cd = ConcatDataset([a, b])
    cd[0]
    a.__getitem__.assert_called_with(0)


def test_getitem_second_dataset():
    a, b = _make_mock_dataset(5), _make_mock_dataset(3)
    cd = ConcatDataset([a, b])
    cd[5]
    b.__getitem__.assert_called_with(0)


def test_getitem_last_element():
    a, b = _make_mock_dataset(5), _make_mock_dataset(3)
    cd = ConcatDataset([a, b])
    cd[7]
    b.__getitem__.assert_called_with(2)


def test_getitem_out_of_range():
    cd = ConcatDataset([_make_mock_dataset(5)])
    with pytest.raises(IndexError):
        cd[5]


def test_iter_full_traversal():
    a, b = _make_mock_dataset(2), _make_mock_dataset(2)
    cd = ConcatDataset([a, b])
    items = list(cd)
    assert len(items) == 4


def test_unified_timestamps():
    a = _make_mock_dataset(3, "imu")
    b = _make_mock_dataset(2, "imu")
    cd = ConcatDataset([a, b])
    assert "imu" in cd.timestamps
    assert len(cd.timestamps["imu"]) == 5


def test_timestamps_none_for_sync_datasets():
    ds = MagicMock()
    ds.keys = ["lidar"]
    ds.timestamps = None
    ds.__len__ = MagicMock(return_value=3)
    cd = ConcatDataset([ds, ds])
    assert cd.timestamps is None
    assert cd.is_synchronous is True


def test_no_mutation_of_sub_datasets():
    """ConcatDataset must not change .keys on its sub-datasets."""
    a = _make_mock_dataset(3, "imu")
    b = _make_mock_dataset(2, "imu")
    original_keys_a = list(a.keys)
    original_keys_b = list(b.keys)
    ConcatDataset([a, b])
    assert a.keys == original_keys_a
    assert b.keys == original_keys_b


def test_key_intersection_projected_in_load():
    """_load must return only intersection keys even when sub-datasets have more."""
    from apairo.core.sample import Sample

    def make_ds(n, keys):
        ds = MagicMock()
        ds.keys = keys
        ds.timestamps = None
        ds.__len__ = MagicMock(return_value=n)
        ds.__getitem__ = MagicMock(
            side_effect=lambda i: Sample(
                data={k: np.zeros(3) for k in keys}, timestamp=float(i)
            )
        )
        return ds

    a = make_ds(3, ["lidar", "labels", "extra"])
    b = make_ds(2, ["lidar", "labels"])
    cd = ConcatDataset([a, b])
    assert set(cd.keys) == {"lidar", "labels"}
    assert "extra" in a.keys  # original not mutated
    sample = cd[0]
    assert set(sample.data.keys()) == {"lidar", "labels"}
    assert "extra" not in sample.data


def test_concat_refuses_datasets_with_no_common_channel():
    """Review 2026-12-09: an empty intersection was accepted (keys == [])."""
    from apairo.core.utils.exceptions import KeysEmptyError

    with pytest.raises(KeysEmptyError, match="share no channel"):
        ConcatDataset([_make_mock_dataset(2, "imu"), _make_mock_dataset(2, "lidar")])


def test_concat_refuses_asynchronous_datasets_with_different_channels():
    """Review 2026-12-09: the events of unshared channels became empty samples."""
    a = _make_mock_dataset(2, "imu")
    a.keys = ["imu", "lidar"]
    with pytest.raises(ValueError, match="same keys"):
        ConcatDataset([a, _make_mock_dataset(2, "imu")])


def test_concat_of_asynchronous_datasets_does_not_load_one_channel():
    """Review 2026-12-09: load(key, idx) mixed event and channel-rank indices."""
    cd = ConcatDataset([_make_mock_dataset(2), _make_mock_dataset(2)])
    assert not cd._reads_channel("imu")
    with pytest.raises(AttributeError, match="asynchronous"):
        cd.load("imu", 1)
