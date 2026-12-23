"""transform() returns a new dataset; in_place=True modifies the one called on.

The default is in_place=False, so a dataset already built does not change
behind the caller's back and two branches of one dataset stay independent.
"""

import warnings

import numpy as np
import pytest

from apairo.core import AbstractDataset, Sample
from apairo.core.preprocessor import FramePreprocessor

LIDAR = np.array([[1.0, 2.0], [3.0, 4.0]])


class TinyDataset(AbstractDataset):
    def __init__(self, n: int = 3):
        self.keys = ["lidar"]
        self.loaders = {}
        self._n = n

    def __len__(self):
        return self._n

    def _load(self, idx):
        return Sample(data={"lidar": LIDAR.copy()})


def _plus_one(x):
    return x + 1


def _times_ten(x):
    return x * 10


class _Double(FramePreprocessor):
    output_key = "doubled"
    output_loader = "npys"
    input_keys = ["lidar"]
    timestamps_from = "lidar"
    sources = ["lidar"]

    def __call__(self, sample):
        return sample.data["lidar"] * 2


@pytest.fixture
def ds():
    return TinyDataset()


def lidar(dataset, idx=0):
    return dataset[idx].data["lidar"]


# ---------------------------------------------------------------- default


def test_default_returns_a_new_dataset(ds):
    out = ds.transform("lidar", _plus_one)
    assert out is not ds
    np.testing.assert_array_equal(lidar(out), LIDAR + 1)
    np.testing.assert_array_equal(lidar(ds), LIDAR)


def test_default_leaves_the_dataset_unchanged_for_every_form(ds):
    ds.transform(lambda s: Sample(data={}))
    ds.transform("lidar", _plus_one, output="lidar_f")
    ds.transform(_Double())
    assert list(ds[0].data) == ["lidar"]
    np.testing.assert_array_equal(lidar(ds), LIDAR)


def test_default_branches_are_independent(ds):
    a = ds.transform("lidar", _plus_one)
    b = ds.transform("lidar", _times_ten)
    np.testing.assert_array_equal(lidar(a), LIDAR + 1)
    np.testing.assert_array_equal(lidar(b), LIDAR * 10)


def test_default_is_silent(ds):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds.transform("lidar", _plus_one)
        ds.transform("lidar", _plus_one, in_place=True)


# ------------------------------------------------------------- explicit


def test_in_place_true_mutates(ds):
    out = ds.transform("lidar", _plus_one, in_place=True)
    assert out is ds
    np.testing.assert_array_equal(lidar(ds), LIDAR + 1)


def test_in_place_false_returns_a_copy(ds):
    out = ds.transform("lidar", _plus_one, in_place=False)
    assert out is not ds
    np.testing.assert_array_equal(lidar(out), LIDAR + 1)
    np.testing.assert_array_equal(lidar(ds), LIDAR)


def test_in_place_false_variants_are_independent(ds):
    a = ds.transform("lidar", _plus_one, in_place=False)
    b = ds.transform("lidar", _times_ten, in_place=False)
    np.testing.assert_array_equal(lidar(a), LIDAR + 1)
    np.testing.assert_array_equal(lidar(b), LIDAR * 10)


def test_in_place_false_copy_does_not_see_later_steps(ds):
    out = ds.transform("lidar", _plus_one, in_place=False)
    ds.transform("lidar", _times_ten, in_place=True)
    np.testing.assert_array_equal(lidar(out), LIDAR + 1)


# ----------------------------------------------------------- assigning


@pytest.mark.parametrize("in_place", [True, False])
def test_assigned_chain_gives_the_same_result_either_way(ds, in_place):
    out = ds.transform("lidar", _plus_one, in_place=in_place)
    out = out.transform("lidar", _times_ten, in_place=in_place)
    np.testing.assert_array_equal(lidar(out), (LIDAR + 1) * 10)


def test_in_place_false_keeps_drop_keys_on_the_copy(ds):
    out = ds.transform("lidar", _plus_one, output="_tmp", keep=False, in_place=False)
    assert "_tmp" not in out[0].data
    assert not getattr(ds, "_drop_keys", set())
