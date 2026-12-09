"""Friction F-52, cas concrets 2026-12-09: row reads must not redo work per row."""

import h5py
import numpy as np
import pytest

from apairo.loader.hdf5_loader import Hdf5ArrayLoader


def test_hdf5_rows_look_the_dataset_up_once(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "a.hdf5", "w") as f:
        f["data/demo_1/obs/pos"] = np.arange(50.0).reshape(10, 5)
    loader = Hdf5ArrayLoader(str(tmp_path), array="/data/demo_1/obs/pos")
    lookups = []
    original = h5py.Group.__getitem__
    monkeypatch.setattr(
        h5py.Group,
        "__getitem__",
        lambda self, k: (lookups.append(k), original(self, k))[1],
    )
    for k in range(30):
        np.testing.assert_array_equal(loader[k % 10], np.arange(5.0) + 5 * (k % 10))
    loader._handle.close()
    assert len(lookups) == 1


def test_zarr_sequential_rows_read_the_array_once(tmp_path, monkeypatch):
    zarr = pytest.importorskip("zarr")
    from apairo.loader.zarr_loader import ZarrLoader

    data = np.random.default_rng(0).normal(size=(500, 3))
    arr = zarr.create_array(
        store=str(tmp_path / "a"), shape=data.shape, chunks=(500, 3), dtype="f8"
    )
    arr[:] = data
    loader = ZarrLoader(tmp_path / "a")
    reads = []
    original = type(loader._array).__getitem__
    monkeypatch.setattr(
        type(loader._array),
        "__getitem__",
        lambda self, k: (reads.append(k), original(self, k))[1],
    )
    for i in range(500):
        np.testing.assert_array_equal(loader[i], data[i])
    assert len(reads) == 1
    np.testing.assert_array_equal(loader[-1], data[-1])
    with pytest.raises(IndexError):
        loader[500]
