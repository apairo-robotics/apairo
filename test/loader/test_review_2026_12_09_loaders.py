"""Review 2026-12-09: AppleDouble companions and lazy hdf5 handles."""

import numpy as np
import pytest
from PIL import Image

from apairo.loader import BINLoader, IMGLoader, PCDLoader
from apairo.loader.hdf5_loader import Hdf5ArrayLoader


def test_dotfiles_ignored_by_default_listing(tmp_path):
    """Review 2026-12-09: '._xxx' companions are not frames (CORE-48)."""
    for i in range(3):
        np.zeros((2, 4), np.float32).tofile(tmp_path / f"{i:06d}.bin")
    np.zeros(8, np.float32).tofile(tmp_path / "._000000.bin")
    assert len(BINLoader(str(tmp_path))) == 3

    img = tmp_path / "img"
    img.mkdir()
    for i in range(3):
        Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(img / f"{i:06d}.png")
    (img / "._000000.png").write_bytes(b"\x00\x05\x16\x07")
    assert len(IMGLoader(str(img))) == 3

    pcd = tmp_path / "pcd"
    pcd.mkdir()
    header = (
        "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        "WIDTH 1\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 1\nDATA ascii\n"
    )
    for i in range(3):
        (pcd / f"{i:06d}.pcd").write_text(header + "1 2 3\n")
    (pcd / "._000000.pcd").write_bytes(b"\x00\x05\x16\x07")
    assert len(PCDLoader(str(pcd))) == 3


def test_hdf5_construction_keeps_no_file_open(tmp_path):
    """Review 2026-12-09: constructing the loader must not hold the file (CORE-46)."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["x"] = np.arange(12).reshape(4, 3)
    loader = Hdf5ArrayLoader(str(tmp_path), "x")
    assert len(loader) == 4 and loader.shape == (3,)
    assert loader._handle._file is None
    assert loader[1].tolist() == [3, 4, 5]
    assert loader._handle._file is not None
