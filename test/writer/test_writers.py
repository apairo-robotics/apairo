import numpy as np
import pytest

from apairo.writer import WRITERS, BINWriter, NPYWriter


@pytest.fixture
def arr():
    return np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)


class TestNPYWriter:
    def test_creates_file(self, tmp_path, arr):
        path = tmp_path / "out.npy"
        NPYWriter().write(arr, path)
        assert path.exists()

    def test_creates_parent_dirs(self, tmp_path, arr):
        path = tmp_path / "a" / "b" / "c" / "out.npy"
        NPYWriter().write(arr, path)
        assert path.exists()

    def test_content(self, tmp_path, arr):
        path = tmp_path / "out.npy"
        NPYWriter().write(arr, path)
        loaded = np.load(path)
        np.testing.assert_array_almost_equal(loaded, arr)


class TestBINWriter:
    def test_creates_file(self, tmp_path, arr):
        path = tmp_path / "out.bin"
        BINWriter().write(arr, path)
        assert path.exists()

    def test_creates_parent_dirs(self, tmp_path, arr):
        path = tmp_path / "p" / "q" / "out.bin"
        BINWriter().write(arr, path)
        assert path.exists()

    def test_content(self, tmp_path, arr):
        path = tmp_path / "out.bin"
        BINWriter().write(arr, path)
        loaded = np.fromfile(path, dtype=np.float32).reshape(arr.shape)
        np.testing.assert_array_almost_equal(loaded, arr)


class TestWRITERS:
    def test_npy_key(self):
        assert WRITERS["npy"] is NPYWriter

    def test_npys_key(self):
        assert WRITERS["npys"] is NPYWriter

    def test_bin_key(self):
        assert WRITERS["bin"] is BINWriter

    def test_unknown_key_raises(self):
        with pytest.raises(KeyError):
            _ = WRITERS["xyz"]


def test_tar_image_writer_refuses_what_it_would_corrupt(tmp_path):
    pytest.importorskip("PIL")
    from apairo.writer import TarImageWriter

    depth = np.full((4, 4), 60000, dtype=np.uint16)
    with pytest.raises(TypeError, match="uint8 images.*got uint16"):
        TarImageWriter().write(depth, tmp_path / "images.tar")
    TarImageWriter().write(np.zeros((4, 4, 3), np.uint8), tmp_path / "images.tar")


def test_tar_image_writer_mono_stack(tmp_path):
    """Review 2026-12-09: a (N, H, W) stack of mono frames is N images (CORE-44)."""
    import tarfile

    from apairo.writer.tar_writer import TarImageWriter

    for shape in [(5, 48, 64), (5, 4, 5), (5, 48, 64, 1)]:
        out = tmp_path / f"{len(shape)}_{shape[2]}.tar"
        TarImageWriter().write(np.zeros(shape, np.uint8), out)
        with tarfile.open(out) as tf:
            assert len(tf.getnames()) == 5
