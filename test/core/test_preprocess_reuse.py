"""run_preprocess(..., reuse=True): recipe-addressed idempotency."""

import os

import numpy as np
import pytest

from apairo.core.config import read_config
from apairo.core.preprocessor import FramePreprocessor
from apairo.core.sample import Sample
from apairo.dataset.tartan_kitti import TartanKittiDataset
from apairo.preprocess.runner import _recipe_key


class _Scale(FramePreprocessor):
    output_key = "scaled"
    output_loader = "npys"
    input_keys = ["velodyne_0"]
    timestamps_from = "velodyne_0"

    def __init__(self, factor: float) -> None:
        self.factor = factor

    def __call__(self, sample: Sample) -> np.ndarray:
        return sample.data["velodyne_0"] * self.factor


@pytest.fixture
def seq(tmp_path):
    vel = tmp_path / "velodyne_0"
    vel.mkdir()
    for i in range(4):
        np.save(vel / f"{i:06d}.npy", np.full((5, 4), i, dtype=np.float32))
    np.savetxt(vel / "timestamps.txt", np.arange(4, dtype=float))
    return tmp_path


def _scaled(seq, i):
    return np.load(seq / "scaled" / f"{i:06d}.npy")


def test_recipe_is_recorded(seq):
    TartanKittiDataset.run_preprocess(_Scale(2), seq)
    assert read_config(seq)["channels"]["scaled"].get("recipe")


def test_recipe_depends_on_declared_params():
    assert _recipe_key(_Scale(2)) != _recipe_key(_Scale(3))
    assert _recipe_key(_Scale(2)) == _recipe_key(_Scale(2))


def test_reuse_skips_matching_recipe(seq):
    TartanKittiDataset.run_preprocess(_Scale(2), seq)
    before = _scaled(seq, 1)
    np.testing.assert_array_equal(before, np.full((5, 4), 2, dtype=np.float32))
    # a matching recipe is a no-op: no raise, output untouched.
    TartanKittiDataset.run_preprocess(_Scale(2), seq, reuse=True)
    np.testing.assert_array_equal(_scaled(seq, 1), before)


def test_reuse_regenerates_changed_recipe(seq):
    TartanKittiDataset.run_preprocess(_Scale(2), seq)
    # a different scalar param -> different recipe -> regenerate, no overwrite needed.
    TartanKittiDataset.run_preprocess(_Scale(3), seq, reuse=True)
    np.testing.assert_array_equal(_scaled(seq, 1), np.full((5, 4), 3, dtype=np.float32))
    assert read_config(seq)["channels"]["scaled"]["recipe"] == _recipe_key(_Scale(3))


def test_default_still_raises_on_existing(seq):
    TartanKittiDataset.run_preprocess(_Scale(2), seq)
    with pytest.raises(FileExistsError):
        TartanKittiDataset.run_preprocess(_Scale(2), seq)  # no reuse, no overwrite


class _Private(_Scale):
    """Its parameter is private, and get_config() is how it is rebuilt."""

    def __init__(self, factor: float) -> None:
        self._factor = factor

    def get_config(self) -> dict:
        return {"factor": self._factor}


def test_recipe_uses_get_config_when_there_is_one():
    """Review 2026-12-09: a private parameter did not enter the recipe, so
    reuse=True kept an output computed with another value."""
    assert _recipe_key(_Private(2)) != _recipe_key(_Private(3))
    assert _recipe_key(_Private(2)) == _recipe_key(_Private(2))


_RECIPE_SCRIPT = """
import json
from apairo.core.preprocessor import FramePreprocessor
from apairo.preprocess.runner import _recipe_key

class P(FramePreprocessor):
    output_key = "out"
    input_keys = ["a"]
    timestamps_from = "a"

    def get_config(self):
        return {"fn": json.dumps, "names": {"b", "a", "c", "d"}, "bad": object()}

    def __call__(self, s):
        return s.data["a"]

class Q(P):
    def get_config(self):
        return {"fn": json.dumps, "names": {"b", "a", "c", "d"}}

print(_recipe_key(P()), _recipe_key(Q()))
"""


def test_recipe_key_with_get_config_is_the_same_in_every_process():
    """Review 2026-12-09, relecture 0.11.1: a function or a set in get_config()
    went through str(), so every process hashed it differently."""
    import subprocess
    import sys

    def run(seed):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, "-c", _RECIPE_SCRIPT],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.split()

    a, b = run("1"), run("2")
    assert a == b
