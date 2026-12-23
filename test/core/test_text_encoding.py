"""The text files apairo reads are UTF-8 whatever the system's own encoding,
which on Windows is a legacy code page."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

_READ = """
import sys
from apairo import RawDataset
from apairo.cli import main
root = sys.argv[1]
ds = RawDataset(root)
assert ascii(ds.keys) == ascii(["cam\\u00e9ra"]), ascii(ds.keys)
assert ascii(ds.sequences[0].timestamps["cam\\u00e9ra"].tolist()) == "[1.0, 2.0]"
main(["check", root])
"""


def test_an_accent_in_a_declaration_reads_the_same_everywhere(tmp_path):
    seq = tmp_path / "root" / "seq"
    (seq / "cam").mkdir(parents=True)
    np.save(seq / "cam" / "cam.npy", np.zeros((2, 3)))
    (seq / "cam" / "stamps.txt").write_text("# horodatages é\n1\n2\n", "utf-8")
    (seq / "apairo.yaml").write_text(
        "version: 1\nchannels:\n"
        "  cam: {loader: npy, alias: caméra, key: {file: stamps.txt, units: [s]}}\n",
        "utf-8",
    )
    (tmp_path / "root" / ".apairo").mkdir()
    (tmp_path / "root" / ".apairo" / "dataset.yaml").write_text(
        "version: 1\nname: été\nsequences: [seq]\n", "utf-8"
    )
    env = {
        **os.environ,
        "LC_ALL": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    done = subprocess.run(
        [sys.executable, "-c", _READ, str(tmp_path / "root")],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
