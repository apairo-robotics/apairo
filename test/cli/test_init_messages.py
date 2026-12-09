"""Friction F-23 / F-24, cas concrets 2026-12-09: `apairo init` messages."""

from __future__ import annotations

import os
import stat

import numpy as np
import pytest

from apairo.cli import main


def _run(argv) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return exc.value.code


@pytest.fixture
def seq(tmp_path):
    seq = tmp_path / "seq"
    (seq / "imu").mkdir(parents=True)
    np.save(seq / "imu" / "imu.npy", np.zeros((5, 3)))
    np.savetxt(seq / "imu" / "timestamps.txt", np.arange(5) * 0.1)
    return seq


def test_init_rerun_is_up_to_date(seq, capsys):
    """Friction F-24, cas concrets 2026-12-09."""
    assert _run(["init", str(seq)]) == 0
    capsys.readouterr()
    assert _run(["init", str(seq)]) == 0
    assert "already up to date" in capsys.readouterr().out


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a permission-enforcing filesystem",
)
def test_init_read_only_is_one_line(seq, capsys):
    """Friction F-23, cas concrets 2026-12-09."""
    os.chmod(seq, stat.S_IRUSR | stat.S_IXUSR)
    try:
        assert _run(["init", str(seq)]) == 1
    finally:
        os.chmod(seq, stat.S_IRWXU)
    err = capsys.readouterr().err
    assert err.startswith("init failed: cannot write") and len(err.splitlines()) == 1
