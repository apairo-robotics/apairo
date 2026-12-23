"""Friction F-13, cas concrets 2026-12-09: `status` and `check` on a table that
loading refuses, before and after `apairo init`."""

from __future__ import annotations

import pytest

from apairo.cli import main


def _run(argv) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return exc.value.code


@pytest.fixture
def seq(tmp_path):
    seq = tmp_path / "seq"
    seq.mkdir()
    # a word in one cell of a numeric column, past the rows detection reads
    rows = "".join(f"{100 + i},{i}.0,{i}.5\n" for i in range(25))
    (seq / "Pose.csv").write_text("t,x,y\n" + rows + "125,oops,0.5\n")
    decl = tmp_path / "decl.yaml"
    decl.write_text(
        "version: 1\nchannels:\n  pose: {loader: csv, directory: '.', "
        "array_file: Pose.csv, key: {column: t, units: [s]}}\n"
    )
    return seq, decl


def test_check_before_init_reports_the_refusal(seq, capsys):
    """Friction F-13, cas concrets 2026-12-09."""
    path, decl = seq
    assert _run(["check", str(path), "--declare", str(decl)]) == 1
    assert "loading refuses" in capsys.readouterr().out
    assert not (path / ".apairo").exists()  # check still writes nothing


def test_status_reports_the_refusal(seq, capsys):
    """Friction F-13, cas concrets 2026-12-09."""
    path, decl = seq
    assert _run(["status", str(path), "--declare", str(decl)]) == 0
    out = capsys.readouterr().out
    assert "issues      none" not in out
    assert "loading refuses" in out


def test_status_lists_an_aliased_channel_once(tmp_path, capsys):
    """Friction F-25, cas concrets 2026-12-09."""
    import numpy as np

    seq = tmp_path / "seq"
    (seq / "imu_raw").mkdir(parents=True)
    np.save(seq / "imu_raw" / "imu.npy", np.zeros((5, 3)))
    np.savetxt(seq / "imu_raw" / "timestamps.txt", np.arange(5) * 0.1)
    decl = tmp_path / "decl.yaml"
    decl.write_text("version: 1\nchannels:\n  imu_raw: {loader: npy, alias: imu}\n")
    assert _run(["status", str(seq), "--declare", str(decl)]) == 0
    out = capsys.readouterr().out
    assert "imu_raw" in out and "untracked" not in out
