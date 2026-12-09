"""Friction F-01, cas concrets 2026-12-09: `check` reads declared channels."""

from __future__ import annotations

import numpy as np
import pytest

from apairo import ChannelWriter
from apairo.cli import main


def _run(argv) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return exc.value.code


def _seq(tmp_path, decl_text):
    seq = tmp_path / "seq"
    d = seq / "imu_raw"
    d.mkdir(parents=True)
    for i in range(3):
        np.save(d / f"{i:06d}.npy", np.zeros(3))
    np.savetxt(d / "timestamps.txt", [0.0, 0.1, 0.2])
    decl = tmp_path / "decl.yaml"
    decl.write_text(decl_text)
    return seq, decl


def _derive(seq, decl, source, sources=None):
    from apairo import RawDataset

    ds = RawDataset(seq, declare=str(decl))
    with ChannelWriter(
        seq,
        "imu_norm",
        loader="npys",
        timestamps_from=source,
        sources=sources or [source],
    ) as w:
        for i, t in enumerate(ds.timestamps[source]):
            w.add(np.zeros(1), stem=f"{i:06d}", timestamp=float(t))


def test_check_accepts_alias_source(tmp_path, capsys):
    """Friction F-01, cas concrets 2026-12-09."""
    seq, decl = _seq(
        tmp_path, "version: 1\nchannels:\n  imu_raw: {loader: npys, alias: imu}\n"
    )
    _derive(seq, decl, "imu")
    assert _run(["check", str(seq), "--declare", str(decl)]) == 0, capsys.readouterr()


def test_check_accepts_declared_only_source(tmp_path, capsys):
    """Friction F-01, cas concrets 2026-12-09."""
    seq, decl = _seq(tmp_path, "version: 1\nchannels:\n  imu_raw: {loader: npys}\n")
    _derive(seq, decl, "imu_raw")
    assert _run(["check", str(seq), "--declare", str(decl)]) == 0, capsys.readouterr()


def test_check_still_flags_unknown_source(tmp_path, capsys):
    """Friction F-01, cas concrets 2026-12-09."""
    seq, decl = _seq(tmp_path, "version: 1\nchannels:\n  imu_raw: {loader: npys}\n")
    _derive(seq, decl, "imu_raw", sources=["ghost"])
    assert _run(["check", str(seq), "--declare", str(decl)]) == 1


def test_key_reading_timestamps_txt_is_not_an_override(tmp_path, capsys):
    """Friction F-01, cas concrets 2026-12-09."""
    seq, decl = _seq(
        tmp_path,
        "version: 1\nchannels:\n  imu_raw: {loader: npys, key: {file: timestamps.txt}}\n",
    )
    assert _run(["check", str(seq), "--declare", str(decl)]) == 0, capsys.readouterr()


def test_check_flags_root_declaration_channel_found_nowhere(tmp_path, capsys):
    """Friction F-27, cas concrets 2026-12-09."""
    root = tmp_path / "mission"
    for name in ("a", "b"):
        d = root / name / "imu"
        d.mkdir(parents=True)
        np.save(d / "imu.npy", np.zeros((3, 3)))
        np.savetxt(d / "timestamps.txt", [0.0, 0.1, 0.2])
    (root / "apairo.yaml").write_text(
        "version: 1\nchannels:\n  gps: {loader: npy, directory: data/gps}\n"
    )
    assert _run(["check", str(root)]) == 1
    assert "declared at the root" in capsys.readouterr().out
