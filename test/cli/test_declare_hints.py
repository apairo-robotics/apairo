"""Friction F-04 / F-30 / F-12, cas concrets 2026-12-09: `apairo declare` hints."""

from __future__ import annotations

import numpy as np
import pytest

from apairo.cli import main


def _run(argv) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return exc.value.code


def _scan_dir(tmp_path, stems):
    ch = tmp_path / "seq" / "lidar"
    ch.mkdir(parents=True)
    for s in stems:
        np.zeros((2, 4), np.float32).tofile(ch / f"{s}.bin")
    return ch.parent


def _declared(seq, capsys):
    assert _run(["declare", str(seq), "-o", "-"]) == 0
    return capsys.readouterr().out


def test_declare_zero_padded_counter_is_not_an_epoch(tmp_path, capsys):
    """Friction F-04, cas concrets 2026-12-09."""
    seq = _scan_dir(tmp_path, [f"{i:010d}" for i in range(5)])
    out = _declared(seq, capsys)
    assert not [ln for ln in out.splitlines() if ln.strip().startswith("key:")]


def test_declare_real_epoch_stays_active(tmp_path, capsys):
    """Friction F-04, cas concrets 2026-12-09."""
    seq = _scan_dir(tmp_path, [1657025579 + 3 * i for i in range(5)])
    out = _declared(seq, capsys)
    assert "    key:" in out


def test_declare_csv_clock_column_of_rostopic_echo(tmp_path, capsys):
    """Friction F-12, cas concrets 2026-12-09."""
    seq = tmp_path / "seq"
    seq.mkdir()
    rows = "".join(
        f"{1609060363469641381 + i * 50_000_000},{i},0.5\n" for i in range(5)
    )
    (seq / "gt.csv").write_text("%time,field.header.seq,field.x\n" + rows)
    out = _declared(seq, capsys)
    assert "    key: {column: '%time', units: [ns]}" in out


def test_declare_names_a_format_whose_hints_raise(tmp_path, capsys, monkeypatch):
    """Friction F-30, cas concrets 2026-12-09."""
    from apairo.core.formats import get_format

    fmt = get_format("bin")
    monkeypatch.setattr(
        type(fmt), "declare_hints", lambda self, d, m: 1 / 0, raising=True
    )
    seq = _scan_dir(tmp_path, [f"{i:06d}" for i in range(3)])
    assert _run(["declare", str(seq), "-o", "-"]) == 0
    err = capsys.readouterr().err
    assert "format 'bin'" in err and "ZeroDivisionError" in err
