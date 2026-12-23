"""Tables as published: a text column beside numeric ones, a comma ending every
row, and lines no recorder meant to write (the AMEDS telemetry and NCLT
odometry tables)."""

import contextlib
import io
import json
import warnings

import numpy as np
import pytest

from apairo import RawDataset
from apairo.cli import main
from apairo.loader import CSVLoader
from apairo.loader.csv_loader import looks_like_table, scan_table

TEXT = (
    "Source timestamp [unix_s],Rover ID [-],X [m],Y [m]\n"
    '100.0,"rov1",1,2\n'
    '100.1,"rov1",3,4\n'
)
TRAILING = "t,x,y\n1,2,3,\n2,4,5,\n"
# The first lines of NCLT's odometry, then one holding uninitialised memory.
SUBNORMAL = "1,0.5,0.25\n2,6.9093247356509e-310,6.16593926009876e-321\n3,0.5,0.25\n"


def _table(tmp_path, text, name="T.csv"):
    d = tmp_path / "seq"
    d.mkdir(exist_ok=True)
    (d / name).write_bytes(text.encode("utf-8") if isinstance(text, str) else text)
    return d


def _declared(tmp_path, text, key="t"):
    seq = _table(tmp_path, text)
    decl = tmp_path / "decl.yaml"
    decl.write_text(
        "version: 1\nchannels:\n  t: {loader: csv, directory: '.', "
        f"array_file: T.csv, key: {{column: {key}}}}}\n",
        encoding="utf-8",
    )
    return seq, decl


def _cli(*argv):
    out = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = main([str(a) for a in argv]) or 0
        except SystemExit as exc:
            code = exc.code or 0
    return code, out.getvalue()


# ─────────────────────────────── text columns ───────────────────────────────


def test_a_text_column_is_set_aside_and_named(tmp_path):
    d = _table(tmp_path, TEXT)
    with pytest.warns(UserWarning, match="Rover ID"):
        loader = CSVLoader(d, key_column="Source timestamp")
    assert loader.columns == ["X", "Y"]
    assert loader.ignored_columns == ["Rover ID"]
    np.testing.assert_array_equal(loader.array, [[1, 2], [3, 4]])
    scan = scan_table(d, key_column="Source timestamp")
    assert (scan.rows, scan.width, scan.columns) == (2, 2, ["X", "Y"])


def test_asking_for_a_text_column_is_refused(tmp_path):
    with pytest.raises(ValueError, match="'Rover ID' holds text"):
        CSVLoader(_table(tmp_path, TEXT), fields=["Rover ID"])


@pytest.mark.parametrize("junk", ["oops", "", "\x00\x00"])
def test_a_column_that_is_only_sometimes_text_is_an_error_at_its_line(tmp_path, junk):
    d = _table(tmp_path, f"t,x\n1,2\n\n2,{junk}\n3,4\n")
    with pytest.raises(ValueError, match=r"T\.csv:4: non-numeric"):
        CSVLoader(d)


def test_a_bad_first_row_does_not_drop_its_column(tmp_path):
    d = _table(tmp_path, "t,x\n1,oops\n2,3\n")
    with pytest.raises(ValueError, match=r"T\.csv:2: non-numeric"):
        CSVLoader(d)


def test_a_headerless_row_with_text_is_not_eaten_as_a_header(tmp_path):
    d = _table(tmp_path, '1,"rov1",2\n2,"rov1",3\n3,"rov1",4\n')
    with pytest.raises(ValueError, match="header row"):
        CSVLoader(d)


def test_a_bad_key_cell_is_reported_at_its_line(tmp_path):
    seq, decl = _declared(tmp_path, "t,x\n1,2\nzz,3\n")
    with pytest.raises(ValueError, match=r"T\.csv:3: non-numeric key"):
        RawDataset(seq, declare=str(decl))


def test_undecodable_bytes_are_reported_at_their_line(tmp_path):
    d = _table(tmp_path, b"t,x\n1,2\n2,\xff\xfe\n")
    with pytest.raises(ValueError, match=r"T\.csv:3: not UTF-8"):
        CSVLoader(d)


@pytest.mark.parametrize(
    "text, table",
    [
        (TEXT, True),
        # an index of image files (EuRoC's cam0/data.csv) stays no table
        ("#timestamp [ns],filename\n1,1.png\n2,2.png\n", False),
        # nor a list pairing two stamps with two files
        ("1 rgb/1.png 1 depth/1.png\n2 rgb/2.png 2 depth/2.png\n", False),
        (TRAILING, True),
    ],
)
def test_detection(tmp_path, text, table):
    assert looks_like_table(_table(tmp_path, text) / "T.csv") is table


# ────────────────────────────── trailing commas ─────────────────────────────


@pytest.mark.parametrize(
    "text, names",
    [
        (TRAILING, ["t", "x", "y"]),
        ("t,x,y,\n1,2,3,\n2,4,5,\n", ["t", "x", "y"]),
        ("t,x,y,\n1,2,3\n2,4,5\n", ["t", "x", "y"]),
        ("1,2,3,\n2,4,5,\n", None),
    ],
)
def test_a_trailing_comma_adds_no_column(tmp_path, text, names):
    d = _table(tmp_path, text)
    loader = CSVLoader(d)
    assert loader.columns == names
    np.testing.assert_array_equal(loader.array, [[1, 2, 3], [2, 4, 5]])
    scan = scan_table(d)
    assert (scan.rows, scan.width, scan.columns) == (2, 3, names)


@pytest.mark.parametrize(
    "text, line",
    [
        ("t,x,y\n1,2,3,\n2,4,\n", 3),  # a truncated row is not a short one
        ("t,x,y\n1,2,3,\n2,4,,\n", 3),
        ("t,x,y\n1,2,\n2,4,5\n", 2),  # a named last column that is empty
    ],
)
def test_a_missing_value_is_never_taken_for_a_trailing_comma(tmp_path, text, line):
    with pytest.raises(ValueError, match=rf"T\.csv:{line}: "):
        CSVLoader(_table(tmp_path, text))


# ──────────────────────────── uninitialised memory ──────────────────────────


def test_subnormal_values_are_reported_and_read_as_written(tmp_path):
    with pytest.warns(UserWarning, match=r"T\.csv:2: .*subnormal"):
        loader = CSVLoader(_table(tmp_path, SUBNORMAL), key_column=0)
    assert loader.array[1, 0] == 6.9093247356509e-310


def test_ordinary_zeros_nans_and_small_values_are_silent(tmp_path):
    d = _table(tmp_path, "1,0,nan\n2,1e-300,-nan\n3,-0.0,inf\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CSVLoader(d, key_column=0)


# ─────────────────────── status, check, declare, loading ────────────────────


@pytest.mark.parametrize("text", [TEXT.replace("Source timestamp", "t"), TRAILING])
def test_status_check_declare_and_loading_agree(tmp_path, text):
    seq, decl = _declared(tmp_path, text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = RawDataset(seq, declare=str(decl))
    assert len(ds) == 2 and ds[0].data["t"].shape == (2,)

    code, out = _cli("status", seq, "--declare", decl)
    assert "(2) float64" in out and "refuses" not in out, out
    code, out = _cli("check", seq, "--declare", decl)
    assert code == 0, out

    code, out = _cli("declare", seq)
    assert code == 0, out
    scaffold = (seq / "apairo.yaml").read_text(encoding="utf-8")
    assert "column: " in scaffold
    assert ("Rover ID" in scaffold) is ("Rover ID" in text), scaffold
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert len(RawDataset(seq)) == 2


def test_status_and_check_report_a_malformed_table_without_a_frame_count(tmp_path):
    seq, decl = _declared(tmp_path, "t,x\n1,2\n2\n")
    for k in range(3):
        (seq / f"notes{k}.xml").write_text("<x/>")
    code, out = _cli("status", seq, "--declare", decl)
    assert "T.csv:3" in out, out
    row = next(ln for ln in out.splitlines() if ln.startswith("t "))
    assert row.split()[3] == "-", out  # not the number of files beside it
    code, out = _cli("check", seq, "--declare", decl)
    assert code == 1 and "T.csv:3" in out, out


def test_check_warns_of_subnormal_lines_and_passes(tmp_path):
    # The table reads as written: something to look at, not a refusal.
    seq, decl = _declared(tmp_path, "t,x,y\n" + SUBNORMAL)
    code, out = _cli("check", seq, "--declare", decl)
    assert code == 0 and "T.csv:3" in out and "subnormal" in out, out
    code, out = _cli("check", seq, "--declare", decl, "--json")
    report = json.loads(out)
    assert code == 0 and report["ok"] and report["issues"] == []
    assert len(report["warnings"]) == 1 and "T.csv:3" in report["warnings"][0]


def test_status_lists_subnormal_lines_apart_from_the_issues(tmp_path):
    seq, decl = _declared(tmp_path, "t,x,y\n" + SUBNORMAL)
    _, out = _cli("status", seq, "--declare", decl, "--json")
    status = json.loads(out)
    assert status["issues"] == [] and "T.csv:3" in status["warnings"][0]
    _, out = _cli("status", seq, "--declare", decl)
    assert "T.csv:3" in out and "issues      none" in out, out


def test_the_warnings_of_a_root_name_their_sequence(tmp_path):
    for name in ("s1", "s2"):
        (tmp_path / name).mkdir()
        _declared(tmp_path / name, "t,x,y\n" + SUBNORMAL)
    root = tmp_path / "root"
    root.mkdir()
    for name in ("s1", "s2"):
        next(d for d in (tmp_path / name).iterdir() if d.is_dir()).rename(root / name)
    decl = next(f for f in (tmp_path / "s1").iterdir() if f.is_file())
    code, out = _cli("check", root, "--declare", decl)
    assert code == 0 and "s1: " in out and "s2: " in out, out
