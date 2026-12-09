"""Filename and sidecar keys: units and exact nanosecond conversion."""

from __future__ import annotations

import numpy as np
import pytest

from apairo.core.keys import parse_column_key, parse_filename_key

EPOCHS = [1403636579758555392 + 1000 * i for i in range(50)]


def test_key_file_applies_its_units(tmp_path):
    """Review 2026-12-09: `key: {file, units: [ns]}` folds the sidecar to
    seconds instead of ignoring `units`."""
    (tmp_path / "stamps_ns.txt").write_text("\n".join(str(e) for e in EPOCHS) + "\n")
    keys = parse_filename_key(
        [], {"file": "stamps_ns.txt", "units": ["ns"]}, directory=tmp_path
    )
    assert list(keys) == [e / 10**9 for e in EPOCHS]
    plain = parse_filename_key([], {"file": "stamps_ns.txt"}, directory=tmp_path)
    assert plain[0] == float(EPOCHS[0])


def test_integer_ns_key_is_rounded_once():
    """Review 2026-12-09: a nanosecond key equals int / 10**9, the value a
    clock written as ns / 1e9 holds, so a tolerance-0 match pairs them."""
    want = np.array([e / 10**9 for e in EPOCHS])
    names = [f"{e}.npy" for e in EPOCHS]
    got = parse_filename_key(names, {"name": r"(\d+)", "units": ["ns"]})
    assert np.array_equal(got, want)
    col = parse_column_key([str(e) for e in EPOCHS], {"column": 0, "units": ["ns"]})
    assert np.array_equal(col, want)


def test_epoch_unit_follows_its_docstring_widths():
    """Review 2026-12-09: 19 digits are ns, 16 us, 13 ms, 10 s; a 9-digit
    counter is not an epoch."""
    from apairo.core.keys import epoch_unit

    assert epoch_unit("1" * 19)[1] == "ns"
    assert epoch_unit("1" * 16)[1] == "us"
    assert epoch_unit("1" * 13)[1] == "ms"
    assert epoch_unit("1" * 10)[1] == "s"
    assert epoch_unit("123456789")[1] is None
    assert epoch_unit(123456789.5)[1] is None


def test_column_key_warns_when_ns_instants_collapse_in_float64():
    """Friction F-47, cas concrets 2026-12-09."""
    base = 315_969_904_357_428_273
    tokens = [str(base), str(base + 1), str(base + 5_000_000)]
    with pytest.warns(UserWarning, match="equal or out of order"):
        parse_column_key(tokens, {"column": 0, "units": ["ns"]}, label="poses")
