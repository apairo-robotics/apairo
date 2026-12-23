"""Filename and sidecar keys: units and exact nanosecond conversion."""

from __future__ import annotations

import numpy as np
import pytest

from apairo import RawDataset
from apairo.core.keys import parse_column_key, parse_filename_key

EPOCHS = [1403636579758555392 + 1000 * i for i in range(50)]


def test_key_file_applies_its_units(tmp_path):
    """Review 2026-12-09: `key: {file, units: [ns]}` folds the sidecar to
    seconds instead of ignoring `units`."""
    (tmp_path / "stamps_ns.txt").write_text("\n".join(str(e) for e in EPOCHS) + "\n")
    keys = parse_filename_key(
        [], {"file": "stamps_ns.txt", "units": ["ns"]}, directory=tmp_path
    )
    assert list(keys) == [e / 1e9 for e in EPOCHS]
    plain = parse_filename_key([], {"file": "stamps_ns.txt"}, directory=tmp_path)
    assert plain[0] == float(EPOCHS[0])


def test_an_integer_ns_key_equals_ns_over_1e9():
    """The value apairo_ros, numpy and pandas users write: a tolerance-0 match
    pairs them. ``ns * 1e-9`` and ``ns / 10**9`` are both an ulp away at times."""
    want = np.array(EPOCHS) / 1e9
    names = [f"{e}.npy" for e in EPOCHS]
    got = parse_filename_key(names, {"name": r"(\d+)", "units": ["ns"]})
    assert np.array_equal(got, want)
    col = parse_column_key([str(e) for e in EPOCHS], {"column": 0, "units": ["ns"]})
    assert np.array_equal(col, want)
    scaled = parse_column_key([str(e) for e in EPOCHS], {"column": 0, "scale": [1e-9]})
    assert np.array_equal(scaled, want)


@pytest.mark.parametrize("unit, per_second", [("ns", 10**9), ("us", 10**6)])
@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_every_form_of_clock_gives_one_instant_one_value(
    tmp_path, unit, per_second, dtype
):
    """An instant named in a filename, held in an HDF5 array, a table, a sidecar
    or a timestamps.txt is one float: `previous` does not take the row before."""
    h5py = pytest.importorskip("h5py")
    stamps = 315969904460072000 // (10**9 // per_second) + np.arange(200) * (
        per_second // 10
    )
    seq = tmp_path / "seq"
    for name in ("scan", "side", "ros"):
        (seq / name).mkdir(parents=True)
    for i, t in enumerate(stamps):
        np.save(seq / "scan" / f"{t}.npy", np.full(1, i))
    np.save(seq / "side" / "side.npy", np.arange(200))
    (seq / "side" / "stamps").write_text("\n".join(map(str, stamps)))
    np.save(seq / "ros" / "ros.npy", np.arange(200))
    np.savetxt(seq / "ros" / "timestamps.txt", stamps / float(per_second))
    with h5py.File(seq / "log.h5", "w") as f:
        f["x"], f["t"] = np.arange(200), stamps.astype(dtype)
    (seq / "table.csv").write_text(
        "t,v\n" + "".join(f"{t},{i}\n" for i, t in enumerate(stamps))
    )
    (seq / "apairo.yaml").write_text(f"""version: 1
channels:
  scan: {{loader: npys, key: {{name: '(\\d+)$', units: [{unit}]}}}}
  side: {{loader: npy, key: {{file: stamps, units: [{unit}]}}}}
  x: {{loader: hdf5, directory: '.', array_file: log.h5, array: /x, key: {{array: /t, units: [{unit}]}}}}
  tab: {{loader: csv, directory: '.', array_file: table.csv, key: {{column: t, units: [{unit}]}}}}
""")
    ds = RawDataset(seq, keys=["scan", "side", "x", "tab", "ros"])
    for name in ("side", "x", "tab", "ros"):
        assert np.array_equal(ds.timestamps[name], ds.timestamps["scan"]), name
    view = ds.synchronize(reference="scan", method="previous")
    assert len(view) == 200
    assert [int(np.ravel(view[i].data["x"])[0]) for i in range(200)] == list(range(200))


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
