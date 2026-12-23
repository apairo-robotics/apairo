"""``status`` and ``check`` count the frames loading reads: a suffixed variant
(``0_intensity.npy``) is not a frame of the base channel a regex enumerates."""

import numpy as np
import pytest
import yaml

import apairo
from apairo.cli import main


def _sequence(path, spec, timestamps):
    directory = path / "x"
    directory.mkdir(parents=True)
    for i in range(3):
        np.save(directory / f"{i}.npy", np.zeros(3))
        np.save(directory / f"{i}_intensity.npy", np.zeros(3))
    if timestamps:
        np.savetxt(directory / "timestamps.txt", np.arange(3.0))
    # Registered as a scan does before anything is declared.
    apairo.RawDataset.init(path)
    (path / "apairo.yaml").write_text(
        yaml.safe_dump({"version": 1, "channels": {"x": {spec: {"name": r"(\d+)"}}}})
    )
    return path


def _run(*argv):
    with pytest.raises(SystemExit):
        main([*argv])


def _frames(out, channel):
    row = next(line for line in out.splitlines() if line.split()[:1] == [channel])
    return int(row.split()[3])


@pytest.mark.parametrize(
    "spec, timestamps", [("key", False), ("order", True), ("key", True)]
)
def test_variants_are_not_counted_in_the_base_channel(
    tmp_path, capsys, spec, timestamps
):
    seq = _sequence(tmp_path / "seq", spec, timestamps)
    assert len(apairo.RawDataset(seq, keys=["x"])) == 3

    _run("status", str(seq))
    out = capsys.readouterr().out
    assert _frames(out, "x") == 3
    assert _frames(out, "x_intensity") == 3

    _run("check", str(seq))
    assert "frame(s) but" not in capsys.readouterr().out
