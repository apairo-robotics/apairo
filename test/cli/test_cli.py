"""Tests for the ``apairo`` CLI (init + status)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import apairo
from apairo.cli import main
from apairo.core.config import config_exists, read_config


def _make_seq(seq_dir, n_lidar):
    """A sequence with a per-frame ``lidar`` (npys) and a buffered ``imu`` (npy)."""
    (seq_dir / "lidar").mkdir(parents=True)
    for i in range(n_lidar):
        np.save(seq_dir / "lidar" / f"{i:06d}.npy", np.random.rand(4, 3))
    np.savetxt(seq_dir / "lidar" / "timestamps.txt", np.linspace(0, 1, n_lidar))
    (seq_dir / "imu").mkdir()
    np.save(seq_dir / "imu" / "imu.npy", np.random.rand(n_lidar + 2, 6))
    np.savetxt(seq_dir / "imu" / "timestamps.txt", np.linspace(0, 1, n_lidar + 2))


@pytest.fixture
def raw_root(tmp_path):
    root = tmp_path / "my_root"
    _make_seq(root / "seq_a", 3)  # 3 lidar + 5 imu = 8 events
    _make_seq(root / "seq_b", 2)  # 2 lidar + 4 imu = 6 events
    return root


def _run(argv) -> int:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return exc.value.code


# ── init ─────────────────────────────────────────────────────────────────────


def test_init_root_writes_sidecars(raw_root):
    assert _run(["init", str(raw_root), "--name", "ds"]) == 0
    assert (raw_root / ".apairo" / "dataset.yaml").is_file()
    for s in ("seq_a", "seq_b"):
        assert config_exists(raw_root / s)
        ch = read_config(raw_root / s)["channels"]
        assert ch["lidar"]["loader"] == "npys"
        assert ch["imu"]["loader"] == "npy"


def test_init_single_sequence(tmp_path):
    seq = tmp_path / "seq"
    _make_seq(seq, 3)
    assert _run(["init", str(seq)]) == 0
    assert config_exists(seq)
    assert not (seq / ".apairo" / "dataset.yaml").exists()  # sequence, not root


def test_init_is_idempotent(raw_root):
    assert _run(["init", str(raw_root)]) == 0
    assert _run(["init", str(raw_root)]) == 0  # second run must not error


def test_init_default_merge_picks_up_new_channel(raw_root):
    _run(["init", str(raw_root)])
    extra = raw_root / "seq_a" / "extra"
    extra.mkdir()
    np.save(extra / "extra.npy", np.random.rand(3, 2))
    np.savetxt(extra / "timestamps.txt", np.linspace(0, 1, 3))
    _run(["init", str(raw_root)])  # default = merge
    assert "extra" in read_config(raw_root / "seq_a")["channels"]


def test_init_not_a_directory(tmp_path):
    assert _run(["init", str(tmp_path / "missing")]) == 2


# ── status ───────────────────────────────────────────────────────────────────


def test_status_before_init_lists_untracked(raw_root, capsys):
    code = _run(["status", str(raw_root)])
    out = capsys.readouterr().out
    assert code == 0
    assert "untracked" in out
    assert "seq_a/lidar" in out


def test_status_after_init_json(raw_root, capsys):
    _run(["init", str(raw_root), "--name", "ds"])
    capsys.readouterr()  # discard init output
    _run(["status", str(raw_root), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["name"] == "ds"
    assert data["kind"] == "root"
    assert data["sequences"] == ["seq_a", "seq_b"]
    assert data["raw"] == {"lidar": "npys", "imu": "npy"}
    assert data["events"] == 14  # (3+5) + (2+4)
    assert data["untracked"] == []
    assert data["issues"] == []


def test_status_single_sequence_json(raw_root, capsys):
    _run(["init", str(raw_root)])
    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a"), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["kind"] == "sequence"
    assert data["events"] == 8


def test_status_homogeneous_root_has_no_exceptional(raw_root, capsys):
    _run(["init", str(raw_root)])
    capsys.readouterr()
    _run(["status", str(raw_root), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert sorted(data["common"]) == ["imu", "lidar"]  # both in every sequence
    assert data["exceptional"] == {}
    assert data["missing"] == {"seq_a": [], "seq_b": []}


def _add_channel(seq_dir, name, n):
    (seq_dir / name).mkdir()
    for i in range(n):
        np.save(seq_dir / name / f"{i:06d}.npy", np.random.rand(2))
    np.savetxt(seq_dir / name / "timestamps.txt", np.linspace(0, 1, n))


def test_status_heterogeneous_root_reports_coverage(raw_root, capsys):
    # Only seq_a carries an extra `trav` channel -- the eval-labels scenario.
    _add_channel(raw_root / "seq_a", "trav", 3)
    _run(["init", str(raw_root)])
    capsys.readouterr()
    _run(["status", str(raw_root), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert sorted(data["common"]) == ["imu", "lidar"]  # in every sequence
    assert "trav" not in data["common"]
    assert data["exceptional"]["trav"] == {
        "kind": "raw",
        "loader": "npys",
        "seqs": ["seq_a"],
        "coverage": "1/2",
    }
    assert data["missing"] == {"seq_a": [], "seq_b": ["trav"]}


def test_status_missing_flag_text(raw_root, capsys):
    _add_channel(raw_root / "seq_a", "trav", 3)
    _run(["init", str(raw_root)])
    capsys.readouterr()
    _run(["status", str(raw_root), "--missing"])
    out = capsys.readouterr().out
    assert "exceptional" in out and "trav (npys)" in out and "1/2" in out
    assert "missing" in out and "seq_b" in out


def test_status_not_a_dataset(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _run(["status", str(empty)]) == 1


# ── check ─────────────────────────────────────────────────────────────────────


def test_check_clean_root(raw_root, capsys):
    _run(["init", str(raw_root)])
    capsys.readouterr()
    rc = _run(["check", str(raw_root), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert data == {"ok": True, "issues": [], "warnings": []}


def test_check_not_a_dataset(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _run(["check", str(empty)]) == 1


def test_check_needs_no_init(raw_root, capsys):
    """A directory loading opens as it lies passes check before any `init`,
    and check writes nothing into it."""
    rc = _run(["check", str(raw_root), "--json"])
    assert json.loads(capsys.readouterr().out) == {
        "ok": True,
        "issues": [],
        "warnings": [],
    }
    assert rc == 0
    assert not any(config_exists(raw_root / s) for s in ("seq_a", "seq_b"))


def test_check_before_init_reports_what_loading_refuses(raw_root, capsys):
    """Without .apairo, check reads the channels loading would detect: a clock
    that does not fit its frames is reported, as loading refuses it."""
    from apairo import RawDataset

    np.savetxt(raw_root / "seq_a" / "lidar" / "timestamps.txt", [0.0, 0.5])
    rc = _run(["check", str(raw_root), "--json"])
    issues = json.loads(capsys.readouterr().out)["issues"]
    assert rc == 1
    assert len(issues) == 1 and "seq_a: channel 'lidar'" in issues[0]
    with pytest.raises(ValueError, match="lidar"):
        RawDataset(raw_root / "seq_a")


def test_check_declare_needs_no_init(tmp_path, capsys):
    """The KUKA guide's folder: tables with no clock of their own pass check
    through the shipped declaration, uninitialized, and fail without it."""
    import shutil
    from pathlib import Path

    logs = tmp_path / "kuka_logs"
    shutil.copytree(Path(__file__).parents[1] / "assets" / "mini_kuka_ft_imu", logs)
    assert _run(["check", str(logs), "--declare", "kuka_ft_imu"]) == 0
    assert "OK" in capsys.readouterr().out
    assert _run(["check", str(logs)]) == 1
    assert "no clock" in capsys.readouterr().out
    assert not config_exists(logs)


def test_check_reports_bad_calibration(raw_root, capsys):
    _run(["init", str(raw_root)])
    (raw_root / "seq_a" / ".apairo" / "calibration.yaml").write_text(
        "version: 1\n"
        "transforms:\n"
        "  a_to_b:\n"
        "    parent: a\n"
        "    child: b\n"
        "    matrix: [1, 2, 3]\n"
    )
    capsys.readouterr()
    rc = _run(["check", str(raw_root), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert any("not 4x4" in i for i in data["issues"])


# ── profiled datasets (init --as <Class>) ─────────────────────────────────────


@pytest.fixture
def rellis_root(tmp_path):
    """A RELLIS-3D layout: <root>/Rellis-3D/<seq>/os1_cloud_node_kitti_bin/*.bin."""
    root = tmp_path / "rellis"
    for seq in ("00000", "00001"):
        d = root / "Rellis-3D" / seq / "os1_cloud_node_kitti_bin"
        d.mkdir(parents=True)
        for i in range(3):
            np.random.rand(40, 4).astype("float32").tofile(d / f"{i:06d}.bin")
    return root


def test_init_profiled_writes_manifest_class(rellis_root):
    import yaml

    assert _run(["init", str(rellis_root), "--as", "Rellis3DDataset"]) == 0
    manifest = yaml.safe_load((rellis_root / ".apairo" / "dataset.yaml").read_text())
    assert manifest["class"] == "Rellis3DDataset"  # identity persisted for status


def test_status_profiled_dispatches_through_profile(rellis_root, capsys):
    _run(["init", str(rellis_root), "--as", "Rellis3DDataset"])
    capsys.readouterr()
    _run(["status", str(rellis_root), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["class"] == "Rellis3DDataset"  # recognized, not generic
    assert data["kind"] == "root"
    assert data["sequences"] == ["00000", "00001"]  # sequences are visible
    assert data["raw"] == {"lidar": "bin"}  # canonical names, real loader
    assert data["events"] == 6  # 2 seqs x 3 frames
    # no generic false-positives ("directory not found", "unknown loader txt_rows");
    # only the genuinely-missing required channel is reported.
    assert data["issues"] == [
        "raw channel 'labels' declared in Rellis3DDataset profile but not found on disk"
    ]


def test_status_profiled_text_header(rellis_root, capsys):
    _run(["init", str(rellis_root), "--as", "Rellis3DDataset"])
    capsys.readouterr()
    _run(["status", str(rellis_root)])
    out = capsys.readouterr().out
    assert "Rellis3DDataset - rellis" in out  # header names the dataset class
    assert "00000, 00001" in out


def test_status_profiled_sequence_by_id(rellis_root, capsys):
    # -s <id> drills into one sequence from the root, resolving canonical names
    # to their nested dirs -- impossible via `status Rellis-3D/00000`.
    _run(["init", str(rellis_root), "--as", "Rellis3DDataset"])
    capsys.readouterr()
    _run(["status", str(rellis_root), "-s", "00000", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["kind"] == "sequence"
    assert data["class"] == "Rellis3DDataset"
    assert data["name"] == "00000"
    assert data["channels"]["lidar"]["loader"] == "bin"
    assert (
        data["channels"]["lidar"]["frames"] == 3
    )  # per-frame census of the resolved dir
    assert data["events"] == 3


def test_status_profiled_sequence_text_header(rellis_root, capsys):
    _run(["init", str(rellis_root), "--as", "Rellis3DDataset"])
    capsys.readouterr()
    _run(["status", str(rellis_root), "-s", "00001"])
    out = capsys.readouterr().out
    assert "Rellis3DDataset - 00001   (sequence)" in out
    assert "lidar" in out and "frames" in out


def test_status_sequence_unknown_id_errors(rellis_root, capsys):
    _run(["init", str(rellis_root), "--as", "Rellis3DDataset"])
    capsys.readouterr()
    assert _run(["status", str(rellis_root), "-s", "99999"]) == 1
    err = capsys.readouterr().err
    assert "not found" in err
    assert "00000" in err and "00001" in err  # available sequences listed


def test_status_generic_sequence_by_id(raw_root, capsys):
    # -s works uniformly on a generic root: resolves <root>/<id>.
    _run(["init", str(raw_root)])
    capsys.readouterr()
    _run(["status", str(raw_root), "-s", "seq_a", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["kind"] == "sequence"
    assert data["name"] == "seq_a"
    assert data["events"] == 8  # same as `status raw_root/seq_a`


# ── ecosystem dispatch (apairo <tool>) ────────────────────────────────────────


class _FakeEntryPoint:
    def __init__(self, fn):
        self._fn = fn

    def load(self):
        return self._fn


def test_dispatches_to_ecosystem_plugin(monkeypatch):
    import apairo.cli as cli

    captured = {}
    monkeypatch.setattr(
        cli,
        "_discover_plugins",
        lambda: {
            "extractor": _FakeEntryPoint(
                lambda argv: captured.setdefault("argv", argv) or 0
            )
        },
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(["extractor", "-i", "bags", "-o", "out"])
    assert captured["argv"] == ["-i", "bags", "-o", "out"]  # rest handed to the plugin
    assert exc.value.code == 0


def test_builtins_win_over_plugins(monkeypatch, raw_root):
    import apairo.cli as cli

    monkeypatch.setattr(
        cli,
        "_discover_plugins",
        lambda: {"extractor": _FakeEntryPoint(lambda argv: 1)},
    )
    # 'init' is a built-in -> handled by apairo, not dispatched as a plugin
    assert _run(["init", str(raw_root)]) == 0


def test_status_sequence_per_channel_json(raw_root, capsys):
    _run(["init", str(raw_root)])
    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a"), "--json"])
    ch = json.loads(capsys.readouterr().out)["channels"]
    assert ch["lidar"]["frames"] == 3
    assert ch["lidar"]["loader"] == "npys"
    assert ch["lidar"]["shape"] == [4, 3]  # per-frame shape (mmap header)
    assert ch["lidar"]["dtype"].startswith("float")
    assert ch["lidar"]["rate_hz"] == pytest.approx(2.0)  # (3-1)/(1-0)
    assert ch["imu"]["frames"] == 5
    assert ch["imu"]["loader"] == "npy"
    assert ch["imu"]["shape"] == [6]  # stacked (5, 6) -> per-frame (6,)
    assert ch["imu"]["rate_hz"] == pytest.approx(4.0)


def test_status_sequence_table_text(raw_root, capsys):
    _run(["init", str(raw_root)])
    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a")])
    out = capsys.readouterr().out
    assert "rate" in out and "shape" in out
    assert "2.0 Hz" in out  # lidar rate
    assert "(4, 3)" in out  # lidar shape


def test_status_span_is_relative_to_earliest(tmp_path, capsys):
    seq = tmp_path / "seq"
    base = 1_779_893_201.0  # epoch-style absolute timestamps
    (seq / "a").mkdir(parents=True)
    np.save(seq / "a" / "a.npy", np.zeros((3, 2)))
    np.savetxt(seq / "a" / "timestamps.txt", base + np.array([0.0, 1.0, 2.0]))
    (seq / "b").mkdir()
    np.save(seq / "b" / "b.npy", np.zeros((3, 2)))
    np.savetxt(seq / "b" / "timestamps.txt", base + np.array([0.5, 1.5, 2.5]))
    _run(["init", str(seq)])
    capsys.readouterr()

    _run(["status", str(seq)])
    out = capsys.readouterr().out
    assert f"start       {base:.2f}s" in out  # absolute reference shown once
    assert "0.00-2.00s" in out  # channel a, relative
    assert "0.50-2.50s" in out  # channel b, relative offset preserved

    _run(["status", str(seq), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["start"] == base
    # JSON keeps absolute spans (ground truth) -- relative is for display only.
    assert data["channels"]["a"]["span"] == [base, base + 2.0]


def test_status_shows_channel_frame(raw_root, capsys):
    from apairo.core.config import register_raw_channel

    _run(["init", str(raw_root)])
    register_raw_channel(raw_root / "seq_a", "lidar", "npys", frame="lidar_link")
    capsys.readouterr()

    _run(["status", str(raw_root / "seq_a"), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["channels"]["lidar"]["frame"] == "lidar_link"
    assert data["channels"]["imu"]["frame"] is None  # not declared

    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a")])
    out = capsys.readouterr().out
    assert "frame" in out and "lidar_link" in out  # column appears only when declared


def test_status_shows_transform_edge(raw_root, capsys):
    from apairo.core.config import register_raw_channel

    _run(["init", str(raw_root)])
    edge = raw_root / "seq_a" / "odom__base_link"
    edge.mkdir()
    np.save(edge / "odom__base_link.npy", np.zeros((4, 7)))
    np.savetxt(edge / "timestamps.txt", np.linspace(0, 1, 4))
    register_raw_channel(
        raw_root / "seq_a",
        "odom__base_link",
        "npy",
        transform={"parent": "odom", "child": "base_link"},
    )
    capsys.readouterr()

    _run(["status", str(raw_root / "seq_a"), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["channels"]["odom__base_link"]["transform"] == {
        "parent": "odom",
        "child": "base_link",
    }

    # tf is hidden by default -- the transform channel and its edge are not shown
    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a")])
    out = capsys.readouterr().out
    assert "odom->base_link" not in out
    assert "--show-tf" in out

    # --show-tf reveals the transform edge
    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a"), "--show-tf"])
    assert "odom->base_link" in capsys.readouterr().out


def test_calibration_roundtrip_and_status(raw_root, capsys):
    from apairo.core.config import read_calibration, register_static_transform
    from apairo.dataset.raw import RawDataset

    _run(["init", str(raw_root)])
    M = np.eye(4)
    M[0, 3], M[2, 3] = 1.0, 0.5
    register_static_transform(raw_root / "seq_a", "base_link", "lidar", M)

    # read_calibration returns the 4x4
    calib = read_calibration(raw_root / "seq_a")
    np.testing.assert_allclose(calib["base_link_to_lidar"], M)

    # RawDataset.calibration property (sequence + root merge)
    assert "base_link_to_lidar" in RawDataset(raw_root / "seq_a").calibration
    np.testing.assert_allclose(
        RawDataset(raw_root).calibration["base_link_to_lidar"], M
    )

    # status surfaces it
    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a"), "--json"])
    assert json.loads(capsys.readouterr().out)["calibration"] == ["base_link_to_lidar"]
    # calibration (static tf) is hidden by default, shown with --show-tf
    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a")])
    assert "calibration" not in capsys.readouterr().out
    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a"), "--show-tf"])
    assert "calibration" in capsys.readouterr().out


def test_status_untracked_channel_detail(raw_root, capsys):
    _run(["init", str(raw_root)])
    # drop a new channel on disk without registering it
    seg = raw_root / "seq_a" / "segmentation"
    seg.mkdir()
    for i in range(3):
        np.save(seg / f"{i:06d}.npy", np.zeros((2, 2), dtype="uint8"))
    np.savetxt(seg / "timestamps.txt", np.linspace(0, 1, 3))
    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a"), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert "segmentation" in data["untracked"]
    assert data["untracked"]["segmentation"]["kind"] == "untracked"
    assert data["untracked"]["segmentation"]["frames"] == 3


# ── channel aliases (apairo alias) ────────────────────────────────────────────


def test_alias_command_is_root_aware(raw_root):
    from apairo.core.config import read_config

    _run(["init", str(raw_root)])
    assert _run(["alias", "lidar", "points", "--path", str(raw_root)]) == 0
    # applied to every sequence holding the channel
    for s in ("seq_a", "seq_b"):
        assert read_config(raw_root / s)["channels"]["lidar"]["alias"] == "points"


def test_alias_command_remove(raw_root):
    from apairo.core.config import read_config

    _run(["init", str(raw_root)])
    _run(["alias", "lidar", "points", "--path", str(raw_root)])
    assert _run(["alias", "lidar", "--remove", "--path", str(raw_root)]) == 0
    assert "alias" not in read_config(raw_root / "seq_a")["channels"]["lidar"]


def test_alias_command_respects_an_alias_the_declaration_gives(raw_root, capsys):
    """Review 2026-12-09: a public name held by apairo.yaml is refused by name,
    and so is editing, from the registry, an alias the declaration owns."""
    from apairo import RawDataset

    (raw_root / "apairo.yaml").write_text(
        "version: 1\nchannels:\n  imu:\n    alias: motion\n"
    )
    _run(["init", str(raw_root)])
    capsys.readouterr()
    assert _run(["alias", "lidar", "motion", "--path", str(raw_root)]) == 1
    assert "apairo.yaml" in capsys.readouterr().err
    assert _run(["alias", "imu", "--remove", "--path", str(raw_root)]) == 1
    assert "apairo.yaml" in capsys.readouterr().err
    assert "motion" in RawDataset(raw_root / "seq_a").keys  # still loads


def test_alias_command_unknown_channel_errors(raw_root):
    _run(["init", str(raw_root)])
    assert _run(["alias", "nope", "x", "--path", str(raw_root)]) == 1


def test_alias_command_rejects_collision(raw_root):
    from apairo.core.config import read_config

    _run(["init", str(raw_root)])
    _run(["alias", "lidar", "x", "--path", str(raw_root)])
    assert _run(["alias", "imu", "x", "--path", str(raw_root)]) == 1
    # the failed command wrote nothing
    assert "alias" not in read_config(raw_root / "seq_a")["channels"]["imu"]


def test_alias_command_force_reassigns(raw_root, capsys):
    from apairo.core.config import read_config

    _run(["init", str(raw_root)])
    _run(["alias", "lidar", "x", "--path", str(raw_root)])
    capsys.readouterr()
    assert _run(["alias", "imu", "x", "--force", "--path", str(raw_root)]) == 0
    out = capsys.readouterr().out
    assert "displaced: lidar" in out
    ch = read_config(raw_root / "seq_a")["channels"]
    assert ch["imu"]["alias"] == "x" and "alias" not in ch["lidar"]


def test_status_shows_alias_root_and_sequence(raw_root, capsys):
    _run(["init", str(raw_root)])
    _run(["alias", "lidar", "points", "--path", str(raw_root)])
    capsys.readouterr()

    _run(["status", str(raw_root)])
    out = capsys.readouterr().out
    assert "aliases" in out and "lidar as points" in out  # root summary line

    capsys.readouterr()
    _run(["status", str(raw_root), "-s", "seq_a"])
    out = capsys.readouterr().out
    assert "points (lidar)" in out  # alias-first in the table

    capsys.readouterr()
    _run(["status", str(raw_root / "seq_a"), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["channels"]["lidar"]["alias"] == "points"  # json keyed by real name


# ── channel remove (apairo channel remove) ────────────────────────────────────


def test_channel_remove_is_root_aware(raw_root):
    _run(["init", str(raw_root)])
    # imu is raw -> needs confirmation; --yes skips it
    assert _run(["channel", "remove", "imu", "--path", str(raw_root), "--yes"]) == 0
    for s in ("seq_a", "seq_b"):
        assert "imu" not in read_config(raw_root / s)["channels"]
        assert (raw_root / s / "imu").is_dir()  # data kept by default


def test_channel_remove_purge_deletes_data(raw_root):
    _run(["init", str(raw_root)])
    assert (
        _run(["channel", "remove", "imu", "--path", str(raw_root), "--purge", "--yes"])
        == 0
    )
    for s in ("seq_a", "seq_b"):
        assert not (raw_root / s / "imu").exists()  # data gone


def _table_folder(tmp_path):
    """A folder of two CSV tables, each a channel with ``directory: .``."""
    root = tmp_path / "tables"
    root.mkdir()
    for name in ("a", "b"):
        (root / f"{name}.csv").write_text("t,x\n0,1\n1,2\n")
    return root


def test_channel_remove_purge_deletes_a_table_of_a_shared_folder(tmp_path, capsys):
    """Review 2026-12-09: ``--purge`` on a ``directory: .`` table deletes its
    file, not the folder or its neighbours, and says so."""
    root = _table_folder(tmp_path)
    (root / ".apairo").mkdir()
    (root / ".apairo" / "channels.yaml").write_text(
        "version: 1\nchannels:\n"
        "  a: {loader: csv, directory: ., array_file: a.csv}\n"
        "  b: {loader: csv, directory: ., array_file: b.csv}\n"
    )
    assert (
        _run(["channel", "remove", "a", "--path", str(root), "--purge", "--yes"]) == 0
    )
    assert "(data deleted)" in capsys.readouterr().out
    assert not (root / "a.csv").exists() and (root / "b.csv").exists()


def test_channel_remove_purge_says_when_it_deleted_nothing(tmp_path, capsys):
    """Review 2026-12-09: no "data deleted" when no file was removed."""
    root = _table_folder(tmp_path)
    (root / ".apairo").mkdir()
    (root / ".apairo" / "channels.yaml").write_text(
        "version: 1\nchannels:\n  a: {loader: csv, directory: .}\n"
    )
    assert (
        _run(["channel", "remove", "a", "--path", str(root), "--purge", "--yes"]) == 0
    )
    cap = capsys.readouterr()
    assert "data deleted" not in cap.out
    assert "deleted nothing" in cap.err
    assert (root / "a.csv").exists()


def test_channel_remove_raw_aborts_without_confirmation(raw_root, monkeypatch):
    _run(["init", str(raw_root)])
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert _run(["channel", "remove", "imu", "--path", str(raw_root)]) == 1
    # aborted -> still declared
    assert "imu" in read_config(raw_root / "seq_a")["channels"]


def test_channel_remove_unknown_channel_errors(raw_root):
    _run(["init", str(raw_root)])
    assert _run(["channel", "remove", "nope", "--path", str(raw_root), "--yes"]) == 1


def test_channel_remove_warns_on_dependents(raw_root, capsys):
    from apairo.core.config import register_channel

    _run(["init", str(raw_root)])
    for s in ("seq_a", "seq_b"):
        register_channel(
            raw_root / s, "labels", "npys", timestamps_from="lidar", sources=["lidar"]
        )
    capsys.readouterr()
    _run(["channel", "remove", "lidar", "--path", str(raw_root), "--yes"])
    err = capsys.readouterr().err
    assert "still referenced by labels" in err


def test_channel_remove_profiled_purge_cascades(rellis_root):
    # A profiled dataset: one root channels.yaml, data per sequence. --purge must
    # delete every sequence's modality directory, not just <root>/lidar.
    _run(["init", str(rellis_root), "--as", "Rellis3DDataset"])
    seq_dirs = sorted((rellis_root / "Rellis-3D").glob("*/os1_cloud_node_kitti_bin"))
    assert len(seq_dirs) == 2

    assert (
        _run(
            [
                "channel",
                "remove",
                "lidar",
                "--path",
                str(rellis_root),
                "--purge",
                "--yes",
            ]
        )
        == 0
    )
    assert "lidar" not in read_config(rellis_root)["channels"]
    assert not any(d.exists() for d in seq_dirs)


# ── declaration ──────────────────────────────────────────────────────────────


def _write_declare(path, channels):
    import yaml

    with open(path, "w") as f:
        yaml.dump({"version": 1, "channels": channels}, f)
    return path


def test_init_declare_respects_external_declaration(tmp_path):
    seq = tmp_path / "seq" / "lidar"
    seq.mkdir(parents=True)
    for i in (1, 2, 3):
        np.save(seq / f"scene_{i}000000000.npy", np.random.rand(4, 3))
    decl = _write_declare(
        tmp_path / "eval.yaml",
        {"lidar": {"key": {"name": r"(\d+)$", "units": ["ns"]}}},
    )
    assert _run(["init", str(tmp_path / "seq"), "--declare", str(decl)]) == 0
    assert set(read_config(tmp_path / "seq")["channels"]) == {"lidar"}


def test_init_declare_refused_for_profiled_class(tmp_path, capsys):
    decl = _write_declare(tmp_path / "eval.yaml", {"lidar": {"loader": "npys"}})
    code = _run(
        ["init", str(tmp_path), "--as", "Rellis3DDataset", "--declare", str(decl)]
    )
    assert code == 2
    assert "RawDataset family" in capsys.readouterr().err


def test_status_declare_validates_external_file(raw_root, capsys):
    _run(["init", str(raw_root)])
    capsys.readouterr()
    decl = _write_declare(
        raw_root.parent / "eval.yaml",
        {"lidar": {"alias": "cloud", "feilds": ["x"]}},
    )
    assert _run(["status", str(raw_root), "--declare", str(decl), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert any("feilds" in i for i in status["declare_issues"])


def test_check_declare_flags_missing_file(raw_root, capsys):
    _run(["init", str(raw_root)])
    capsys.readouterr()
    code = _run(["check", str(raw_root), "--declare", str(raw_root / "nope.yaml")])
    assert code == 1
    assert "not found" in capsys.readouterr().out


# ── declare (scaffold) ───────────────────────────────────────────────────────


def test_declare_scaffolds_sequence(tmp_path, capsys):
    seq = tmp_path / "seq"
    _make_seq(seq, 3)
    assert _run(["declare", str(seq)]) == 0
    text = (seq / "apairo.yaml").read_text()
    assert "version: 1" in text
    assert "lidar:" in text and "loader: npys" in text
    assert "key:" not in text  # timestamps.txt present -- no clock hint
    from apairo.core.config import verify_declaration

    assert verify_declaration(seq / "apairo.yaml", seq) == []


def test_declare_refuses_overwrite(tmp_path, capsys):
    seq = tmp_path / "seq"
    _make_seq(seq, 3)
    assert _run(["declare", str(seq)]) == 0
    capsys.readouterr()
    assert _run(["declare", str(seq)]) == 1
    assert "Refusing to overwrite" in capsys.readouterr().err


def test_declare_stdout_suggests_epoch_key(tmp_path, capsys):
    seq = tmp_path / "seq" / "lidar"
    seq.mkdir(parents=True)
    for i in (1, 2, 3):
        np.save(seq / f"scene_{i}785248347168248576.npy", np.random.rand(4, 3))
    assert _run(["declare", str(tmp_path / "seq"), "-o", "-"]) == 0
    out = capsys.readouterr().out
    assert "units: [ns]" in out and "19-digit epoch" in out
    assert not (tmp_path / "seq" / "apairo.yaml").exists()


def test_declare_pcd_lists_real_fields(tmp_path, capsys):
    from test.loader.test_pcd_loader import XYZI, write_binary

    seq = tmp_path / "seq" / "cloud"
    seq.mkdir(parents=True)
    write_binary(seq / "000000.pcd", XYZI, [[1.0, 2.0, 3.0, 0.5]])
    np.savetxt(seq.parent / "cloud" / "timestamps.txt", [0.0])
    assert _run(["declare", str(tmp_path / "seq"), "-o", "-"]) == 0
    assert "# fields: [x, y, z, intensity]" in capsys.readouterr().out


def test_declare_epoch_key_is_active_and_scaffold_loads(tmp_path):
    # A channel with no timestamps.txt is unloadable until a key is declared,
    # so a confident epoch guess is emitted UNCOMMENTED: the scaffold loads
    # as generated.
    from apairo.dataset.raw import RawDataset

    seq = tmp_path / "seq" / "lidar"
    seq.mkdir(parents=True)
    for i in (1, 2, 3):
        np.save(seq / f"scene_{i}785248347168248576.npy", np.random.rand(4, 3))
    assert _run(["declare", str(tmp_path / "seq")]) == 0
    ds = RawDataset(tmp_path / "seq")
    assert len(ds) == 3
    assert ds.timestamps["lidar"][0] > 1e9


def test_declare_key_hint_keeps_literal_tail(tmp_path, capsys):
    # toaster-style stems <scene>_<epoch>_toaster: the literal tail after the
    # digit run lands in the suggested regex.
    seq = tmp_path / "seq" / "gt"
    seq.mkdir(parents=True)
    np.save(seq / "tree_1785248347168248576_toaster.npy", np.zeros(3))
    np.save(seq / "tree_1785248348168248576_toaster.npy", np.zeros(3))
    assert _run(["declare", str(tmp_path / "seq"), "-o", "-"]) == 0
    assert "key: {name: '(\\d+)_toaster$', units: [ns]}" in capsys.readouterr().out


def test_declare_key_hint_ignores_foreign_extensions(tmp_path, capsys):
    # A stray archive must not hijack the stem inspection (eval_seb's
    # correct.tar.xz sorted first and used to yield the generic hint).
    seq = tmp_path / "seq" / "cloud"
    seq.mkdir(parents=True)
    (seq / "aaa_archive.tar.xz").write_bytes(b"x")
    np.save(seq / "scene_1785248347168248576.npy", np.zeros(3))
    np.save(seq / "scene_1785248348168248576.npy", np.zeros(3))
    assert _run(["declare", str(tmp_path / "seq"), "-o", "-"]) == 0
    out = capsys.readouterr().out
    assert "units: [ns]" in out and "19-digit epoch" in out


def test_declare_gives_a_stacked_array_a_sidecar_hint(tmp_path, capsys):
    # One .npy is a stacked array: it has no per-frame filenames, so the hint
    # is a sidecar key, never a filename regex that check would refuse.
    seq = tmp_path / "seq" / "poses"
    seq.mkdir(parents=True)
    np.save(seq / "poses_1785248347168248576.npy", np.zeros((4, 7)))
    assert _run(["declare", str(tmp_path / "seq"), "-o", "-"]) == 0
    out = capsys.readouterr().out
    assert "loader: npy" in out
    assert "# key: {file:" in out and "key: {name:" not in out


def test_status_merges_declaration_and_counts_by_key_regex(tmp_path, capsys):
    # The key lives in the declaration, not the registry; status must merge it
    # and count only the regex-matching loader files -- not schema yamls or
    # archives colocated in the channel directory.
    seq = tmp_path / "seq"
    gt = seq / "gt"
    gt.mkdir(parents=True)
    for i in (1, 2):
        np.save(gt / f"tree_{i}785248347168248576_toaster.npy", np.zeros(3))
        (gt / f"tree_{i}785248347168248576_toaster_schema.yaml").write_text("x: 1")
    (gt / "labeled.zip").write_bytes(b"z")
    _write_declare(
        seq / "apairo.yaml",
        {"gt": {"loader": "npys", "key": {"name": r"(\d+)_toaster$", "units": ["ns"]}}},
    )
    assert _run(["init", str(seq)]) == 0
    capsys.readouterr()
    assert _run(["status", str(seq), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["channels"]["gt"]["frames"] == 2


def test_declare_root_writes_root_declaration(raw_root, capsys):
    assert _run(["declare", str(raw_root)]) == 0
    assert "applies to every sequence" in capsys.readouterr().out
    text = (raw_root / "apairo.yaml").read_text()
    assert "lidar:" in text and "imu:" in text


def test_declare_root_with_output(raw_root, tmp_path, capsys):
    out = tmp_path / "eval" / "my_root.yaml"
    assert _run(["declare", str(raw_root), "-o", str(out)]) == 0
    text = out.read_text()
    assert "lidar:" in text and "imu:" in text


def test_empty_channels_yaml_does_not_crash_status(tmp_path, capsys):
    # A truncated/stray 1-byte channels.yaml (seen on a shared vault) must be
    # reported as an issue, not crash every command with an AttributeError.
    seq = tmp_path / "seq"
    _make_seq(seq, 2)
    (seq / ".apairo").mkdir()
    (seq / ".apairo" / "channels.yaml").write_text("\n")
    assert _run(["status", str(seq), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert any("version" in i.lower() for i in status["issues"])


def test_a_plugin_cannot_take_the_name_of_a_builtin_command(monkeypatch, raw_root):
    import importlib.metadata

    import apairo.cli as cli

    called = []

    class _EP:
        def __init__(self, name):
            self.name = name

        def load(self):
            return lambda argv: called.append(self.name) or 0

    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group: [_EP("status"), _EP("init"), _EP("extractor")],
    )
    assert sorted(cli._discover_plugins()) == ["extractor"]
    assert _run(["init", str(raw_root)]) == 0  # apairo's init, not the plugin's
    assert called == []
    assert set(cli.BUILTIN_COMMANDS) == {
        "init",
        "declare",
        "status",
        "check",
        "alias",
        "channel",
        "export",
    }


def test_channel_remove_reports_a_refusal_without_a_traceback(tmp_path, capsys):
    from apairo.core.config import write_config

    victim = tmp_path / "victim"
    victim.mkdir()
    seq = tmp_path / "seq"
    (seq / "lidar").mkdir(parents=True)
    write_config(
        seq,
        {"version": 1, "channels": {"../victim": {"kind": "raw", "loader": "npys"}}},
    )
    code = _run(
        ["channel", "remove", "../victim", "--path", str(seq), "--purge", "--yes"]
    )
    assert code == 1
    assert "channel remove failed" in capsys.readouterr().err
    assert victim.is_dir()


_BROKEN_SIDECARS = {
    "not a mapping": "- a\n- b\n",
    "channels is a list": "version: 1\nchannels: [a, b]\n",
    "entry is a scalar": "version: 1\nchannels:\n  lidar: npys\n",
    "entry is empty": "version: 1\nchannels:\n  lidar:\n",
    "not yaml": "version: 1\nchannels: {lidar: [\n",
}


@pytest.mark.parametrize("text", _BROKEN_SIDECARS.values(), ids=_BROKEN_SIDECARS)
@pytest.mark.parametrize("command", ["status", "check"])
def test_a_broken_sidecar_is_reported_not_a_traceback(tmp_path, capsys, text, command):
    seq = tmp_path / "seq"
    (seq / "lidar").mkdir(parents=True)
    for i in range(3):
        np.save(seq / "lidar" / f"{i:06d}.npy", np.zeros(2))
    np.savetxt(seq / "lidar" / "timestamps.txt", np.arange(3) * 0.1)
    (seq / ".apairo").mkdir()
    (seq / ".apairo" / "channels.yaml").write_text(text)

    code = _run([command, str(seq)])
    captured = capsys.readouterr()
    assert code != 0 or "channels.yaml" in captured.out + captured.err
    assert "Traceback" not in captured.err
    if command == "check":
        assert code == 1


@pytest.mark.parametrize("text", _BROKEN_SIDECARS.values(), ids=_BROKEN_SIDECARS)
def test_loading_over_a_broken_sidecar_names_the_file(tmp_path, text):
    from apairo import RawDataset
    from apairo.core.config import ConfigError

    seq = tmp_path / "seq"
    (seq / "lidar").mkdir(parents=True)
    np.save(seq / "lidar" / "000000.npy", np.zeros(2))
    np.savetxt(seq / "lidar" / "timestamps.txt", [0.0])
    (seq / ".apairo").mkdir()
    (seq / ".apairo" / "channels.yaml").write_text(text)
    with pytest.raises(ConfigError, match="channels.yaml"):
        RawDataset(seq)


def test_declare_key_hint_reads_sec_fraction_stems_as_one_clock(tmp_path, capsys):
    """Review 2026-12-09: ``<sec>.<fraction>`` stems get a two-group key that
    reads the epoch, not the fraction alone as a clock."""
    from PIL import Image

    from apairo.dataset.raw import RawDataset

    seq = tmp_path / "seq"
    cam = seq / "cam"
    cam.mkdir(parents=True)
    names = ["1305031101.875304", "1305031101.975304", "1305031102.075304"]
    for i, n in enumerate(names):
        Image.fromarray(np.full((4, 4), i, np.uint8)).save(cam / f"{n}.png")
    assert _run(["declare", str(seq)]) == 0
    ds = RawDataset(seq)
    ts = np.asarray(ds.timestamps["cam"])
    assert np.allclose(ts, [float(n) for n in names])
    assert [int(np.asarray(ds.loaders["cam"][i])[0, 0]) for i in range(3)] == [0, 1, 2]


def test_declare_quotes_names_yaml_reads_as_non_strings(tmp_path):
    """Review 2026-12-09 (core-cli#5): channel directories named 0, 2011_09_26
    or yes are written quoted, so the scaffold reads back and loads."""
    import yaml

    from apairo.dataset.raw import RawDataset

    seq = tmp_path / "seq"
    for name in ("0", "2011_09_26", "yes", "caméra", "lidar"):
        d = seq / name
        d.mkdir(parents=True)
        for i in range(3):
            np.save(d / f"{i:06d}.npy", np.zeros((2, 3), np.float32))
        np.savetxt(d / "timestamps.txt", 1.7e9 + np.arange(3) * 0.1, fmt="%.6f")
    assert _run(["declare", str(seq)]) == 0
    text = (seq / "apairo.yaml").read_bytes()
    assert text.isascii()
    channels = yaml.safe_load(text)["channels"]
    assert set(channels) == {"0", "2011_09_26", "yes", "caméra", "lidar"}
    assert set(RawDataset(seq).keys) == set(channels)


@pytest.mark.parametrize(
    "fixture, cls",
    [("mini_goose", "Goose3DDataset"), ("mini_rellis", "Rellis3DDataset")],
)
def test_export_on_a_profiled_dataset_says_it_is_not_covered(
    tmp_path, capsys, fixture, cls
):
    root = tmp_path / "root"
    shutil.copytree(Path(__file__).parents[1] / "assets" / fixture, root)
    getattr(apairo, cls)(root)  # records its class in .apairo/dataset.yaml

    assert _run(["export", str(root), str(tmp_path / "out")]) == 1
    assert "RawDataset family only" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
