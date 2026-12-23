"""A profiled dataset opened from Python leaves a sidecar the CLI can read, and
its default channels come from the profile, not from a frozen snapshot."""

from __future__ import annotations

import numpy as np
import pytest

from apairo.cli import main
from apairo.dataset.semantic_kitti import SemanticKittiDataset


def _tree(root, with_labels=True):
    seq = root / "sequences" / "00"
    (seq / "velodyne").mkdir(parents=True)
    for i in range(3):
        np.full((2, 4), float(i), dtype=np.float32).tofile(
            seq / "velodyne" / f"{i:06d}.bin"
        )
    if with_labels:
        _labels(root)
    return root


def _labels(root):
    d = root / "sequences" / "00" / "labels"
    d.mkdir()
    for i in range(3):
        np.full(2, i, dtype=np.int32).tofile(d / f"{i:06d}.label")


def _run(argv):
    try:
        main(argv)
    except SystemExit as exc:
        return exc.code
    return 0


def test_opening_from_python_notes_the_class_for_the_cli(tmp_path, capsys):
    """Review 2026-12-09: no ``init`` needed for ``check`` and ``status`` to
    read the dataset through its profile."""
    root = _tree(tmp_path)
    SemanticKittiDataset(root)
    assert _run(["check", str(root)]) == 0
    capsys.readouterr()
    _run(["status", str(root)])
    assert "SemanticKittiDataset" in capsys.readouterr().out


def test_a_user_subclass_notes_the_class_the_cli_knows(tmp_path, capsys):
    """Review 2026-12-09, relecture 0.11.1: a subclass the CLI cannot resolve
    is noted as its first registered base."""
    from apairo.core.config import read_manifest

    class MyKitti(SemanticKittiDataset):
        pass

    root = _tree(tmp_path)
    MyKitti(root)
    assert read_manifest(root)["class"] == "SemanticKittiDataset"
    assert _run(["check", str(root)]) == 0


def test_default_channels_follow_the_profile(tmp_path):
    """Review 2026-12-09: a modality copied after the first opening joins the
    default channels."""
    root = _tree(tmp_path, with_labels=False)
    assert SemanticKittiDataset(root).keys == ["lidar"]
    _labels(root)
    assert sorted(SemanticKittiDataset(root).keys) == ["labels", "lidar"]


def test_a_raw_channel_outside_the_profile_is_refused_by_name(tmp_path):
    """Review 2026-12-09: no bare KeyError for a channel the profile lacks."""
    root = _tree(tmp_path)
    SemanticKittiDataset(root)
    SemanticKittiDataset.register_raw_channel(root, "extra", "npys")
    assert sorted(SemanticKittiDataset(root).keys) == ["labels", "lidar"]
    with pytest.raises(KeyError, match="not in the SemanticKittiDataset profile"):
        SemanticKittiDataset(root, keys=["lidar", "extra"])


def test_default_channels_survive_a_sidecar_with_only_a_derived_channel(tmp_path):
    """Review 2026-12-09: ``channels.yaml`` born from ``register_channel``
    lists no raw channel; the default channels are still the profile's."""
    root = _tree(tmp_path)
    d = root / "sequences" / "00" / "ground"
    d.mkdir()
    for i in range(3):
        np.save(d / f"{i:06d}.npy", np.zeros(2))
    SemanticKittiDataset.register_channel(root, "ground", "npys", sources=["lidar"])
    assert sorted(SemanticKittiDataset(root).keys) == ["labels", "lidar"]


def test_a_removed_channel_stays_out_until_brought_back(tmp_path):
    """Review 2026-12-23, CFG-14: the profile names it and its files are there,
    but `remove_channel` says the dataset stops loading it."""
    from apairo.core.config import verify_config

    root = _tree(tmp_path)
    SemanticKittiDataset(root)
    SemanticKittiDataset.remove_channel(root, "labels")
    assert SemanticKittiDataset(root).keys == ["lidar"]
    assert not [i for i in verify_config(root) if "'removed'" in i]
    assert SemanticKittiDataset(root, keys=["labels"]).keys == ["labels"]
    SemanticKittiDataset.init(root, merge=True)
    assert sorted(SemanticKittiDataset(root).keys) == ["labels", "lidar"]


def test_a_malformed_manifest_does_not_prevent_opening(tmp_path):
    """Review 2026-12-23, CFG-15: it is not needed to load, and left alone."""
    root = _tree(tmp_path)
    manifest = root / ".apairo" / "dataset.yaml"
    manifest.parent.mkdir()
    manifest.write_text("- a\n")
    assert sorted(SemanticKittiDataset(root).keys) == ["labels", "lidar"]
    assert manifest.read_text() == "- a\n"


def test_noting_the_class_waits_for_a_manifest_being_written(tmp_path, monkeypatch):
    """Review 2026-12-23, CFG-15: what another process writes meanwhile stays."""
    from apairo.core import profiled_dataset
    from apairo.core.config import read_manifest, write_manifest

    root = _tree(tmp_path)
    SemanticKittiDataset(root)
    write_manifest(root, {"name": "old"})
    calls = []

    def read(path):
        manifest = read_manifest(path)
        if not calls:  # another process renames it right after this reading
            write_manifest(root, {"name": "new"})
        calls.append(path)
        return manifest

    monkeypatch.setattr(profiled_dataset, "read_manifest", read)
    SemanticKittiDataset(root)
    assert read_manifest(root)["name"] == "new"
    assert read_manifest(root)["class"] == "SemanticKittiDataset"


def test_a_long_sidecar_is_checked_once_per_sequence(tmp_path, monkeypatch):
    """Review 2026-12-23, CFG-12: once per frame made opening quadratic."""
    root = _tree(tmp_path)
    np.savetxt(root / "sequences" / "00" / "times.txt", np.arange(5) * 0.1)
    calls = []
    fit = SemanticKittiDataset._rows_fit
    monkeypatch.setattr(
        SemanticKittiDataset,
        "_rows_fit",
        lambda self, seq, n: calls.append(seq) or fit(self, seq, n),
    )
    ds = SemanticKittiDataset(root)
    assert ds[2].timestamp == pytest.approx(0.2)
    assert calls == ["00"]
