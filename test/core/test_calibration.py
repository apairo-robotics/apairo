"""Calibration.get_tf -- frame-graph resolution, standalone and via ds.calibration."""

import numpy as np
import pytest

from apairo import RawDataset
from apairo.core.config import (
    Calibration,
    read_calibration,
    register_intrinsics,
    register_static_transform,
)


def _t(x, y, z):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


# ── Calibration.get_tf ───────────────────────────────────────────────────────


def test_get_tf_multi_hop_and_inverse():
    cal = Calibration({"a_to_b": _t(1, 0, 0), "b_to_c": _t(0, 2, 0)})
    # edges are T_parent_from_child; get_tf(source, target) = T_target_from_source
    np.testing.assert_allclose(cal.get_tf("a", "c")[:3, 3], [-1, -2, 0])
    np.testing.assert_allclose(cal.get_tf("c", "a")[:3, 3], [1, 2, 0])
    np.testing.assert_allclose(cal.get_tf("a", "a"), np.eye(4))


def test_get_tf_is_round_trip():
    cal = Calibration({"a_to_b": _t(1, 0, 0), "b_to_c": _t(0, 2, 0)})
    np.testing.assert_allclose(
        cal.get_tf("a", "c") @ cal.get_tf("c", "a"), np.eye(4), atol=1e-12
    )


def test_calibration_is_a_dict():
    cal = Calibration({"a_to_b": _t(1, 0, 0)})
    assert cal["a_to_b"][0, 3] == 1.0
    assert list(cal) == ["a_to_b"]


def test_get_tf_branch_through_common_parent():
    # base->b and base->c; c to b crosses the shared parent: inv(Tb) @ Tc.
    cal = Calibration({"base_to_b": _t(1, 0, 0), "base_to_c": _t(0, 1, 0)})
    np.testing.assert_allclose(cal.get_tf("c", "b")[:3, 3], [-1, 1, 0])


def test_get_tf_unreachable_raises():
    with pytest.raises(KeyError, match="No static-transform path"):
        Calibration({"a_to_b": _t(1, 0, 0)}).get_tf("a", "z")


def test_get_tf_malformed_key_raises():
    with pytest.raises(ValueError, match="<parent>_to_<child>"):
        Calibration({"a__b": _t(1, 0, 0)}).get_tf("a", "b")


# ── ds.calibration.get_tf, end to end ────────────────────────────────────────


def _mini_seq(tmp_path):
    d = tmp_path / "lidar"
    d.mkdir()
    for i in range(3):
        np.save(d / f"{i:06d}.npy", np.zeros((4, 3), dtype=np.float32))
    np.savetxt(d / "timestamps.txt", np.arange(3))
    RawDataset.init(tmp_path)
    return tmp_path


def test_dataset_calibration_resolves(tmp_path):
    root = _mini_seq(tmp_path)
    register_static_transform(root, "os_lidar", "base_link", _t(0, 0, 1))
    ds = RawDataset(root, keys=["lidar"])
    np.testing.assert_allclose(
        ds.calibration.get_tf("os_lidar", "base_link")[:3, 3], [0, 0, -1]
    )


# ── camera intrinsics ─────────────────────────────────────────────────────────


def test_register_intrinsics_roundtrip(tmp_path):
    K = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
    register_intrinsics(
        tmp_path,
        "multisense_left",
        K=K,
        distortion=[0.1, -0.05, 0.0, 0.0, 0.0],
        width=640,
        height=480,
    )
    cam = read_calibration(tmp_path).get_intrinsics("multisense_left")
    assert cam.K.shape == (3, 3) and cam.K.dtype == np.float64
    np.testing.assert_allclose(cam.K, K)
    np.testing.assert_allclose(cam.distortion, [0.1, -0.05, 0.0, 0.0, 0.0])
    assert cam.model == "plumb_bob"
    assert (cam.width, cam.height) == (640, 480)
    assert cam.R is None and cam.P is None


def test_intrinsics_rectified_camera_defaults(tmp_path):
    # A rectified image: no distortion recorded, optional R/P present.
    register_intrinsics(tmp_path, "cam", K=np.eye(3), R=np.eye(3), P=np.eye(3, 4))
    cam = read_calibration(tmp_path).get_intrinsics("cam")
    assert cam.distortion.shape == (0,)
    assert cam.R.shape == (3, 3) and cam.P.shape == (3, 4)


def test_get_intrinsics_unknown_camera_lists_available(tmp_path):
    register_intrinsics(tmp_path, "cam_a", K=np.eye(3))
    with pytest.raises(KeyError, match="cam_a"):
        read_calibration(tmp_path).get_intrinsics("cam_b")


def test_transforms_and_cameras_coexist(tmp_path):
    """Registering one kind must not drop the other -- regression: the rewrite
    used to emit only {version, transforms}."""
    register_intrinsics(tmp_path, "cam", K=np.eye(3))
    register_static_transform(tmp_path, "base", "cam", _t(1, 0, 0))
    register_intrinsics(tmp_path, "cam2", K=np.eye(3))
    cal = read_calibration(tmp_path)
    assert "base_to_cam" in cal
    assert set(cal.cameras) == {"cam", "cam2"}


def test_dataset_exposes_intrinsics(tmp_path):
    root = _mini_seq(tmp_path)
    register_intrinsics(root, "cam_left", K=np.diag([500.0, 500.0, 1.0]))
    ds = RawDataset(root, keys=["lidar"])
    assert ds.calibration.get_intrinsics("cam_left").K[0, 0] == 500.0


def test_root_merges_intrinsics_across_sequences(tmp_path):
    for seq, cam in [("seq_a", "cam_a"), ("seq_b", "cam_b")]:
        d = tmp_path / seq / "lidar"
        d.mkdir(parents=True)
        for i in range(2):
            np.save(d / f"{i:06d}.npy", np.zeros((4, 3), dtype=np.float32))
        np.savetxt(d / "timestamps.txt", np.arange(2))
        register_intrinsics(tmp_path / seq, cam, K=np.eye(3))
    ds = RawDataset(tmp_path)
    assert set(ds.calibration.cameras) == {"cam_a", "cam_b"}


def test_calibration_fields_win_over_the_entry_name(tmp_path):
    """Review 2026-12-09: an entry's parent/child fields name its edge, not the
    key; `apairo check` reports a name that contradicts them."""
    import yaml

    from apairo.core.config import read_calibration, verify_calibration

    (tmp_path / ".apairo").mkdir()
    T = np.eye(4)
    T[0, 3] = 1.0  # p_base_link = T @ p_lidar
    path = tmp_path / ".apairo" / "calibration.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "transforms": {
                    "lidar_to_base_link": {
                        "parent": "base_link",
                        "child": "lidar",
                        "matrix": T.tolist(),
                    },
                    "velodyne_extrinsics": {
                        "parent": "base_link",
                        "child": "velodyne",
                        "matrix": T.tolist(),
                    },
                },
            }
        )
    )
    cal = read_calibration(tmp_path)
    assert cal.get_tf("lidar", "base_link")[0, 3] == pytest.approx(1.0)
    assert cal.get_tf("velodyne", "base_link")[0, 3] == pytest.approx(1.0)
    issues = verify_calibration(tmp_path)
    assert any("lidar_to_base_link" in i and "base_link_to_lidar" in i for i in issues)
    assert any("velodyne_extrinsics" in i for i in issues)


def test_two_entries_on_one_edge_warn_and_the_last_wins(tmp_path):
    """Review 2026-12-09, relecture 0.11.1: two entries with the same
    parent/child gave one key silently; reading now names both entries."""
    import yaml

    (tmp_path / ".apairo").mkdir()
    entries = {
        name: {"parent": "base", "child": "lidar", "matrix": _t(x, 0, 0).tolist()}
        for name, x in (("lidar_factory", 1.0), ("lidar_refined", 2.0))
    }
    (tmp_path / ".apairo" / "calibration.yaml").write_text(
        yaml.safe_dump({"version": 1, "transforms": entries})
    )
    with pytest.warns(UserWarning, match="lidar_factory.*lidar_refined") as caught:
        cal = read_calibration(tmp_path)
    assert "'lidar_refined' is used" in str(caught[0].message)
    assert list(cal) == ["base_to_lidar"]
    assert cal["base_to_lidar"][0, 3] == 2.0
