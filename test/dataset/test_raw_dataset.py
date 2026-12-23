"""Tests for RawDataset -- the profile-free, channels.yaml-driven loader.

RawDataset is the asynchronous-layout member with *no* fixed channel set: the
channels come entirely from ``.apairo/channels.yaml`` (per sequence) and the
sequence order/name from an optional ``.apairo/dataset.yaml`` manifest -- the
layout produced by ``apairo-extractor``.  These tests fabricate that layout on
disk (npy / npys, plus a zarr channel to lock format-agnosticism) and exercise
both the single-sequence and the multi-sequence (root) paths.
"""

import logging
import os
import warnings

import numpy as np
import pytest
import yaml

from apairo.core.config import CONFIG_DIR, write_config
from apairo.core.preprocessor import FramePreprocessor, SequencePreprocessor
from apairo.core.sample import Sample
from apairo.dataset.async_layout.dataset import _detect_loader
from apairo.dataset.raw import RawDataset

# ─────────────────────────────── helpers ─────────────────────────────────────


def _write_timestamps(channel_dir, ts):
    np.savetxt(channel_dir / "timestamps.txt", np.asarray(ts, dtype=float))


def _make_npys_channel(seq_dir, name, frames, ts):
    """A per-frame channel: one ``NNNNNN.npy`` per message (loader ``npys``)."""
    d = seq_dir / name
    d.mkdir(parents=True)
    for i, frame in enumerate(frames):
        np.save(d / f"{i:06d}.npy", frame)
    _write_timestamps(d, ts)


def _make_npy_channel(seq_dir, name, stacked, ts):
    """A buffered channel: one stacked ``.npy`` (loader ``npy``)."""
    d = seq_dir / name
    d.mkdir(parents=True)
    np.save(d / f"{name}.npy", stacked)
    _write_timestamps(d, ts)


def _write_channels(seq_dir, channels):
    write_config(
        seq_dir,
        {
            "version": 1,
            "channels": {
                k: {"loader": ldr, "kind": "raw"} for k, ldr in channels.items()
            },
        },
    )


def _write_manifest(root, name, sequences):
    d = root / CONFIG_DIR
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "dataset.yaml", "w") as f:
        yaml.dump({"version": 1, "name": name, "sequences": list(sequences)}, f)


def _make_sequence(seq_dir, n_lidar):
    """A sequence with a per-frame ``lidar`` (npys) and a buffered ``imu`` (npy)."""
    n_imu = n_lidar + 2
    _make_npys_channel(
        seq_dir,
        "lidar",
        [np.random.rand(4, 3) for _ in range(n_lidar)],
        np.linspace(0.0, 1.0, n_lidar),
    )
    _make_npy_channel(
        seq_dir,
        "imu",
        np.random.rand(n_imu, 6),
        np.linspace(0.0, 1.0, n_imu),
    )
    _write_channels(seq_dir, {"lidar": "npys", "imu": "npy"})
    return n_lidar + n_imu  # interleaved (asynchronous) timeline length


@pytest.fixture
def root_dataset(tmp_path):
    """A 2-sequence root with a manifest fixing a non-sorted order + a name."""
    root = tmp_path / "my_root"
    len_a = _make_sequence(root / "seq_a", n_lidar=3)
    len_b = _make_sequence(root / "seq_b", n_lidar=2)
    # Manifest order is deliberately the reverse of sorted discovery.
    _write_manifest(root, name="my_raw", sequences=["seq_b", "seq_a"])
    return root, len_a, len_b


# ─────────────────────────────── single sequence ─────────────────────────────


def test_single_sequence_loads_from_channels_yaml(tmp_path):
    seq = tmp_path / "seq_a"
    expected_len = _make_sequence(seq, n_lidar=3)

    ds = RawDataset(seq)

    assert ds.available == frozenset({"lidar", "imu"})
    assert set(ds.keys) == {"lidar", "imu"}
    assert len(ds) == expected_len  # 3 lidar + 5 imu, interleaved
    assert ds.name == "seq_a"
    assert isinstance(ds[0], Sample)


def test_single_sequence_keys_restrict(tmp_path):
    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)

    ds = RawDataset(seq, keys=["lidar"])

    assert ds.keys == ["lidar"]
    assert len(ds) == 3


def test_timestamps_from_shares_source_clock(tmp_path):
    """A derived channel with no own timestamps.txt borrows its source's clock via
    ``timestamps_from`` -- even when the source is not among the loaded keys.

    Regression: the shared async loader ignored ``timestamps_from`` (it only knew a
    hardcoded replacement map), so a channel registered with
    ``register_channel(..., timestamps_from=...)`` failed to load through RawDataset.
    """
    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)  # lidar (own ts) + imu

    # A derived channel: per-frame files, no timestamps.txt of its own.
    vox = seq / "voxel"
    vox.mkdir()
    for i in range(3):
        np.save(vox / f"{i:06d}.npy", np.random.rand(2, 3))
    RawDataset.register_channel(
        seq, "voxel", "npys", timestamps_from="lidar", sources=["lidar"]
    )

    ds = RawDataset(seq, keys=["voxel"])  # source "lidar" deliberately absent
    assert len(ds) == 3
    src = RawDataset(seq, keys=["lidar"])
    np.testing.assert_array_equal(ds.timestamps["voxel"], src.timestamps["lidar"])


# ───────────────────────────────── aliases ───────────────────────────────────


def test_alias_exposes_channel_under_public_name(tmp_path):
    from apairo.core.config import set_alias

    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)  # channels: lidar, imu
    set_alias(seq, "lidar", "points")  # rename the public name

    ds = RawDataset(seq, keys=["points", "imu"])  # request by alias
    assert set(ds.keys) == {"points", "imu"}
    assert "points" in ds.timestamps and "lidar" not in ds.timestamps
    assert set(ds[0].data) <= {"points", "imu"}  # sample exposes the alias


def test_alias_request_by_real_name_speaks_real_name(tmp_path):
    from apairo.core.config import set_alias

    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)
    set_alias(seq, "lidar", "points")

    # asking by the on-disk name works, and the whole downstream speaks that
    # name -- an explicit request is immune to aliases added on a shared dataset
    ds = RawDataset(seq, keys=["lidar"])
    assert ds.keys == ["lidar"]
    assert "lidar" in ds.timestamps and "points" not in ds.timestamps


def test_alias_default_keys_use_public_names(tmp_path):
    from apairo.core.config import set_alias

    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)
    set_alias(seq, "lidar", "points")

    ds = RawDataset(seq)  # keys=None -> all, by public name
    assert ds.available == frozenset({"points", "imu"})


def test_alias_propagates_through_root(tmp_path):
    from apairo.core.config import set_alias

    root = tmp_path / "my_root"
    _make_sequence(root / "seq_a", n_lidar=3)
    _make_sequence(root / "seq_b", n_lidar=2)
    for seq in ("seq_a", "seq_b"):
        set_alias(root / seq, "lidar", "points")

    ds = RawDataset(root, keys=["points"])
    assert ds.keys == ["points"]
    assert len(ds) == 5  # 3 + 2 lidar frames, exposed as points


def test_set_alias_rejects_collision(tmp_path):
    # A colliding alias would make the dataset unloadable, so it is blocked
    # at set time rather than only flagged afterwards.
    from apairo.core.config import set_alias

    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)  # channels: lidar, imu
    set_alias(seq, "lidar", "x")
    with pytest.raises(ValueError):
        set_alias(seq, "imu", "x")  # duplicate of lidar's alias
    with pytest.raises(ValueError):
        set_alias(seq, "imu", "lidar")  # shadows an existing channel name
    set_alias(seq, "lidar", "y")  # re-aliasing the same channel is fine


def test_register_raw_channel_rejects_colliding_alias(tmp_path):
    # register_raw_channel(alias=...) goes through the same guard as set_alias:
    # an alias shadowing another channel's name would make requests ambiguous.
    from apairo.core.config import register_raw_channel

    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)  # channels: lidar, imu
    with pytest.raises(ValueError, match="channel directory name"):
        register_raw_channel(seq, "lidar", "npys", alias="imu")


def test_set_alias_force_reassigns(tmp_path):
    from apairo.core.config import read_config, set_alias

    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)
    set_alias(seq, "lidar", "x")
    displaced = set_alias(seq, "imu", "x", force=True)  # steal it
    assert displaced == ["lidar"]
    ch = read_config(seq)["channels"]
    assert ch["imu"]["alias"] == "x" and "alias" not in ch["lidar"]
    # force still cannot shadow a real directory name
    with pytest.raises(ValueError):
        set_alias(seq, "imu", "lidar", force=True)


# ──────────────────────────── remove_channel ─────────────────────────────────


def test_remove_channel_drops_declaration_keeps_data(tmp_path):
    from apairo.core.config import read_config, remove_channel

    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)  # channels: lidar, imu
    entry = remove_channel(seq, "imu")  # config-only by default

    assert "imu" not in read_config(seq)["channels"]
    assert "lidar" in read_config(seq)["channels"]
    assert entry["kind"] == "raw"  # returns what it removed
    assert (seq / "imu").is_dir()  # data untouched
    assert RawDataset(seq).keys == ["lidar"]  # dataset stops loading it


def test_remove_channel_data_deletes_directory(tmp_path):
    from apairo.core.config import read_config, remove_channel

    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)
    remove_channel(seq, "imu", data=True)

    assert "imu" not in read_config(seq)["channels"]
    assert not (seq / "imu").exists()  # directory removed from disk
    assert (seq / "lidar").is_dir()  # other channels untouched


def test_remove_channel_unknown_raises(tmp_path):
    from apairo.core.config import remove_channel

    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)
    with pytest.raises(KeyError):
        remove_channel(seq, "nope")


def test_remove_channel_no_config_raises(tmp_path):
    from apairo.core.config import remove_channel

    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        remove_channel(tmp_path / "empty", "lidar")


# ─────────────────────────── suffixed sub-channels ───────────────────────────


def _add_suffixed_files(channel_dir, suffix, n):
    for i in range(n):
        np.save(channel_dir / f"{i:06d}_{suffix}.npy", np.random.rand(3))


def test_bootstrap_discovers_suffixed_channel(tmp_path):
    from apairo.core.config import read_config

    seq = tmp_path / "seq_a"
    _make_npys_channel(
        seq, "lidar", [np.random.rand(4, 3) for _ in range(3)], [0.0, 0.1, 0.2]
    )
    _add_suffixed_files(seq / "lidar", "intensity", 3)

    ds = RawDataset(seq, keys=["lidar", "lidar_intensity"])
    assert set(ds.keys) == {"lidar", "lidar_intensity"}

    entry = read_config(seq)["channels"]["lidar_intensity"]
    assert entry["directory"] == "lidar"
    assert entry["suffix"] == "intensity"

    sync = ds.synchronize(reference="lidar")
    expected = np.load(seq / "lidar" / "000000_intensity.npy")
    np.testing.assert_allclose(sync[0].data["lidar_intensity"], expected)


def test_suffixed_channel_shares_source_timestamps(tmp_path):
    seq = tmp_path / "seq_a"
    _make_npys_channel(
        seq, "lidar", [np.random.rand(4, 3) for _ in range(3)], [0.0, 0.1, 0.2]
    )
    _add_suffixed_files(seq / "lidar", "intensity", 3)

    ds = RawDataset(seq, keys=["lidar", "lidar_intensity"])
    np.testing.assert_array_equal(
        ds.timestamps["lidar"], ds.timestamps["lidar_intensity"]
    )


def test_merge_picks_up_suffix_added_after_first_init(tmp_path):
    from apairo.core.config import read_config
    from apairo.dataset.async_layout.dataset import AsyncLayoutDataset

    seq = tmp_path / "seq_a"
    _make_npys_channel(
        seq, "lidar", [np.random.rand(4, 3) for _ in range(3)], [0.0, 0.1, 0.2]
    )
    AsyncLayoutDataset.init(seq)
    assert "lidar_intensity" not in read_config(seq)["channels"]

    _add_suffixed_files(seq / "lidar", "intensity", 3)
    AsyncLayoutDataset.init(seq, merge=True)

    channels = read_config(seq)["channels"]
    assert channels["lidar_intensity"] == {
        "kind": "raw",
        "loader": "npys",
        "directory": "lidar",
        "suffix": "intensity",
    }
    assert channels["lidar"] == {"kind": "raw", "loader": "npys"}  # untouched


def test_remove_suffixed_channel_data_deletes_only_its_files(tmp_path):
    from apairo.core.config import read_config, remove_channel

    seq = tmp_path / "seq_a"
    _make_npys_channel(
        seq, "lidar", [np.random.rand(4, 3) for _ in range(3)], [0.0, 0.1, 0.2]
    )
    _add_suffixed_files(seq / "lidar", "intensity", 3)
    RawDataset(seq, keys=["lidar_intensity"])  # bootstraps .apairo

    remove_channel(seq, "lidar_intensity", data=True)

    assert "lidar_intensity" not in read_config(seq)["channels"]
    assert not list((seq / "lidar").glob("*_intensity.npy"))
    assert (seq / "lidar" / "000000.npy").exists()  # base channel untouched
    assert (seq / "lidar").is_dir()


def test_suffixed_channel_partial_coverage_fails_fast(tmp_path):
    # A suffixed sub-channel borrows the base clock; fewer variant files than
    # base frames must raise at construction, not IndexError deep in _load.
    seq = tmp_path / "seq_a"
    _make_npys_channel(
        seq, "lidar", [np.random.rand(4, 3) for _ in range(3)], [0.0, 0.1, 0.2]
    )
    _add_suffixed_files(seq / "lidar", "intensity", 2)  # 2 variants for 3 frames

    with pytest.raises(ValueError, match="must cover every base frame"):
        RawDataset(seq, keys=["lidar", "lidar_intensity"])


def test_channel_dependents_flags_references(tmp_path):
    from apairo.core.config import (
        channel_dependents,
        read_config,
        register_channel,
    )

    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)
    # a derived channel that borrows lidar's clock and names it a source
    register_channel(seq, "labels", "npys", timestamps_from="lidar", sources=["lidar"])

    channels = read_config(seq)["channels"]
    assert channel_dependents(channels, "lidar") == ["labels"]
    assert channel_dependents(channels, "imu") == []


def test_single_sequence_is_not_root(tmp_path):
    seq = tmp_path / "seq_a"
    _make_sequence(seq, n_lidar=3)
    ds = RawDataset(seq)
    for attr in ("sequences", "sequence_ids"):
        with pytest.raises(AttributeError):
            getattr(ds, attr)


# ─────────────────────────────── root dataset ────────────────────────────────


def test_root_loads_all_sequences(root_dataset):
    root, len_a, len_b = root_dataset
    ds = RawDataset(root)

    assert len(ds.sequences) == 2
    assert len(ds) == len_a + len_b
    assert ds.available == frozenset({"lidar", "imu"})


def test_root_honours_manifest_name_and_order(root_dataset):
    root, _, _ = root_dataset
    ds = RawDataset(root)
    # Manifest declared name "my_raw" and order [seq_b, seq_a] (not sorted).
    assert ds.name == "my_raw"
    assert ds.sequence_ids == ["seq_b", "seq_a"]


def test_root_discovery_without_manifest(tmp_path):
    root = tmp_path / "no_manifest"
    _make_sequence(root / "seq_a", n_lidar=3)
    _make_sequence(root / "seq_b", n_lidar=2)
    ds = RawDataset(root)
    # No manifest -> sorted discovery, name falls back to the directory name.
    assert ds.sequence_ids == ["seq_a", "seq_b"]
    assert ds.name == "no_manifest"


def test_root_flat_indexing(root_dataset):
    root, len_a, len_b = root_dataset
    ds = RawDataset(root)
    assert isinstance(ds[0], Sample)
    assert isinstance(ds[len(ds) - 1], Sample)
    with pytest.raises(IndexError):
        ds[len(ds)]


def test_root_synchronize_concats_per_sequence(root_dataset):
    root, _, _ = root_dataset
    ds = RawDataset(root)
    synced = ds.synchronize(reference="lidar")
    # One synchronous frame per lidar message: 3 (seq_a) + 2 (seq_b).
    assert len(synced) == 5
    sample = synced[0]
    assert {"lidar", "imu"} <= set(sample.data)


def test_root_synchronize_loads_one_channel_of_a_frame(root_dataset):
    # On a root, load(key, k) reaches the sequence that holds frame k.
    root, _, _ = root_dataset
    synced = RawDataset(root).synchronize(reference="lidar")
    for k in range(len(synced)):
        np.testing.assert_array_equal(synced.load("imu", k), synced[k].data["imu"])
    assert len(synced.filter("lidar", lambda x: x.shape == (4, 3))) == 5


def test_root_external_clock_rejected(root_dataset):
    root, _, _ = root_dataset
    ds = RawDataset(root)
    with pytest.raises(ValueError):
        ds.synchronize(reference=np.array([0.0, 0.1]))


class _Doubler(FramePreprocessor):
    output_key = "lidar_x2"
    output_loader = "npys"
    input_keys = ["lidar"]
    timestamps_from = "lidar"
    sources = ["lidar"]

    def __call__(self, sample: Sample) -> np.ndarray:
        return sample.data["lidar"] * 2


def test_run_preprocess_on_root_writes_and_reloads_per_sequence(root_dataset):
    """Regression: run_preprocess on a multi-sequence root used to crash in
    derived_path (``self._sequence_dir`` is unset on a root). It must now route
    each frame to its sub-sequence, write per-sequence files, and register the
    derived channel in every sequence so it reloads (both per sequence and root).
    """
    root, len_a, len_b = root_dataset

    RawDataset.run_preprocess(_Doubler(), root)

    for seq, n_lidar in (("seq_a", 3), ("seq_b", 2)):
        out = root / seq / "lidar_x2"
        assert len(sorted(out.glob("*.npy"))) == n_lidar
        assert (out / "timestamps.txt").exists()
        src = RawDataset(root / seq, keys=["lidar"])
        der = RawDataset(root / seq, keys=["lidar_x2"])
        assert len(der) == n_lidar
        for i in range(n_lidar):
            np.testing.assert_allclose(
                der[i].data["lidar_x2"], src[i].data["lidar"] * 2
            )

    # The derived channel reloads through the root too (available on every seq).
    root_ds = RawDataset(root, keys=["lidar_x2"])
    assert "lidar_x2" in root_ds.available


class _FrameCounter(FramePreprocessor):
    """Stateful: the index of the frame within its sequence."""

    output_key = "frame_no"
    output_loader = "npys"
    input_keys = ["lidar"]
    timestamps_from = "lidar"

    def __init__(self) -> None:
        self.count = 0
        self.starts = 0

    def start_sequence(self) -> None:
        self.count = 0
        self.starts += 1

    def __call__(self, sample: Sample) -> np.ndarray:
        self.count += 1
        return np.array([self.count - 1])


def test_run_preprocess_starts_a_stateful_preprocessor_at_each_sequence(root_dataset):
    """One instance sees a root's sequences one after another: without the
    hook, the second sequence continues the state the first one left."""
    root, _, _ = root_dataset
    counter = _FrameCounter()

    RawDataset.run_preprocess(counter, root)

    assert counter.starts == 2
    for seq, n_lidar in (("seq_a", 3), ("seq_b", 2)):
        der = RawDataset(root / seq, keys=["frame_no"])
        got = [int(der[i].data["frame_no"][0]) for i in range(len(der))]
        assert got == list(range(n_lidar))


class _SequenceLength(SequencePreprocessor):
    output_key = "seq_len"
    output_loader = "npys"
    input_keys = ["lidar"]
    timestamps_from = "lidar"

    def __init__(self) -> None:
        self.starts = 0

    def start_sequence(self) -> None:
        self.starts += 1

    def __call__(self, frames) -> np.ndarray:
        n = sum(1 for _ in frames)
        return np.full((n, 1), n)


def test_run_preprocess_starts_a_sequence_preprocessor_once_per_sequence(root_dataset):
    root, _, _ = root_dataset
    proc = _SequenceLength()
    RawDataset.run_preprocess(proc, root)
    assert proc.starts == 2


# ─────────────────────────────── errors ──────────────────────────────────────


def test_neither_sequence_nor_root(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        RawDataset(empty)


# ─────────────────────────────── format-agnostic (zarr) ──────────────────────


def test_zarr_channel_is_format_agnostic(tmp_path):
    """An async channel stored as zarr loads identically -- the loader, taken
    from channels.yaml, is the only thing that changes (format is orthogonal)."""
    zarr = pytest.importorskip("zarr", reason="zarr not installed")

    seq = tmp_path / "seq_z"
    _make_npys_channel(
        seq, "lidar", [np.random.rand(4, 3) for _ in range(2)], [0.0, 0.1]
    )

    # The channel directory *is* the zarr store; timestamps.txt sits beside it.
    gps = seq / "gps"
    store = zarr.storage.LocalStore(str(gps))
    gps_data = np.random.rand(2, 3)
    arr = zarr.create(
        store=store,
        shape=gps_data.shape,
        dtype=gps_data.dtype,
        zarr_format=2,
        overwrite=True,
    )
    arr[:] = gps_data
    _write_timestamps(gps, [0.0, 0.1])

    _write_channels(seq, {"lidar": "npys", "gps": "zarr"})

    # Detection recognizes the zarr store directory.
    assert _detect_loader(gps) == "zarr"

    ds = RawDataset(seq, keys=["gps"])
    assert ds.available >= frozenset({"gps"})
    # Frame 0 of the gps channel is row 0 of the stored array.
    sample = ds[0]
    np.testing.assert_allclose(sample.data["gps"], gps_data[0])


# ─────────────────────────────── read-only data ──────────────────────────────


def _chmod_tree(path, dir_mode, file_mode):
    for p in [path, *path.rglob("*")]:
        p.chmod(dir_mode if p.is_dir() else file_mode)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission semantics")
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses permissions"
)
def test_bootstrap_read_only_directory(tmp_path, caplog):
    """Loading raw data never requires write access: on a read-only directory
    (shared cluster mount, ro container volume) the bootstrapped config is kept
    in memory instead of being written to .apairo."""
    seq = tmp_path / "seq_ro"
    _make_npys_channel(
        seq, "lidar", [np.random.rand(4, 3) for _ in range(3)], [0.0, 0.1, 0.2]
    )
    _chmod_tree(seq, 0o555, 0o444)
    try:
        with caplog.at_level(logging.WARNING):
            ds = RawDataset(seq)
        assert ds.keys == ["lidar"]
        assert len(ds) == 3
        assert ds[0].data["lidar"].shape == (4, 3)
        assert not (seq / CONFIG_DIR).exists()  # nothing written
        assert "Cannot write the .apairo sidecar" in caplog.text
    finally:
        _chmod_tree(seq, 0o755, 0o644)


# ─────────────────────────────── indexing and repr ───────────────────────────


def test_negative_index_counts_from_the_end(root_dataset):
    root, len_a, len_b = root_dataset
    ds = RawDataset(root)
    n = len_a + len_b
    assert ds[-1].timestamp == ds[n - 1].timestamp
    assert ds[-n].timestamp == ds[0].timestamp
    with pytest.raises(IndexError, match=rf"Index {-n - 1} out of range \[{-n}, {n}\)"):
        ds[-n - 1]


def test_negative_index_through_a_sequence(root_dataset):
    root, len_a, len_b = root_dataset
    seq_b = RawDataset(root).sequences[0]
    assert seq_b[-1].timestamp == seq_b[len_b - 1].timestamp


def test_repr_summarises_without_loading(tmp_path):
    seq = tmp_path / "seq_a"
    n = _make_sequence(seq, n_lidar=3)
    ds = RawDataset(seq, keys=["imu"])
    assert repr(ds) == f"RawDataset(n={n - 3}, keys=['imu'], root={str(seq)!r})"
    assert str(ds) == repr(ds)


def test_repr_counts_sequences_on_a_root(root_dataset):
    root, len_a, len_b = root_dataset
    text = repr(RawDataset(root))
    assert text.startswith(f"RawDataset(n={len_a + len_b}, sequences=2, keys=[")


def test_root_of_declared_only_sequences(tmp_path):
    # A sequence whose only channel is a container file no format detects (an
    # HDF5 recording, split into channels by its declaration) is still a
    # sequence of its root: its apairo.yaml marks it.
    from apairo.core.abstract_loader import AbstractLoader
    from apairo.core.formats import Format, register_format

    class RowsLoader(AbstractLoader):
        def __init__(self, directory, files=None):
            self.rows = np.loadtxt(os.path.join(directory, "rec.rows"), ndmin=2)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            return self.rows[i]

        @property
        def shape(self):
            return self.rows.shape[1:]

    class DeclaredOnly(Format):
        name = "declared_only_rows"
        loader = RowsLoader
        extensions = frozenset({".rows"})
        per_frame = False

        def detect(self, directory):
            return False

    register_format(DeclaredOnly, replace=True)
    root = tmp_path / "root"
    for name in ("demo_a", "demo_b"):
        seq = root / name
        seq.mkdir(parents=True)
        np.savetxt(seq / "rec.rows", np.arange(6.0).reshape(3, 2))
        np.savetxt(seq / "t.stamps", [0.0, 0.1, 0.2])
        (seq / "apairo.yaml").write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "channels": {
                        "rows": {
                            "loader": "declared_only_rows",
                            "directory": ".",
                            "key": {"file": "t.stamps"},
                        }
                    },
                }
            )
        )
    ds = RawDataset(root, keys=["rows"])
    assert ds.sequence_ids == ["demo_a", "demo_b"]
    assert len(ds) == 6


# ── roots: indexing, calibration, manifest, declared containers ──────────────
# (Review 2026-12-09)


def _two_seq_root(tmp_path, lengths=(5, 5)):
    root = tmp_path / "root"
    for n, (name, base) in zip(lengths, (("s1", 100), ("s2", 200)), strict=True):
        _make_npys_channel(
            root / name,
            "lidar",
            [np.array([base + i]) for i in range(n)],
            np.arange(n) * 0.1,
        )
    return root


def test_root_sequence_tuple_index_is_local_to_the_sequence(tmp_path):
    """ds['s2', i] is frame i of s2, as ds.sequence('s2')[i]; negative counts
    from its end. Review 2026-12-09 (CORE-14)."""
    ds = RawDataset(_two_seq_root(tmp_path, (3, 5)))
    assert ds["s2", 3].data["lidar"].tolist() == [203]
    assert ds["s2", -1].data["lidar"].tolist() == [204]
    assert ds["s1", 1].data["lidar"].tolist() == [101]
    with pytest.raises(IndexError):
        ds["s1", 3]


def _tf(x):
    m = np.eye(4)
    m[0, 3] = x
    return m


def test_root_calibration_reads_root_file_and_warns_on_conflict(tmp_path):
    """A calibration.yaml at the root is read; an edge that differs between
    sequences warns instead of the last one silently winning. Review 2026-12-09
    (CORE-17)."""
    from apairo.core.config import register_static_transform

    root = _two_seq_root(tmp_path)
    register_static_transform(root / "s1", "base_link", "lidar", _tf(1.0))
    register_static_transform(root / "s2", "base_link", "lidar", _tf(2.0))
    register_static_transform(root, "base_link", "camera", _tf(5.0))
    ds = RawDataset(root)
    with pytest.warns(UserWarning, match="base_link_to_lidar"):
        cal = ds.calibration
    assert "base_link_to_camera" in cal
    assert ds.sequence_ids == ["s1", "s2"]
    assert ds.sequences[0].calibration.get_tf("lidar", "base_link")[0, 3] == 1.0


def test_init_again_keeps_the_manifest_name(tmp_path, monkeypatch):
    """Re-running init without a name keeps the manifest's name, and from the
    root ('.') defaults to the directory name. Review 2026-12-09 (CORE-03)."""
    root = _two_seq_root(tmp_path)
    RawDataset.init(root, name="campaign_7")
    RawDataset.init(root)
    assert RawDataset(root).name == "campaign_7"
    fresh = tmp_path / "other" / "my_data"
    (tmp_path / "other").mkdir()
    fresh.mkdir()
    for n in ("s1", "s2"):
        _make_npys_channel(fresh / n, "lidar", [np.zeros(1)] * 2, np.arange(2) * 0.1)
    monkeypatch.chdir(fresh)
    RawDataset.init(".")
    assert RawDataset(fresh).name == "my_data"


def test_bootstrap_does_not_overwrite_a_config_written_meanwhile(tmp_path):
    """The bootstrap writes under the lock and re-reads: a channel registered
    by another process during detection survives. Review 2026-12-09 (CORE-08)."""
    seq = tmp_path / "seq"
    _make_npys_channel(seq, "lidar", [np.zeros(2)] * 3, np.arange(3) * 0.1)

    class Slow(RawDataset):
        def _bootstrap_config(self, d):
            cfg = super()._bootstrap_config(d)
            write_config(
                d,
                {
                    "version": 1,
                    "channels": {
                        **cfg["channels"],
                        "ground": {"loader": "npys", "kind": "raw"},
                    },
                },
            )
            return cfg

    Slow(seq)
    assert (
        "ground"
        in yaml.safe_load((seq / CONFIG_DIR / "channels.yaml").read_text())["channels"]
    )


def test_root_of_declared_containers_loads_every_demonstration(tmp_path):
    """A root whose demonstrations are bare .h5 folders loads them all with an
    external declare=, whether or not one was opened alone before. Review
    2026-12-09 (CORE-35)."""
    import shutil
    from pathlib import Path

    mini = next((Path(__file__).parent.parent / "assets/mini_reassemble").glob("*.h5"))
    demos = tmp_path / "demos"
    for n in ("demo-a", "demo-b", "demo-c"):
        (demos / n).mkdir(parents=True)
        shutil.copy(mini, demos / n / f"{n}.h5")
    RawDataset(demos / "demo-a", declare="reassemble", keys=["force"])
    ds = RawDataset(demos, declare="reassemble", keys=["force"])
    assert ds.sequence_ids == ["demo-a", "demo-b", "demo-c"]
    assert not (demos / CONFIG_DIR / "channels.yaml").exists()


def _suffixed_sequence(seq):
    from apairo.core.config import register_raw_channel

    d = seq / "velodyne"
    d.mkdir(parents=True)
    for i in range(2):
        for tag in ("", "_intensity", "_raw_intensity"):
            np.save(d / f"{i:06d}{tag}.npy", np.zeros(3, np.float32))
    np.savetxt(d / "timestamps.txt", np.arange(2.0))
    register_raw_channel(seq, "velodyne", "npys")
    register_raw_channel(
        seq, "velodyne_intensity", "npys", directory="velodyne", suffix="intensity"
    )
    register_raw_channel(
        seq,
        "velodyne_raw_intensity",
        "npys",
        directory="velodyne",
        suffix="raw_intensity",
    )
    return d


def test_purge_of_a_suffixed_channel_keeps_what_it_does_not_own(tmp_path):
    """Review 2026-12-09: purging ``intensity`` removes only its own frames, not
    ``raw_intensity`` frames not a sibling whose suffix ends the same way."""
    from apairo.core.config import remove_channel

    d = _suffixed_sequence(tmp_path / "seq")
    remove_channel(tmp_path / "seq", "velodyne_intensity", data=True)
    left = sorted(p.name for p in d.iterdir())
    assert "000000_intensity.npy" not in left
    assert "000000_raw_intensity.npy" in left


def test_purge_of_a_base_channel_refuses_while_suffixed_ones_share_it(tmp_path):
    """Review 2026-12-09: purging a base channel must not delete the files of the
    suffixed sub-channels declared in its directory; it refuses and names them."""
    from apairo.core.config import channel_dependents, read_config, remove_channel

    seq = tmp_path / "seq"
    d = _suffixed_sequence(seq)
    channels = read_config(seq)["channels"]
    assert channel_dependents(channels, "velodyne") == [
        "velodyne_intensity",
        "velodyne_raw_intensity",
    ]
    with pytest.raises(ValueError, match="velodyne_intensity"):
        remove_channel(seq, "velodyne", data=True)
    assert (d / "000000_intensity.npy").exists()
    assert "velodyne" in read_config(seq)["channels"]


def test_root_with_stray_folder_of_files_stays_a_root(tmp_path):
    """Review 2026-12-09 (core-datasets#7): a folder of files beside the
    sequences does not turn the root into a sequence nor write a channels.yaml."""
    root = tmp_path / "root"
    _make_sequence(root / "seq_a", n_lidar=3)
    _make_sequence(root / "seq_b", n_lidar=2)
    (root / "calib").mkdir()
    np.save(root / "calib" / "K.npy", np.eye(3))
    ds = RawDataset(root)
    assert len(ds.sequences) == 2
    assert not (root / CONFIG_DIR / "channels.yaml").exists()


def _root_with_crossed_rates(root):
    for name, (p_lidar, p_cam) in {"s1": (0.10001, 0.1), "s2": (0.1, 0.10001)}.items():
        seq = root / name
        n = 50
        _make_npys_channel(
            seq, "lidar", [np.zeros(1)] * n, 100 + np.arange(n) * p_lidar
        )
        _make_npys_channel(
            seq, "camera", [np.zeros(1)] * n, 100.03 + np.arange(n) * p_cam
        )
        _write_channels(seq, {"lidar": "npys", "camera": "npys"})


def test_root_synchronize_warns_when_default_references_differ(tmp_path):
    """Review 2026-12-09, relecture 0.11.1: each sequence keeps its own default
    reference (the 0.11.0 rule), and one warning says to pass reference=."""
    _root_with_crossed_rates(tmp_path / "root")
    with pytest.warns(UserWarning, match="reference=") as caught:
        view = RawDataset(tmp_path / "root").synchronize()
    assert [v.reference for v in view.datasets] == ["lidar", "camera"]
    assert len([w for w in caught if "reference=" in str(w.message)]) == 1


def test_a_listed_sequence_missing_on_disk_is_a_config_error(root_dataset):
    """Review 2026-12-09: a listed but absent sequence was skipped silently."""
    from apairo.core.config import ConfigError

    root = root_dataset[0] if isinstance(root_dataset, tuple) else root_dataset
    _write_manifest(root, "x", ["seq_a", "seq_b", "ghost"])
    with pytest.raises(ConfigError, match="ghost"):
        RawDataset(root)


def test_declared_sequence_with_nested_channel_groups_is_a_sequence(tmp_path):
    """Review 2026-12-09, relecture 0.11.1: channel groups (camera/left) under a
    sequence whose apairo.yaml points into them are channels, not sequences."""
    seq = tmp_path / "nested"
    t = np.arange(4) * 0.1
    for name in ("camera/left", "camera/right", "lidar/top", "lidar/front", "imu"):
        _make_npys_channel(seq, name, [np.full(2, float(i)) for i in range(4)], t)
    (seq / "apairo.yaml").write_text(
        "version: 1\n"
        "channels:\n"
        "  cam_left: {loader: npys, directory: camera/left}\n"
        "  cam_right: {loader: npys, directory: camera/right}\n"
        "  lidar_top: {loader: npys, directory: lidar/top}\n"
        "  lidar_front: {loader: npys, directory: lidar/front}\n"
    )
    ds = RawDataset(seq)
    assert not ds._is_root
    assert {"cam_left", "cam_right", "lidar_top", "lidar_front"} <= set(ds.keys)
    assert not (seq / "camera" / CONFIG_DIR).exists()
    assert not (seq / "lidar" / CONFIG_DIR).exists()


def test_manifest_sequences_filter_the_root(root_dataset):
    """Review 2026-12-09, relecture 0.11.1: `sequences` in dataset.yaml filters
    the root, as in 0.11.0; only `apairo check` reports an unlisted folder."""
    import warnings

    root, _, len_b = root_dataset
    _write_manifest(root, "x", ["seq_b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds = RawDataset(root)
    assert [s.name for s in ds.sequences] == ["seq_b"]
    assert len(ds) == len_b

    from apairo.core.config import verify_manifest

    assert any("'seq_a' is on disk but not listed" in i for i in verify_manifest(root))


def test_root_synchronize_same_default_reference_does_not_warn(tmp_path):
    """Review 2026-12-09, relecture 0.11.1: no warning when every sequence
    picks the same reference, nor when reference= is given."""
    _root_with_crossed_rates(tmp_path / "root")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        view = RawDataset(tmp_path / "root").synchronize(reference="lidar")
    assert [v.reference for v in view.datasets] == ["lidar", "lidar"]


def test_verify_manifest_checks_sequences(root_dataset):
    """Review 2026-12-09: verify_manifest looked at nothing of `sequences`."""
    from apairo.core.config import verify_manifest

    root = root_dataset[0] if isinstance(root_dataset, tuple) else root_dataset
    _write_manifest(root, "x", ["seq_b", "ghost"])
    issues = " ".join(verify_manifest(root))
    assert "'ghost' is listed but is not a directory" in issues
    assert "'seq_a' is on disk but not listed" in issues
    _write_manifest(root, "x", [0, 1])
    assert "must be a list of directory names" in " ".join(verify_manifest(root))


def test_a_sequence_of_a_root_applies_the_roots_transforms(tmp_path):
    """CH-17, review of 2026-12-23: ds[id, i], documented as ds.sequence(id)[i],
    applied the root's steps and ds.sequence(id)[i] did not."""
    for s in range(2):
        d = tmp_path / f"s{s}" / "a"
        d.mkdir(parents=True)
        for i in range(3):
            np.save(d / f"{i:06d}.npy", np.array([10.0 * s + i]))
        np.savetxt(d / "timestamps.txt", np.arange(3.0))
    ds = RawDataset(tmp_path).transform("a", lambda x: -x, in_place=False)
    view = ds.sequence("s1")
    assert len(view) == 3
    assert [s.data["a"][0] for s in view] == [-10.0, -11.0, -12.0]
    assert view[-1].data["a"][0] == ds["s1", -1].data["a"][0] == -12.0
