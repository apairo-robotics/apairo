"""``run_preprocess(..., sync=...)``: inputs on different clocks.

The expected values are computed by hand from the clocks below, and every output
is read back from disk by a dataset opened afresh.

    lidar  100.0  100.1  100.2  100.3  100.4  100.5     row i holds i
    pose   99.99  100.11        100.29        100.52    row j holds 10 (j + 1)

With ``nearest`` and a 25 ms tolerance, lidar rows 0, 1, 3 and 5 have a pose
(rows 0, 1, 2, 3); rows 2 and 4 have none closer than 90 ms and are dropped.
"""

from collections.abc import Iterator

import numpy as np
import pytest

from apairo.core.config import (
    channel_dependents,
    read_config,
    verify_config,
    write_config,
)
from apairo.core.interpolator import Interpolator
from apairo.core.preprocessor import FramePreprocessor, SequencePreprocessor
from apairo.core.sample import Sample
from apairo.dataset.raw import RawDataset
from apairo.preprocess import Convert

LIDAR = np.array([100.0, 100.1, 100.2, 100.3, 100.4, 100.5])
POSE = np.array([99.99, 100.11, 100.29, 100.52])
SYNC = {"reference": "lidar", "method": "nearest", "tolerance": 0.025}
KEPT = [100.0, 100.1, 100.3, 100.5]
SUMS = [0 + 10.0, 1 + 20.0, 3 + 30.0, 5 + 40.0]


class _Sum(FramePreprocessor):
    output_key = "sum"
    output_loader = "npys"
    input_keys = ["lidar", "pose"]
    timestamps_from = "pose"  # not the reference: must not be recorded as shared
    sources = ["lidar", "pose"]
    calls = 0

    def __call__(self, sample: Sample) -> np.ndarray:
        type(self).calls += 1
        assert set(sample.data) == {"lidar", "pose"}
        return sample.data["lidar"] + sample.data["pose"]


class _SeqSum(SequencePreprocessor):
    output_key = "seqsum"
    input_keys = ["lidar", "pose"]

    def __init__(self, keep: int | None = None) -> None:
        self.keep = keep

    def __call__(self, frames: Iterator[Sample]) -> np.ndarray:
        rows = [s.data["lidar"] + s.data["pose"] for s in frames]
        return np.stack(rows[: self.keep])


class _Linear(Interpolator):
    """``gain`` times the linear interpolation."""

    def __init__(self, gain: float = 1.0) -> None:
        self.gain = gain

    def __call__(self, t, t0, v0, t1, v1):
        return self.gain * (v0 + (v1 - v0) * (t - t0) / (t1 - t0))


def _first_event(channel_ts, ref_ts):
    """A custom matcher: always event 0."""
    return np.zeros(len(ref_ts), dtype=int)


def _channel(seq, name, clock, value):
    d = seq / name
    d.mkdir(parents=True, exist_ok=True)
    for i in range(len(clock)):
        np.save(d / f"{i:06d}.npy", np.full(3, value(i), np.float64))
    np.savetxt(d / "timestamps.txt", clock)


def _sequence(seq, *, shift=0.0, pose=POSE, camera=None, extra=None):
    _channel(seq, "lidar", LIDAR + shift, lambda i: i)
    _channel(seq, "pose", np.asarray(pose) + shift, lambda j: 10 * (j + 1))
    channels = {
        "lidar": {"kind": "raw", "loader": "npys"},
        "pose": {"kind": "raw", "loader": "npys"},
    }
    if camera is not None:
        _channel(seq, "camera", camera, lambda k: 1000 + k)
        channels["camera"] = {"kind": "raw", "loader": "npys"}
    for name, fields in (extra or {}).items():
        channels[name].update(fields)
    write_config(seq, {"version": 1, "channels": channels})
    return seq


def _read(seq, key):
    ds = RawDataset(seq, keys=[key])
    return [float(ds[i].data[key][0]) for i in range(len(ds))], ds.timestamps[key]


def _entry(seq, key="sum"):
    return read_config(seq)["channels"][key]


@pytest.fixture
def seq(tmp_path):
    return _sequence(tmp_path / "seq")


# ─────────────────────────── values, numbering, clock ─────────────────────────


def test_dropped_frames_leave_a_gap_not_a_shift(seq):
    RawDataset.run_preprocess(_Sum(), seq, sync=SYNC)
    values, clock = _read(seq, "sum")
    assert values == SUMS
    np.testing.assert_array_equal(clock, KEPT)
    assert sorted(p.name for p in (seq / "sum").glob("*.npy")) == [
        f"{i:06d}.npy" for i in range(4)
    ]


def test_the_output_synchronizes_back_onto_its_reference(seq):
    RawDataset.run_preprocess(_Sum(), seq, sync=SYNC)
    ds = RawDataset(seq, keys=["lidar", "sum"])
    back = ds.synchronize(reference="lidar", tolerance=0.0)
    rows = [(float(s.data["lidar"][0]), float(s.data["sum"][0])) for s in back]
    assert rows == list(zip([0.0, 1.0, 3.0, 5.0], SUMS, strict=True))


@pytest.mark.parametrize("fmt", ["npys", "npy", "csv"])
def test_every_kind_of_format_keeps_the_clock(seq, fmt):
    RawDataset.run_preprocess(_Sum(), seq, sync=SYNC, output_format=fmt)
    values, clock = _read(seq, "sum")
    assert values == SUMS
    np.testing.assert_array_equal(clock, KEPT)


@pytest.mark.parametrize("fmt", ["npys", "npy"])
def test_a_sequence_preprocessor_sees_the_synchronized_frames(seq, fmt):
    RawDataset.run_preprocess(_SeqSum(), seq, sync=SYNC, output_format=fmt)
    values, clock = _read(seq, "seqsum")
    assert values == SUMS
    np.testing.assert_array_equal(clock, KEPT)


@pytest.mark.parametrize("fmt", ["npys", "npy"])
def test_a_sequence_output_of_another_length_is_refused(seq, fmt):
    with pytest.raises(ValueError, match="returned 2 rows for key 'seqsum'"):
        RawDataset.run_preprocess(_SeqSum(2), seq, sync=SYNC, output_format=fmt)
    assert not (seq / "seqsum").exists()
    assert "seqsum" not in read_config(seq)["channels"]


def test_the_reference_need_not_be_an_input(tmp_path):
    """camera ticks 100.12 and 100.31: 'previous' takes lidar rows 1 and 3, pose
    rows 1 (100.11) and 2 (100.29)."""
    seq = _sequence(tmp_path / "seq", camera=[100.12, 100.31])
    RawDataset.run_preprocess(_Sum(), seq, sync={"reference": "camera"})
    values, clock = _read(seq, "sum")
    assert values == [1 + 20.0, 3 + 30.0]
    np.testing.assert_array_equal(clock, [100.12, 100.31])


def test_a_single_input_can_be_resampled(seq):
    """Convert declares timestamps_from = its source, which no longer holds."""
    prep = Convert("pose", to="npy", output_key="pose_at_lidar")
    RawDataset.run_preprocess(prep, seq, sync=SYNC)
    values, clock = _read(seq, "pose_at_lidar")
    assert values == [10.0, 20.0, 30.0, 40.0]
    np.testing.assert_array_equal(clock, KEPT)
    assert "timestamps_from" not in _entry(seq, "pose_at_lidar")


def test_an_interpolated_input(seq):
    """Tick 100.2 lies halfway between poses 100.11 (20) and 100.29 (30); 100.0
    is 1/12 of the way from 99.99 (10) to 100.11 (20)."""
    RawDataset.run_preprocess(
        _Sum(), seq, sync={"reference": "lidar", "method": {"pose": _Linear()}}
    )
    values, clock = _read(seq, "sum")
    np.testing.assert_array_equal(clock, LIDAR)
    assert values[2] == pytest.approx(2 + 25.0)
    assert values[0] == pytest.approx(0 + 10.0 + 10.0 / 12)


def test_a_declared_latency_is_applied_once(tmp_path):
    seq = _sequence(tmp_path / "seq", extra={"lidar": {"latency": 0.01}})
    # lidar at 99.99, 100.09, 100.19, 100.29, 100.39, 100.49
    RawDataset.run_preprocess(_Sum(), seq, sync={**SYNC, "tolerance": 0.021})
    values, clock = _read(seq, "sum")
    assert values == [10.0, 21.0, 33.0]
    np.testing.assert_allclose(clock, [99.99, 100.09, 100.29], atol=1e-9)


# ──────────────────────────────── provenance ─────────────────────────────────


def test_the_parameters_are_recorded(seq):
    RawDataset.run_preprocess(_Sum(), seq, sync=SYNC)
    entry = _entry(seq)
    assert entry["sync"]["reference"] == "lidar"
    assert entry["sync"]["method"] == {"lidar": "nearest", "pose": "nearest"}
    assert entry["sync"]["tolerance"] == {"lidar": 0.025, "pose": 0.025}
    assert entry["sync"]["sources"]["lidar"]["frames"] == 6
    assert entry["sync"]["sources"]["pose"]["frames"] == 4
    assert entry["sources"] == ["lidar", "pose"]
    # The reference's clock has 6 stamps, the output 4: it is not shared.
    assert "timestamps_from" not in entry
    assert verify_config(seq) == []


def test_the_clock_is_shared_when_no_frame_is_dropped(seq):
    sync = {**SYNC, "tolerance": None}
    RawDataset.run_preprocess(_Sum(), seq, sync=sync)
    assert _entry(seq)["timestamps_from"] == "lidar"
    np.testing.assert_array_equal(_read(seq, "sum")[1], LIDAR)


def test_an_interpolator_is_recorded_with_its_parameters(seq):
    sync = {"reference": "lidar", "method": {"pose": _Linear(2.0)}}
    RawDataset.run_preprocess(_Sum(), seq, sync=sync)
    spec = _entry(seq)["sync"]["method"]["pose"]
    assert spec["path"].endswith("test_preprocess_sync:_Linear")
    assert spec["state"] == {"gain": 2.0}


def test_channels_are_recorded_under_their_real_names(tmp_path):
    seq = _sequence(tmp_path / "seq")
    config = read_config(seq)
    (seq / "lidar").rename(seq / "ouster")
    config["channels"]["ouster"] = {**config["channels"].pop("lidar"), "alias": "lidar"}
    write_config(seq, config)
    RawDataset.run_preprocess(_Sum(), seq, sync=SYNC)
    assert _read(seq, "sum")[0] == SUMS
    assert _entry(seq)["sync"]["reference"] == "ouster"
    assert set(_entry(seq)["sync"]["sources"]) == {"ouster", "pose"}


def test_removing_a_synchronized_channel_warns_of_its_dependents(tmp_path):
    seq = _sequence(tmp_path / "seq", camera=[100.12, 100.31])
    RawDataset.run_preprocess(_Sum(), seq, sync={"reference": "camera"})
    assert channel_dependents(read_config(seq)["channels"], "camera") == ["sum"]


def test_a_declaration_may_not_claim_a_synchronization(seq):
    (seq / "apairo.yaml").write_text(
        "version: 1\nchannels:\n  pose:\n    sync: {reference: lidar}\n"
    )
    with pytest.raises(ValueError, match="machine provenance.*sync"):
        RawDataset(seq)


# ───────────────────────── reuse, overwrite, staleness ────────────────────────


def _runs(seq, sync, **kwargs):
    """How many frames a run computed."""
    before = _Sum.calls
    RawDataset.run_preprocess(_Sum(), seq, sync=sync, **kwargs)
    return _Sum.calls - before


def test_an_existing_output_is_protected(seq):
    assert _runs(seq, SYNC) == 4
    with pytest.raises(FileExistsError, match="'sum' already exists"):
        _runs(seq, {**SYNC, "tolerance": None})
    assert _read(seq, "sum")[0] == SUMS
    assert _runs(seq, {**SYNC, "tolerance": None}, overwrite=True) == 6
    assert len(_read(seq, "sum")[0]) == 6


def test_reuse_skips_the_same_synchronization(seq):
    _runs(seq, SYNC)
    assert _runs(seq, SYNC, reuse=True) == 0
    # The same parameters, written another way.
    same = {
        "reference": "lidar",
        "method": {"lidar": "nearest", "pose": "nearest"},
        "tolerance": {"lidar": 0.025, "pose": 0.025},
    }
    assert _runs(seq, same, reuse=True) == 0


@pytest.mark.parametrize(
    "change",
    [
        {"tolerance": 0.015},
        {"tolerance": {"pose": 0.025}, "method": "previous"},
        {"reference": "pose"},
    ],
)
def test_reuse_recomputes_when_a_parameter_changes(seq, change):
    _runs(seq, SYNC)
    old = _entry(seq)["recipe"]
    assert _runs(seq, {**SYNC, **change}, reuse=True) > 0
    assert _entry(seq)["recipe"] != old


def test_reuse_sees_an_interpolator_parameter(seq):
    def sync(gain):
        return {"reference": "lidar", "method": {"pose": _Linear(gain)}}

    _runs(seq, sync(1.0))
    assert _runs(seq, sync(1.0), reuse=True) == 0
    assert _runs(seq, sync(2.0), reuse=True) == 6
    assert _read(seq, "sum")[0][2] == pytest.approx(2 + 50.0)


def test_reuse_recomputes_when_a_clock_changed(seq):
    _runs(seq, SYNC)
    # Pose 1 now belongs to lidar row 2 (100.2), and row 1 loses it.
    np.savetxt(seq / "pose" / "timestamps.txt", [99.99, 100.19, 100.29, 100.52])
    assert _runs(seq, SYNC, reuse=True) == 4
    values, clock = _read(seq, "sum")
    assert values == [10.0, 22.0, 33.0, 45.0]
    np.testing.assert_array_equal(clock, [100.0, 100.2, 100.3, 100.5])
    assert _runs(seq, SYNC, reuse=True) == 0


def test_the_recipe_without_sync_is_unchanged():
    """Outputs written before sync= existed must stay reusable."""
    from apairo.preprocess.runner import _recipe_key

    assert _recipe_key(_Sum()) == _recipe_key(_Sum(), None, None)
    assert _recipe_key(_Sum()) != _recipe_key(_Sum(), None, {"reference": "lidar"})


# ─────────────────────────── a root of several sequences ──────────────────────


def test_each_sequence_of_a_root_keeps_its_own_clock(tmp_path):
    root = tmp_path / "root"
    a = _sequence(root / "seq_a")
    # 1000 s later, and its last pose is missing: lidar row 5 is dropped too.
    b = _sequence(root / "seq_b", shift=1000.0, pose=POSE[:3])
    RawDataset.run_preprocess(_Sum(), root, sync=SYNC)

    assert _read(a, "sum")[0] == SUMS
    np.testing.assert_array_equal(_read(a, "sum")[1], KEPT)
    assert _read(b, "sum")[0] == SUMS[:3]
    np.testing.assert_allclose(_read(b, "sum")[1], np.array(KEPT[:3]) + 1000.0)
    assert _entry(a)["sync"]["sources"] != _entry(b)["sync"]["sources"]
    assert _entry(a)["recipe"] == _entry(b)["recipe"]
    assert len(RawDataset(root, keys=["sum"])) == 7

    # One sequence's clock changes: the output is stale.
    assert _runs(root, SYNC, reuse=True) == 0
    np.savetxt(b / "pose" / "timestamps.txt", POSE[:3] + 1000.001)
    assert _runs(root, SYNC, reuse=True) == 7


def test_a_sequence_without_any_match_is_refused_before_writing(tmp_path):
    root = tmp_path / "root"
    a = _sequence(root / "seq_a")
    _sequence(root / "seq_b", pose=POSE + 50.0)
    with pytest.raises(ValueError, match="in 'seq_b', no frame of the reference"):
        RawDataset.run_preprocess(_Sum(), root, sync=SYNC)
    assert not (a / "sum").exists()


# ─────────────────────────────── a view as sync= ──────────────────────────────


def test_a_view_gives_the_same_output_as_its_parameters(seq):
    ds = RawDataset(seq, keys=["lidar", "pose"])
    ds.run_preprocess(_Sum(), sync=ds.synchronize(**SYNC))
    assert _read(seq, "sum")[0] == SUMS
    np.testing.assert_array_equal(_read(seq, "sum")[1], KEPT)
    assert _runs(seq, SYNC, reuse=True) == 0


def test_a_persisted_view(seq):
    RawDataset(seq, keys=["lidar", "pose"]).synchronize(**SYNC).persist("v")
    view = RawDataset(seq).load_view("v")
    RawDataset.run_preprocess(_Sum(), seq, sync=view)
    assert _read(seq, "sum")[0] == SUMS


def test_a_channel_of_the_view_that_is_not_an_input_still_drops_frames(tmp_path):
    """camera only covers lidar rows 0 and 1, and the view keeps those."""
    seq = _sequence(tmp_path / "seq", camera=[100.0, 100.1])
    ds = RawDataset(seq, keys=["lidar", "pose", "camera"])
    ds.run_preprocess(_Sum(), sync=ds.synchronize(**SYNC))
    assert _read(seq, "sum")[0] == SUMS[:2]
    assert "camera" in _entry(seq)["sync"]["method"]


def test_a_view_over_a_root(tmp_path):
    root = tmp_path / "root"
    _sequence(root / "seq_a")
    b = _sequence(root / "seq_b", shift=1000.0)
    ds = RawDataset(root, keys=["lidar", "pose"])
    ds.run_preprocess(_Sum(), sync=ds.synchronize(**SYNC))
    assert _read(b, "sum")[0] == SUMS

    one = ds.sequences[0].synchronize(**SYNC)
    with pytest.raises(ValueError, match="does not cover the sequences"):
        ds.run_preprocess(_Sum(), sync=one, overwrite=True)
    assert _read(b, "sum")[0] == SUMS


def test_a_view_made_before_the_data_changed_is_refused(seq):
    view = RawDataset(seq, keys=["lidar", "pose"]).synchronize(**SYNC)
    np.savetxt(seq / "pose" / "timestamps.txt", POSE + 0.05)
    with pytest.raises(ValueError, match="does not match what its parameters"):
        RawDataset.run_preprocess(_Sum(), seq, sync=view)
    assert not (seq / "sum").exists()


# ───────────────────────────────── refusals ──────────────────────────────────


@pytest.mark.parametrize(
    "step",
    [
        lambda v: v.filter(lambda s: True),
        lambda v: v.select(["lidar", "pose"]),
        lambda v: v.cache(),
        lambda v: v.concat(v),
    ],
    ids=["filter", "select", "cache", "concat"],
)
def test_a_step_on_top_of_the_view_is_refused(seq, step):
    view = RawDataset(seq, keys=["lidar", "pose"]).synchronize(**SYNC)
    with pytest.raises(TypeError, match="A step on top of the view"):
        RawDataset.run_preprocess(_Sum(), seq, sync=step(view))
    assert not (seq / "sum").exists()


@pytest.mark.parametrize("of_root", [False, True])
def test_a_transform_on_the_view_is_refused(tmp_path, of_root):
    seq = _sequence(tmp_path / "root" / "seq")
    where = seq.parent if of_root else seq
    view = RawDataset(where, keys=["lidar", "pose"]).synchronize(**SYNC)
    view = view.transform("lidar", np.negative, in_place=False)
    with pytest.raises(ValueError, match="transform steps registered"):
        RawDataset.run_preprocess(_Sum(), where, sync=view)
    assert not (seq / "sum").exists()


@pytest.mark.parametrize("given", ["none", "external", "external view"])
def test_the_reference_must_be_a_named_channel(seq, given):
    sync = {**SYNC, "reference": None if given == "none" else LIDAR}
    if given == "external view":
        sync = RawDataset(seq, keys=["lidar", "pose"]).synchronize(**sync)
    with pytest.raises(ValueError, match="name of a reference channel"):
        RawDataset.run_preprocess(_Sum(), seq, sync=sync)
    assert not (seq / "sum").exists()


def test_a_matcher_that_cannot_be_named_is_refused(seq):
    sync = {"reference": "lidar", "method": {"pose": lambda ts, ref: ref * 0}}
    with pytest.raises(ValueError, match="'pose' cannot be recorded"):
        RawDataset.run_preprocess(_Sum(), seq, sync=sync)

    class _Local(_Linear):
        pass

    sync = {"reference": "lidar", "method": {"pose": _Local()}}
    with pytest.raises(ValueError, match="'pose' cannot be recorded"):
        RawDataset.run_preprocess(_Sum(), seq, sync=sync)
    assert not (seq / "sum").exists()


def test_a_custom_matcher_with_a_name_is_accepted(seq):
    sync = {"reference": "lidar", "method": {"pose": _first_event}}
    RawDataset.run_preprocess(_Sum(), seq, sync=sync)
    assert _read(seq, "sum")[0] == [10.0 + i for i in range(6)]
    assert _entry(seq)["sync"]["method"]["pose"]["path"].endswith(":_first_event")

    # Reloaded from a persisted view, only its name is left.
    ds = RawDataset(seq, keys=["lidar", "pose"])
    ds.synchronize(**sync).persist("custom")
    with pytest.raises(ValueError, match="no longer holds"):
        ds.run_preprocess(_Sum(), sync=ds.load_view("custom"), overwrite=True)


def test_an_unknown_parameter_is_refused(seq):
    with pytest.raises(ValueError, match="not tolerence"):
        RawDataset.run_preprocess(
            _Sum(), seq, sync={"reference": "lidar", "tolerence": 1}
        )


def test_a_synchronous_dataset_has_nothing_to_synchronize(tmp_path):
    from apairo.dataset import SemanticKittiDataset

    with pytest.raises(ValueError, match="SemanticKittiDataset is synchronous"):
        SemanticKittiDataset.run_preprocess(_Sum(), tmp_path, sync=SYNC)


def test_the_output_may_not_be_a_synchronized_channel(tmp_path):
    class _Camera(_Sum):
        output_key = "camera"

    seq = _sequence(tmp_path / "seq", camera=[100.12, 100.31])
    config = read_config(seq)
    config["channels"]["camera"]["kind"] = "preprocess"
    write_config(seq, config)
    with pytest.raises(ValueError, match="'camera' is also its own input"):
        RawDataset.run_preprocess(
            _Camera(), seq, sync={"reference": "camera"}, overwrite=True
        )
    assert len(_read(seq, "camera")[0]) == 2


def test_different_clocks_without_sync_point_at_it(seq):
    with pytest.raises(ValueError, match="sync={'reference': 'lidar'"):
        RawDataset.run_preprocess(_Sum(), seq)
