"""inference(): the chain of a dataset as deployed, and .on(): on another source.

The chain is read back from how the dataset was built. inference(outputs)
keeps what the outputs need, removes training-only steps, keeps frame filters
on the original data and drops caches and repeats. on(source) calls every
operation again on a new source -- the same frames, read from disk or from a
stream, must give the same outputs.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest

from apairo.core import AbstractDataset, Compose, Sample
from apairo.core.chain import InferenceView, load_chain, step_io
from apairo.core.filtered_view import FilteredView
from apairo.core.interpolator import Interpolator
from apairo.dataset.raw import RawDataset
from apairo.dataset.stream import StreamDataset

# ------------------------------------------------------------------ steps


class Scale:
    def __init__(self, k: float) -> None:
        self.k = k

    def __call__(self, x):
        return x * self.k


class Shift:
    """An augmentation: removed by inference()."""

    inference = False

    def __call__(self, x):
        return x + 1000.0


class Model:
    """A sample-level step that declares what it reads and writes."""

    input_keys = ["lidar"]
    output_keys = ["pred"]

    def __call__(self, s: Sample) -> Sample:
        s.data["pred"] = float(np.asarray(s.data["lidar"]).sum())
        return s


class Stack:
    """A window reducer: sums the window's lidar into the anchor's."""

    input_keys = ["lidar"]
    output_keys = ["lidar"]

    def __call__(self, samples):
        anchor = samples[-1]
        data = dict(anchor.data)
        data["lidar"] = sum(np.asarray(s.data["lidar"]) for s in samples)
        return Sample(data=data, timestamp=anchor.timestamp)


class Undeclared:
    def __call__(self, samples):
        return samples[-1]


class Lerp(Interpolator):
    def __call__(self, t, t0, v0, t1, v1):
        a = (t - t0) / (t1 - t0)
        return (1 - a) * v0 + a * v1


def opaque(s: Sample) -> Sample:
    return s


def label(x):
    return x * 2


# ------------------------------------------------------------------- data

LIDAR_T = np.arange(6) * 0.1
POSE_T = LIDAR_T + 0.01


def _lidar(i: int) -> np.ndarray:
    return np.full(2, float(i))


def _stream(n: int = 6, offset: float = 0.0) -> StreamDataset:
    t = np.arange(n) * 0.1 + offset
    return StreamDataset(
        {
            "lidar": (t, [_lidar(i) for i in range(n)]),
            "pose": (t + 0.01, [np.full(2, 10.0 + i) for i in range(n)]),
            "gt": (t, [np.full(2, -1.0) for _ in range(n)]),
        }
    )


def _channel(seq, name, stamps, values):
    d = seq / name
    d.mkdir(parents=True)
    for i, v in enumerate(values):
        np.save(d / f"{i:06d}.npy", v)
    np.savetxt(d / "timestamps.txt", stamps, fmt="%.6f")


@pytest.fixture
def raw(tmp_path):
    """Two sequences holding the same frames as _stream()."""
    for name in ("s1", "s2"):
        seq = tmp_path / name
        _channel(seq, "lidar", 100 + LIDAR_T, [_lidar(i) for i in range(6)])
        _channel(seq, "pose", 100 + POSE_T, [np.full(2, 10.0 + i) for i in range(6)])
        _channel(seq, "gt", 100 + LIDAR_T, [np.full(2, -1.0) for _ in range(6)])
    return RawDataset(tmp_path, keys=["lidar", "pose", "gt"])


@pytest.fixture
def train():
    ds = _stream().synchronize(reference="lidar")
    ds = ds.transform("lidar", Compose([Scale(2.0), Shift()]), in_place=False)
    ds = ds.transform("gt", label, output="gt2", in_place=False)
    return ds.transform(Model(), in_place=False)


@pytest.fixture(autouse=True)
def _no_in_place_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        yield


def _values(ds, key="pred"):
    return [ds[i].data[key] for i in range(len(ds))]


# ---------------------------------------------------------------- pruning


def test_removes_augmentations_and_keeps_the_rest(train):
    view = train.inference(["pred"])
    assert isinstance(view, InferenceView)
    # Scale(2) kept, Shift removed: pred = 2 * (i + i)
    assert _values(view) == [4.0 * i for i in range(1, 6)]
    assert _values(train)[0] != _values(view)[0]


def test_samples_hold_the_outputs_only(train):
    view = train.inference(["pred", "gt"])
    assert set(view[0].data) == {"pred", "gt"}
    assert view.keys == ["pred", "gt"]


def test_summary_names_what_was_kept_and_removed(train):
    summary = train.inference("pred").summary
    removed = {(e.item, e.reason) for e in summary.removed}
    assert ("Shift", "training only") in removed
    assert ("label('gt' -> 'gt2')", "does not lead to the outputs") in removed
    assert {e.item for e in summary.kept} == {"Compose([Scale])('lidar')", "Model"}
    assert "removed" in str(summary) and "Shift" in str(summary)


def test_a_step_feeding_a_kept_step_is_kept():
    ds = _stream().synchronize(reference="lidar")
    ds = ds.transform("lidar", Scale(3.0), output="mid", in_place=False)
    ds = ds.transform("mid", Scale(2.0), output="out", in_place=False)
    ds = ds.transform("gt", label, output="unused", in_place=False)
    view = ds.inference("out")
    assert [e.item for e in view.summary.kept] == [
        "Scale('lidar' -> 'mid')",
        "Scale('mid' -> 'out')",
    ]
    np.testing.assert_array_equal(view[0].data["out"], _lidar(1) * 6)


def test_an_opaque_step_keeps_everything_before_it():
    ds = _stream().synchronize(reference="lidar")
    ds = ds.transform("gt", label, output="unused", in_place=False)
    ds = ds.transform(opaque, in_place=False)
    ds = ds.transform(Model(), in_place=False)
    summary = ds.inference("pred").summary
    assert "label('gt' -> 'unused')" in {e.item for e in summary.kept}
    assert any(e.item == "opaque" and "opaque" in e.reason for e in summary.flags)


def test_unknown_output_is_refused(train):
    with pytest.raises(ValueError, match=r"\['nope'\].*Available"):
        train.inference(["nope"])


def test_compose_of_augmentations_only_is_removed_whole():
    ds = _stream().synchronize(reference="lidar")
    ds = ds.transform("lidar", Compose([Shift(), Shift()]), in_place=False)
    view = ds.inference("lidar")
    assert [e.item for e in view.summary.removed] == ["Shift", "Shift"]
    np.testing.assert_array_equal(view[0].data["lidar"], _lidar(1))


def test_step_io_reads_declarations():
    ds = _stream().transform("lidar", label, output="x", in_place=False)
    assert step_io(ds._pipeline[-1]) == ({"lidar"}, {"x"})
    assert step_io(Model()) == ({"lidar"}, {"pred"})
    assert step_io(opaque) == (None, None)
    assert step_io(Compose([Model(), Model()])) == ({"lidar"}, {"pred"})


# ---------------------------------------------------------------- snapshot


def test_is_a_snapshot(train):
    view = train.inference("pred")
    before = _values(view)
    train.transform("pred", lambda p: p + 1, in_place=True)
    assert _values(view) == before


def test_leaves_the_training_chain_untouched(train):
    before = _values(train)
    steps = list(train._pipeline)
    train.inference("pred")
    assert train._pipeline == steps
    assert _values(train) == before


def test_an_inference_view_pickles(train):
    view = train.inference("pred")
    clone = pickle.loads(pickle.dumps(view))
    assert _values(clone) == _values(view)


# ------------------------------------------------- filters, cache, repeat


def test_filters_stay_on_the_original_data(train):
    # frame k of train is lidar frame k + 1 (lidar 0 has no earlier pose)
    view = train.filter(np.array([1, 3])).inference("pred")
    assert _values(view) == [8.0, 16.0]
    assert any(e.where == "filter" for e in view.summary.flags)


def test_cache_and_repeat_are_removed(train):
    view = train.cache().repeat(3).inference("pred")
    assert len(view) == len(train)
    assert {e.item for e in view.summary.removed} >= {"cache", "repeat"}


# Frames chosen or paired by position after a repeat() count the repeated ones.
# Each case: the dataset, the outputs, and the same without repeat and filters.
_AFTER_REPEAT = {
    "filter": (
        lambda ds: ds.repeat(2).filter(range(len(ds) + 2)),
        ["pred"],
        lambda ds: ds,
    ),
    "predicate": (
        lambda ds: ds.repeat(2).filter(lambda s: s.data["lidar"].sum() > 0),
        ["pred"],
        lambda ds: ds,
    ),
    "filter after a window": (
        lambda ds: (
            ds.repeat(2).window(size=2, reduce=Stack()).filter(range(2 * len(ds) - 2))
        ),
        ["lidar"],
        lambda ds: ds.window(size=2, reduce=Stack()),
    ),
    "join": (
        lambda ds: ds.repeat(2).select(["lidar"]).join(ds.concat(ds).select(["gt"])),
        ["lidar", "gt"],
        lambda ds: ds,
    ),
    "join of repeats": (
        lambda ds: ds.select(["lidar"]).repeat(2).join(ds.select(["gt"]).repeat(2)),
        ["lidar", "gt"],
        lambda ds: ds,
    ),
}


def _frames(ds, keys):
    return [{k: np.asarray(s.data[k]).tolist() for k in keys} for s in ds]


@pytest.mark.parametrize(
    "build, outputs, plain", _AFTER_REPEAT.values(), ids=_AFTER_REPEAT
)
def test_a_repeat_that_positions_rely_on_is_replayed(train, build, outputs, plain):
    ds = build(train)
    view = ds.inference(outputs)
    assert len(view) == len(ds)
    # the values of the frames the dataset shows, repeated ones included
    once = _frames(plain(train).inference(outputs), outputs)
    assert _frames(view, outputs) == (once + once)[: len(ds)]
    assert "repeat" not in {e.item for e in view.summary.removed}
    assert "repeat" in {e.item for e in view.summary.flags}
    # and a second reading of the view's recipe replays it again
    assert _frames(view.inference(outputs), outputs) == _frames(view, outputs)


@pytest.mark.parametrize(
    "build, outputs, plain", _AFTER_REPEAT.values(), ids=_AFTER_REPEAT
)
def test_on_drops_a_repeat_that_positions_relied_on(train, build, outputs, plain):
    view = build(train).inference(outputs)
    source = _stream(offset=100.0)
    expected = plain(train).inference(outputs).on(source)
    assert _frames(view.on(source), outputs) == _frames(expected, outputs)


def test_augmentation_before_a_cache_is_seen():
    ds = _stream().synchronize(reference="lidar")
    ds = ds.transform("lidar", Shift(), in_place=False).cache()
    view = ds.inference("lidar")
    assert "Shift('lidar')" in {e.item for e in view.summary.removed}
    np.testing.assert_array_equal(view[0].data["lidar"], _lidar(1))


# ------------------------------------------------------------------ window


def test_window_with_a_declared_reducer():
    ds = _stream().synchronize(reference="lidar").window(size=2, reduce=Stack())
    ds = ds.transform("gt", label, output="unused", in_place=False)
    view = ds.inference("lidar")
    np.testing.assert_array_equal(view[1].data["lidar"], _lidar(1) + _lidar(2))
    assert not view.summary.flags


def test_window_with_an_undeclared_reducer_is_flagged():
    ds = _stream().synchronize(reference="lidar").window(size=2, reduce=Undeclared())
    flags = ds.inference("lidar").summary.flags
    assert any(e.where == "window" for e in flags)


# --------------------------------------------------------------- causality


def test_non_causal_synchronize_is_flagged():
    ds = _stream().synchronize(reference="lidar", method={"pose": Lerp()})
    view = ds.inference("pose")
    assert [e.reason for e in view.summary.flags] == ["non-causal"]


def test_causal_refuses_a_non_causal_chain():
    ds = _stream().synchronize(reference="lidar", method="nearest")
    with pytest.raises(ValueError, match="causal=True"):
        ds.inference("lidar", causal=True)
    _stream().synchronize(reference="lidar").inference("lidar", causal=True)


def test_reference_none_is_resolved_and_flagged():
    view = _stream().synchronize().inference("lidar")
    assert any("reference=" in e.item for e in view.summary.flags)


# ---------------------------------------------------------------------- on


def test_on_gives_the_same_outputs_from_disk_and_from_a_stream(raw):
    """The parity test: the chain built on files, replayed on a stream of
    the same frames."""
    ds = raw.synchronize(reference="lidar", method={"pose": "previous"})
    ds = ds.window(size=2, reduce=Stack())
    ds = ds.transform("lidar", Compose([Scale(2.0), Shift()]), in_place=False)
    ds = ds.transform(Model(), in_place=False)
    deployed = ds.inference("pred")
    live = deployed.on(_stream())
    disk = deployed.on(raw)
    per_sequence = len(disk) // 2
    assert len(live) == per_sequence
    assert _values(live) == _values(disk)[:per_sequence]


def test_on_drops_filters(train):
    view = train.filter(np.array([1])).inference("pred")
    assert len(view) == 1
    # every lidar frame: on() ignores pose, which the chain does not read
    assert len(view.on(_stream())) == len(LIDAR_T)


class Frames(AbstractDataset):
    """A synchronous in-memory source: frame i holds lidar i."""

    def __init__(self, n: int = 4) -> None:
        self.keys = ["lidar", "gt"]
        self._n = n

    def __len__(self):
        return self._n

    def _load(self, idx):
        return Sample(data={"lidar": _lidar(idx), "gt": np.zeros(2)})


def test_on_carries_the_source_steps_over():
    src = Frames().transform("lidar", Scale(10.0), in_place=False)
    view = src.select(["lidar"]).inference("lidar")
    np.testing.assert_array_equal(view.on(Frames())[2].data["lidar"], _lidar(2) * 10)
    # the new source's own steps run first, then the chain's
    halved = Frames().transform("lidar", Scale(0.5), in_place=False)
    np.testing.assert_array_equal(view.on(halved)[2].data["lidar"], _lidar(2) * 5)


def test_synchronize_ignores_the_steps_of_its_source():
    src = _stream().transform("lidar", Scale(10.0), in_place=False)
    ds = src.synchronize(reference="lidar")
    # synchronize reads raw channels: steps on its parent never apply
    view = ds.transform(Model(), in_place=False).inference("pred")
    other = _stream().transform("lidar", Scale(0.5), in_place=False)
    np.testing.assert_allclose(_values(view.on(other)), _values(view.on(_stream())))


def test_on_keeps_steps_registered_after_synchronize():
    synced = _stream().synchronize(reference="lidar")
    chain = synced.transform("lidar", Scale(3.0), in_place=False).inference("lidar")
    np.testing.assert_array_equal(chain.on(_stream())[0].data["lidar"], _lidar(0) * 3)


def test_on_needs_the_channels_the_chain_reads(train):
    deployed = train.inference("pred")
    assert deployed.chain.channels_needed() == ["lidar"]
    lidar_only = StreamDataset({"lidar": (LIDAR_T, [_lidar(i) for i in range(6)])})
    assert len(deployed.on(lidar_only)) == 6
    gt_only = StreamDataset({"gt": (LIDAR_T, [_lidar(i) for i in range(6)])})
    with pytest.raises(ValueError, match=r"lacks channels.*\['lidar'\]"):
        deployed.on(gt_only)


def test_a_second_source_is_flagged_and_on_refuses(train):
    prior = _stream().synchronize(reference="lidar").select(["pose"])
    prior = prior.transform("pose", label, output="prior", in_place=False)
    joined = train.join(prior.select(["prior"]))
    view = joined.inference(["pred", "prior"])
    assert any(e.where == "join" for e in view.summary.flags)
    with pytest.raises(ValueError, match="2"):
        view.on(_stream())


def test_a_view_built_directly_is_opaque(train):
    view = FilteredView(train, np.array([0, 1])).inference("pred")
    assert any("built directly" in e.reason for e in view.summary.flags)
    with pytest.raises(ValueError, match="built directly"):
        view.on(_stream())


def test_inference_of_an_inference_view(train):
    view = train.inference(["pred", "gt"]).inference("pred")
    assert _values(view) == _values(train.inference("pred"))


# -------------------------------------------------------------------- save


def test_save_and_load_give_the_same_outputs(train, tmp_path):
    from apairo.core.chain import load_chain

    deployed = train.inference("pred")
    path = deployed.save(tmp_path / "chain.json")
    chain = load_chain(path, trusted=["test"])
    assert _values(chain.on(_stream())) == _values(deployed.on(_stream()))
    assert [e.item for e in chain.summary.removed] == [
        e.item for e in deployed.summary.removed
    ]


def test_a_pickled_cache_does_not_carry_its_parent(train):
    cached = train.cache()
    assert cached._op is not None
    clone = pickle.loads(pickle.dumps(cached))
    assert clone._op is None
    assert _values(clone) == _values(cached)


def test_chain_reference_lookback_and_causality():
    ds = (
        _stream()
        .synchronize(reference="lidar")
        .window(size=3, stride=2, reduce=Stack())
    )
    chain = ds.inference("lidar").chain
    assert (chain.reference, chain.lookback, chain.causal) == ("lidar", 4, True)
    lerp = _stream().synchronize(reference="pose", method={"lidar": Lerp()})
    assert lerp.inference("lidar").chain.causal is False
    assert Frames().select(["lidar"]).inference("lidar").chain.reference is None


# ------------------------------------------------ Review 2026-12-09 (chain)


def test_a_step_added_on_an_inference_view_reaches_on_and_inference(train):
    """A step registered on an InferenceView applies in on() and inference().

    Review 2026-12-09: it was dropped without error.
    """
    deployed = train.inference("pred").transform("pred", Scale(100.0), in_place=False)
    expected = _values(deployed)
    # on() ignores pose, which drops frame 0 of the training data only
    assert _values(deployed.on(_stream()))[1:] == expected
    assert _values(deployed.inference("pred")) == expected


def test_a_step_added_on_an_inference_view_is_saved(train, tmp_path):
    """The step added on an InferenceView survives save() and load_chain().

    Review 2026-12-09.
    """
    from apairo.core.chain import load_chain

    deployed = train.inference("pred").transform("pred", Scale(100.0), in_place=False)
    chain = load_chain(deployed.save(tmp_path / "c.json"), trusted=["test"])
    assert _values(chain.on(_stream()))[1:] == _values(deployed)


def test_reference_none_on_a_root_keeps_each_sequence_clock(tmp_path):
    """inference() on a root synchronized with reference=None gives the same
    frames as the dataset: each sequence keeps its own reference.

    Review 2026-12-09: the first sequence's reference was imposed on all.
    Review 2026-12-09, relecture 0.11.1: the sequences' references differ here,
    so the replay must drop the frozen one.
    """
    _channel(
        tmp_path / "s1",
        "lidar",
        100 + np.arange(5) * 0.2,
        [_lidar(i) for i in range(5)],
    )
    _channel(
        tmp_path / "s1",
        "cam",
        100 + np.arange(10) * 0.1,
        [_lidar(i) for i in range(10)],
    )
    _channel(
        tmp_path / "s2",
        "lidar",
        200 + np.arange(10) * 0.1,
        [_lidar(i) for i in range(10)],
    )
    _channel(
        tmp_path / "s2", "cam", 200 + np.arange(5) * 0.2, [_lidar(i) for i in range(5)]
    )
    root = RawDataset(tmp_path, keys=["lidar", "cam"])
    with pytest.warns(UserWarning, match="reference="):
        ds = root.synchronize()
    assert [v.reference for v in ds.datasets] == ["lidar", "cam"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the replay does not warn again
        view = ds.inference(["lidar", "cam"])
    assert len(view) == len(ds) == 10
    assert [view[i].timestamp for i in range(len(view))] == [
        ds[i].timestamp for i in range(len(ds))
    ]


def test_inference_of_a_cache_ignores_steps_added_to_the_parent_after_cache():
    """inference() of a cache does not replay a step added in place to the
    parent after cache(): the cached samples never had it.

    Review 2026-12-09.
    """
    ds = _stream().synchronize(reference="lidar")
    cached = ds.cache()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ds.transform("lidar", Scale(10.0), in_place=True)
    view = cached.inference("lidar")
    assert np.array_equal(_values(view, "lidar"), _values(cached, "lidar"))


def test_a_step_added_to_a_cache_keeps_the_chain_behind_it():
    """transform() on a cached dataset returns a copy that must keep the recipe
    behind the cache. The copy went through the pickling hook, which drops it,
    so on() took the cache for a source and refused to replay the chain.
    """
    ds = _stream().synchronize(reference="lidar")
    cached = ds.transform("lidar", Scale(2.0), in_place=False).cache()
    view = cached.transform("lidar", Scale(10.0), in_place=False).inference("lidar")
    assert view.chain.sources == ["StreamDataset"]
    replayed = view.chain.on(_stream())
    assert np.array_equal(replayed[-1].data["lidar"], view[-1].data["lidar"])


def _sync_streams(keys=("lidar", "pose", "cam")):
    t = np.arange(6) * 0.1
    streams = {
        "lidar": (t, [np.full(2, float(i)) for i in range(6)]),
        "pose": (t + 0.01, [np.full(2, 10.0 + i) for i in range(6)]),
        # starts late, and silent around t = 0.2: drops frames when it counts
        "cam": (np.array([0.301, 0.401, 0.501]), [np.zeros(2)] * 3),
    }
    return StreamDataset({k: streams[k] for k in keys})


@pytest.mark.parametrize(
    "kw",
    [
        {"tolerance": {"pose": 0.05}},
        {"method": {"pose": "nearest", "cam": "nearest"}},
        {"method": {"cam": "nearest"}, "tolerance": 0.05},
    ],
)
def test_on_a_source_with_exactly_channels_needed(kw):
    """A channel named by synchronize(method=/tolerance=) but not read by the
    outputs is pruned from the dicts: on() a source holding channels_needed()
    replays the chain.

    Review 2026-12-09: KeyError "method maps unknown channels".
    """
    ds = _sync_streams().synchronize(reference="lidar", **kw)
    view = ds.transform(Model(), in_place=False).inference("pred")
    needed = view.chain.channels_needed()
    assert needed == ["lidar"]
    out = view.on(_sync_streams(tuple(needed)))
    assert _values(out) == [2.0 * i for i in range(6)]


def test_on_ignores_channels_the_chain_does_not_read():
    """on() restricts the source to channels_needed(): an unread channel does
    not drop frames, so a full recording gives the frames of a live source
    that subscribes the needed channels only.

    Review 2026-12-09: the late camera dropped frames on replay.
    """
    ds = _sync_streams().synchronize(
        reference="lidar", method={"cam": "previous"}, tolerance=0.05
    )
    deployed = ds.transform(Model(), in_place=False).inference("pred")
    restricted = deployed.on(_sync_streams(("lidar",)))
    full = deployed.on(_sync_streams())
    assert _values(full) == _values(restricted) == [2.0 * i for i in range(6)]
    assert "cam" not in full._inner[0].data


def test_summary_flags_channels_whose_strategy_on_ignores():
    """The summary names the channels whose method/tolerance on() ignores.

    Review 2026-12-09, relecture 0.11.1: the restriction was not announced.
    """
    ds = _sync_streams().synchronize(
        reference="lidar", method={"cam": "previous"}, tolerance=0.05
    )
    summary = ds.transform(Model(), in_place=False).inference("pred").summary
    flags = [e for e in summary.flags if e.where == "synchronize"]
    assert [e.item for e in flags if "on()" in e.reason] == ["cam, pose"]
    assert "cam, pose" in str(summary)
    needed_only = _sync_streams(("lidar",)).synchronize(reference="lidar")
    summary = needed_only.transform(Model(), in_place=False).inference("pred").summary
    assert not [e for e in summary.flags if "on()" in e.reason]


def test_window_reducer_output_is_not_a_channel_to_read():
    """Friction F-03, cas concrets 2026-12-09."""

    class Mean:
        input_keys = ["lidar"]
        output_keys = ["mean"]

        def __call__(self, samples):
            data = dict(samples[-1].data)
            data["mean"] = np.mean([s.data["lidar"] for s in samples], axis=0)
            return Sample(data=data, timestamp=samples[-1].timestamp)

    def source():
        return StreamDataset({"lidar": (LIDAR_T, [_lidar(i) for i in range(6)])})

    view = source().synchronize(reference="lidar").window(size=2, reduce=Mean())
    deployed = view.inference(["mean"])
    assert deployed.chain.channels_needed() == ["lidar"]
    assert len(deployed.on(source())) == len(view)


# ------------------------------------------------------- review of 2026-12-23


def neg(x):
    return -x


def inc(x):
    return x + 1


def _sync(n: int = 6) -> AbstractDataset:
    return _stream(n).synchronize(reference="lidar", method={"pose": "nearest"})


def _firsts(ds, key="lidar"):
    return [float(np.ravel(ds[i].data[key])[0]) for i in range(len(ds))]


RAMP = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


@pytest.mark.parametrize(
    "build",
    [
        lambda: _sync().select(["lidar", "pose"]),
        lambda: _sync().inference(["lidar", "pose"]),
        lambda: _sync().inference(["lidar", "pose"]).select(keys=["lidar", "pose"]),
    ],
)
def test_on_after_a_select_that_keeps_more_than_the_outputs(build):
    """CH-02: on() raised KeyError 'pose', a channel select() kept and the
    outputs do not need."""
    view = build().inference(["lidar"])
    assert view.chain.channels_needed() == ["lidar"]
    assert _firsts(view.on(_stream())) == RAMP
    assert _firsts(view.on(_sync_streams(("lidar",)))) == RAMP


def test_a_channel_pruned_upstream_leaves_the_select():
    """CH-03: the step making 'b' was pruned, select() still asked for it."""
    ds = _sync().transform("lidar", neg, output="a", in_place=False)
    ds = ds.transform("lidar", inc, output="b", in_place=False).select(["a", "b"])
    view = ds.inference(["a"])
    assert _firsts(view, "a") == _firsts(view.on(_stream()), "a")
    assert _firsts(view, "a") == [-x for x in RAMP]


def test_a_join_that_reads_nothing_from_a_concat_of_selects():
    """CH-03: narrowing the selects must leave concat() a shared channel."""
    both = _sync().select(["lidar"]).concat(_sync().select(["lidar"]))
    prior = _sync(12).select(["pose"])
    assert len(both.join(prior).inference(["pose"])) == 12


def test_a_step_added_to_an_inference_view_after_cache_is_not_replayed():
    """CH-04: the cache holds 0..5, its inference() gave 1..6."""
    view = _sync().inference(["lidar"])
    cached = view.cache()
    view.transform("lidar", inc, in_place=True)
    assert _firsts(cached) == RAMP
    assert _firsts(cached.inference(["lidar"])) == RAMP


def test_a_step_before_synchronize_does_not_hide_a_stored_channel():
    """CH-05: a step synchronize() ignores writes the name of a stored
    channel; the chain still reads that channel from the source."""
    src = _stream().transform("lidar", neg, output="pose", in_place=False)
    with pytest.warns(UserWarning, match="not applied"):
        ds = src.synchronize(reference="lidar", method="nearest")
    view = ds.inference(["pose"])
    assert view.chain.channels_needed() == ["lidar", "pose"]
    assert _firsts(view.on(_stream()), "pose") == _firsts(ds, "pose")
    (entry,) = view.summary.removed
    assert "synchronize" in entry.reason


@pytest.mark.parametrize("prior_first", [False, True])
def test_a_dataset_joined_with_a_cache_of_its_past(prior_first):
    """CH-06: ds is reached as it is now and as it was at cache() time; one
    list of steps served both."""
    ds = _sync()
    prior = ds.select(["lidar"]).transform("lidar", neg, output="p", in_place=False)
    prior = prior.select(["p"]).cache()
    ds.transform("lidar", inc, in_place=True)
    joined = prior.join(ds) if prior_first else ds.join(prior)
    view = joined.inference(["lidar", "p"])
    for run in (lambda: view, lambda: view.on(_stream())):
        assert _firsts(run(), "p") == _firsts(joined, "p") == [-x for x in RAMP]
        assert _firsts(run()) == _firsts(joined) == [x + 1 for x in RAMP]


def test_a_source_joined_with_a_cache_of_its_past_is_one_source(tmp_path):
    """CH-06, on a source: its two states still run on one new source."""
    src = Frames()
    prior = src.select(["lidar"]).transform("lidar", neg, output="p", in_place=False)
    prior = prior.select(["p"]).cache()
    src.transform("lidar", inc, in_place=True)
    view = src.join(prior).inference(["lidar", "p"])
    assert _firsts(view, "p")[:3] == [0.0, -1.0, -2.0]
    chain = load_chain(view.save(tmp_path / "c.json"), trusted=["test"])
    assert view.chain.channels_needed() == chain.channels_needed() == ["lidar"]
    for run in (lambda: view, lambda: view.on(Frames()), lambda: chain.on(Frames())):
        assert _firsts(run())[:3] == [1.0, 2.0, 3.0]
        assert _firsts(run(), "p")[:3] == [0.0, -1.0, -2.0]
    assert not [e for e in view.summary.flags if e.where == "join"]


@pytest.mark.parametrize("outputs", [["p"], ["lidar", "p"]])
def test_on_a_chain_joining_two_branches_of_one_source(outputs):
    """CH-08: 'p', computed in one branch, was asked of the source."""
    ds = _sync()
    prior = ds.select(["lidar"]).transform("lidar", neg, output="p", in_place=False)
    view = ds.join(prior.select(["p"])).inference(outputs)
    assert view.chain.channels_needed() == ["lidar"]
    assert _firsts(view.on(_stream()), "p") == [-x for x in RAMP]


@pytest.mark.parametrize(
    "again, expected",
    [
        (lambda v: v.transform("lidar", neg, in_place=False), [-x for x in RAMP]),
        (lambda v: v.inference(["lidar"]), RAMP),
        (
            lambda v: v.window(2, reduce=Stack()).inference(["lidar"]),
            [0, 1, 3, 5, 7, 9],
        ),
    ],
)
def test_on_after_a_filter_and_a_second_inference(again, expected):
    """CH-09: on() refused, "starts at a FilteredView built directly"."""
    view = again(_sync().filter(range(4)).inference(["lidar"]))
    assert len(view) == 4
    assert _firsts(view.on(_stream())) == expected


def test_a_channel_published_on_an_inference_view_reaches_on():
    """CH-10: 'y' was in the view's samples and not in those of on()."""
    view = _sync().inference(["lidar"])
    view = view.transform("lidar", neg, output="_m", keep=False, in_place=False)
    view = view.transform("lidar", neg, output="y", in_place=False)
    out = view.on(_stream())
    assert set(out[0].data) == set(view[0].data) == {"lidar", "y"}
    assert view.outputs == view.chain.outputs == ["lidar", "y"]


def test_on_with_an_opaque_step_ignores_channels_the_chain_never_had():
    """CH-11: a late channel the training data did not have dropped frames."""
    ds = _sync_streams(("lidar", "pose")).synchronize(
        reference="lidar", method={"pose": "nearest"}
    )
    view = ds.transform(opaque, in_place=False).inference(["lidar"])
    assert view.chain.channels_needed() == ["lidar", "pose"]
    assert _firsts(view.on(_sync_streams())) == RAMP


@pytest.mark.parametrize("name", ["filters", "augmented", "cached"])
def test_on_gives_a_recording_once_for_a_concat_of_its_parts(name, tmp_path):
    """CH-12: without its filters, each part is the whole recording again."""
    ds = _sync().transform("lidar", Scale(2.0), in_place=False)
    if name == "filters":
        both = ds.filter(range(2)).concat(ds.filter(range(4, 6)))
    elif name == "augmented":
        both = ds.concat(ds.transform("lidar", Shift(), in_place=False))
    else:
        both = ds.concat(ds.filter(range(2)).cache())
    view = both.inference(["lidar"])
    assert len(view) == len(both)
    chain = load_chain(view.save(tmp_path / "c.json"), trusted=["test"])
    for deployed in (view.on(_stream()), chain.on(_stream())):
        assert _firsts(deployed) == [2 * x for x in RAMP]


def test_on_refuses_a_concat_of_different_chains_of_one_source():
    """CH-12: which of the two to run on the new source is not known."""
    ds = _sync()
    view = ds.concat(ds.transform("lidar", neg, in_place=False)).inference(["lidar"])
    assert len(view) == 12
    with pytest.raises(ValueError, match="concat"):
        view.on(_stream())


def test_on_a_root_does_not_read_a_channel_the_chain_does_not(raw):
    """CH-13: true on one sequence, a root read every channel."""
    for f in raw.root_dir.glob("*/pose/*.npy"):
        f.write_bytes(b"junk")
    out = _sync().inference(["lidar"]).on(raw)
    assert _firsts(out) == RAMP * 2


def test_an_output_no_sample_holds_is_refused_by_inference():
    """CH-20: accepted, then KeyError at the first read."""
    kept = _sync().transform("lidar", neg, output="p", in_place=False)
    dropped = _sync().transform("lidar", neg, output="p", keep=False, in_place=False)
    training = _sync().transform("lidar", Shift(), output="p", in_place=False)
    after_opaque = _sync().transform(opaque, in_place=False)
    after_opaque.transform("lidar", neg, output="p", keep=False, in_place=True)
    ignored = _stream().transform("lidar", neg, output="p", in_place=False)
    with pytest.warns(UserWarning, match="not applied"):
        ignored = ignored.synchronize(reference="lidar")
    for ds in (dropped, training, after_opaque, ignored, kept.concat(kept)):
        with pytest.raises(ValueError, match="does not produce"):
            ds.inference(["p"])
    # a channel concat() does see, and a name published again after a drop
    listed = kept.select(["p"])
    assert len(listed.concat(listed).inference(["p"])) == 12
    cached = kept.cache().concat(kept.cache())
    assert _firsts(cached.inference(["p"]), "p") == [-x for x in RAMP] * 2
    # the same behind an opaque step: what concat() keeps is known all the same
    ds = kept.transform(opaque, in_place=False)
    assert _firsts(ds.cache().concat(ds.cache()).inference(["p"]), "p")[1] == -1.0
    with pytest.raises(ValueError, match="does not produce"):
        ds.concat(ds).inference(["p"])
    again = dropped.cache().transform("lidar", inc, output="p", in_place=False)
    assert _firsts(again.inference(["p"]), "p") == [x + 1 for x in RAMP]


def test_a_step_on_a_cache_keeps_the_chain_behind_it():
    """transform(in_place=False) copied a cache without the call that made it:
    on() refused, "starts at a CachedDataset built directly"."""
    ds = _sync().transform("lidar", inc, in_place=False)
    cached = ds.cache().transform("lidar", neg, in_place=False)
    ds.transform("lidar", inc, in_place=True)  # after cache(): not stored
    view = cached.inference(["lidar"])
    assert _firsts(view.on(_stream())) == _firsts(cached) == [-x - 1 for x in RAMP]
    # a pickled copy has no chain behind it, and still takes steps
    clone = pickle.loads(pickle.dumps(ds.cache()))
    assert _firsts(clone.transform("lidar", neg, in_place=False)) == [
        -x - 2 for x in RAMP
    ]


@pytest.mark.parametrize("cached", [False, True])
def test_concat_keeps_a_channel_a_step_wrote_over(cached):
    """concat() keeps the keys its datasets list; a chain that no longer
    selects one, since a step writes over it, must still give it."""
    one = _sync().select(["lidar", "pose"])
    one = one.transform("lidar", neg, output="pose", in_place=False)
    other = _sync().transform("pose", inc, in_place=False).select(["pose"])
    both = one.concat(other.cache() if cached else other)
    view = both.inference(["pose"])
    assert _firsts(view, "pose") == _firsts(both, "pose")
    # a chain read again from the view, whose source is one recording
    part = one.concat(one.filter(range(2))).inference(["pose"])
    again = part.join(part.select(["pose"]), on_collision="last").inference(["pose"])
    assert _firsts(again.on(_stream()), "pose") == [-x for x in RAMP]
