"""Tests for filter_sequences, filter_split, frame_sequence_ids, frame_stems."""

import numpy as np
import pytest

from apairo.core.abstract_dataset import AbstractDataset
from apairo.core.filtered_view import FilteredView
from apairo.core.sample import Sample


class _SeqDataset(AbstractDataset):
    """Minimal dataset with sequence metadata for testing."""

    def __init__(self, seq_ids, stems=None, channel_ids=None):
        # seq_ids: list of sequence ID per frame (e.g. ["seq0", "seq0", "seq1"])
        self._seq_ids = list(seq_ids)
        self._stems = stems or [f"{i:06d}" for i in range(len(seq_ids))]
        self._channel_ids = channel_ids or ["data"] * len(seq_ids)
        self._keys = ["data"]

    def __len__(self):
        return len(self._seq_ids)

    def _load(self, idx):
        return Sample(data={"data": np.array([idx])})

    @property
    def frame_sequence_ids(self):
        return np.array(self._seq_ids, dtype=object)

    @property
    def frame_stems(self):
        return np.array(self._stems, dtype=object)

    @property
    def frame_channel_ids(self):
        return np.array(self._channel_ids, dtype=object)


@pytest.fixture
def ds():
    # 6 frames across 3 sequences
    return _SeqDataset(["seq0", "seq0", "seq1", "seq1", "seq2", "seq2"])


# ---------------------------------------------------------------- filter_sequences


def test_filter_sequences_keeps_matching_frames(ds):
    view = ds.filter_sequences(["seq0", "seq1"])
    assert len(view) == 4
    assert isinstance(view, FilteredView)


def test_filter_sequences_correct_indices(ds):
    view = ds.filter_sequences(["seq2"])
    np.testing.assert_array_equal(view.indices, [4, 5])


def test_filter_sequences_refuses_an_unknown_name(ds):
    """CH-16, review of 2026-12-23: a misspelt name gave an empty view. This
    test used to expect that view; the refusal replaces it."""
    for names in (["nonexistent"], ["seq0", "nonexistent"], "nonexistent"):
        with pytest.raises(KeyError, match="nonexistent.*seq0"):
            ds.filter_sequences(names)


def test_filter_sequences_takes_any_collection_of_names(ds):
    """CH-16: a set matched nothing."""
    for names in ({"seq1"}, ("seq1",), "seq1", np.array(["seq1"]), iter(["seq1"])):
        assert ds.filter_sequences(names).indices.tolist() == [2, 3]
    assert len(ds.filter_sequences([])) == 0


def test_a_sequence_with_no_frame_left_is_not_an_unknown_name(ds, tmp_path):
    """CH-16: a fold may name a sequence that a filter emptied."""
    left = ds.filter([0, 1, 2])
    views = [left, left.select(["data"]), left.cache(), left.concat(left)]
    views.append(left.join(ds.filter([0, 1, 2]), on_collision="last"))
    for view in views:
        assert len(view.filter_sequences(["seq2"])) == 0, type(view).__name__
        with pytest.raises(KeyError, match="nope"):
            view.filter_sequences(["nope"])
    root = _root(tmp_path, "r", ["s1", "s2"])
    synced = root.synchronize(reference="a").filter([0]).filter_sequences(["s2"])
    assert len(synced) == 0


def test_filter_sequences_on_filtered_view(ds):
    # Pre-filter to frames 1..5, then sequence-filter
    inner = ds.filter([1, 2, 3, 4, 5])
    view = inner.filter_sequences(["seq1"])
    # seq1 frames are global 2,3 — local indices 1,2 in inner
    assert len(view) == 2
    assert set(view[0].data["data"].tolist() + view[1].data["data"].tolist()) == {2, 3}


def test_filter_sequences_on_channel_view(ds):
    cv = ds.select(["data"])
    view = cv.filter_sequences(["seq0"])
    assert len(view) == 2


def test_filter_sequences_no_frame_sequence_ids_raises():
    class _Plain(AbstractDataset):
        def __len__(self):
            return 2

        def _load(self, idx):
            return Sample(data={"x": np.array([idx])})

    plain = _Plain()
    plain._keys = ["x"]
    with pytest.raises(AttributeError):
        plain.filter_sequences(["seq0"])


# ---------------------------------------------------------------- frame_sequence_ids delegation


def test_filtered_view_frame_sequence_ids(ds):
    view = ds.filter([0, 2, 4])
    np.testing.assert_array_equal(view.frame_sequence_ids, ["seq0", "seq1", "seq2"])


def test_filtered_view_frame_stems(ds):
    view = ds.filter([0, 2, 4])
    np.testing.assert_array_equal(view.frame_stems, ["000000", "000002", "000004"])


def test_channel_view_delegates_frame_sequence_ids(ds):
    cv = ds.select(["data"])
    np.testing.assert_array_equal(cv.frame_sequence_ids, ds.frame_sequence_ids)


def test_channel_view_delegates_frame_stems(ds):
    cv = ds.select(["data"])
    np.testing.assert_array_equal(cv.frame_stems, ds.frame_stems)


def test_double_filtered_view_frame_sequence_ids(ds):
    inner = ds.filter([0, 1, 2, 3])  # seq0, seq0, seq1, seq1
    outer = inner.filter([1, 3])  # local 1→global 1 (seq0), local 3→global 3 (seq1)
    np.testing.assert_array_equal(outer.frame_sequence_ids, ["seq0", "seq1"])


def test_filtered_view_frame_channel_ids(ds):
    view = ds.filter([0, 2, 4])
    np.testing.assert_array_equal(
        view.frame_channel_ids, ds.frame_channel_ids[[0, 2, 4]]
    )


def test_channel_view_delegates_frame_channel_ids(ds):
    cv = ds.select(["data"])
    np.testing.assert_array_equal(cv.frame_channel_ids, ds.frame_channel_ids)


# ---------------------------------------------------------------- CachedDataset.cache() warning


def test_cache_on_cached_logs_warning(ds, caplog):
    import logging

    cached = ds.cache()
    with caplog.at_level(logging.WARNING, logger="apairo.core.cached_dataset"):
        cached2 = cached.cache()
    assert "already-cached" in caplog.text
    assert len(cached2) == len(ds)


def _root(base, name, seqs):
    from apairo.dataset.raw import RawDataset

    root = base / name
    for s in seqs:
        (root / s / "a").mkdir(parents=True)
        np.save(root / s / "a" / "000000.npy", np.zeros(2))
        (root / s / "a" / "timestamps.txt").write_text("0.0\n1.0\n")
    return RawDataset(root)


def test_concat_sorts_sequences_numerically(tmp_path):
    """Friction F-08, cas concrets 2026-12-09."""
    one = _root(tmp_path, "one", ["demo_0", "demo_10", "demo_2"])
    assert one.sequence_ids == ["demo_0", "demo_2", "demo_10"]


def test_concat_qualifies_clashing_sequence_names(tmp_path, monkeypatch):
    """Review 2026-12-09, relecture: two tasks both in demo_0 still concat."""
    lift = _root(tmp_path, "lift", ["demo_0", "demo_1"])
    can = _root(tmp_path, "can", ["demo_0", "demo_1"])
    for both in (
        lift.concat(can),
        lift.synchronize(reference="a").concat(can.synchronize(reference="a")),
    ):
        ids = both.frame_sequence_ids
        assert len(set(ids)) == 4 and "lift/demo_0" in ids
        assert len(both.filter_sequences(["can/demo_1"])) == 2
    # the same root, opened by a relative and by an absolute path, is one root
    monkeypatch.chdir(tmp_path)
    from apairo.dataset.raw import RawDataset

    twice = lift.concat(RawDataset("lift"))
    assert set(twice.frame_sequence_ids) == {"demo_0", "demo_1"}


def test_init_keeps_the_natural_sequence_order(tmp_path):
    """Review 2026-12-09, relecture: init must not reorder the sequences."""
    from apairo.cli import main
    from apairo.dataset.raw import RawDataset

    root = _root(tmp_path, "r", ["demo_0", "demo_2", "demo_10"]).root_dir
    before = RawDataset(root).sequence_ids
    with pytest.raises(SystemExit):
        main(["init", str(root)])
    assert RawDataset(root).sequence_ids == before == ["demo_0", "demo_2", "demo_10"]


def test_views_of_one_root_keep_its_sequence_names(tmp_path):
    """CH-01, review of 2026-12-23: concatenating two views of one root
    renamed its sequences, and filter_sequences() then kept nothing."""
    ds = _root(tmp_path, "A", ["s1", "s2"]).synchronize(reference="a")

    def last(samples):
        return samples[-1]

    for both in (
        ds.select(["a"]).concat(ds.select(["a"])),
        ds.concat(ds.filter_sequences(["s1"])),
        ds.filter(range(2)).concat(ds.filter(range(2, 4))),
        ds.window(2, reduce=last).concat(ds),
        ds.cache().concat(ds),
        ds.inference(["a"]).concat(ds),
        ds.join(ds, on_collision="last").concat(ds),
        ds.concat(ds).concat(ds),
    ):
        assert set(both.frame_sequence_ids) == {"s1", "s2"}
        n = sum(1 for i in range(len(both)) if both.frame_info(i).sequence == "s1")
        assert len(both.filter_sequences(["s1"])) == n > 0


def test_a_sequence_opened_alone_is_the_one_of_its_root(tmp_path):
    """CH-01: a sequence folder and the root that holds it are one origin."""
    root = _root(tmp_path, "A", ["s1", "s2"])
    alone = type(root)(tmp_path / "A" / "s1")
    assert set(root.concat(alone).frame_sequence_ids) == {"s1", "s2"}


def test_views_of_two_roots_are_still_qualified(tmp_path):
    """CH-01: the names are qualified when two known roots share one."""
    a = _root(tmp_path, "A", ["s1"]).synchronize(reference="a")
    b = _root(tmp_path, "B", ["s1"]).synchronize(reference="a")
    both = a.select(["a"]).cache().concat(b.filter([0]))
    assert both.frame_sequence_ids.tolist() == ["A/s1", "A/s1", "B/s1"]
    # concatenated again with a view of itself: no second renaming
    more = both.concat(both.select(["a"]))
    assert set(more.frame_sequence_ids) == {"A/s1", "B/s1"}
    (tmp_path / "other").mkdir()
    c = _root(tmp_path / "other", "A", ["s1"]).synchronize(reference="a")
    same_folder = a.filter([0]).concat(a.filter([1]), c)
    assert same_folder.frame_sequence_ids.tolist() == ["0/s1"] * 2 + ["1/s1"] * 2
