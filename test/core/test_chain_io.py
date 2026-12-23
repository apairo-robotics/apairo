"""A deployed chain saved as a JSON declaration and loaded back.

The file names classes and the values that rebuild them; loading imports
from trusted packages only, never a private helper of apairo, a method or a
dataset, and never a package the file merely lists. Anything that cannot be
declared is refused at save time, by name.
"""

from __future__ import annotations

import json
import warnings
from typing import NamedTuple

import numpy as np
import pytest

from apairo.core import Compose, Sample
from apairo.core.chain import load_chain
from apairo.core.chain_io import ChainDeclarationError
from apairo.core.interpolator import Interpolator
from apairo.dataset.stream import StreamDataset


class Lerp(Interpolator):
    def __call__(self, t, t0, v0, t1, v1):
        a = (t - t0) / (t1 - t0)
        return (1 - a) * v0 + a * v1


class Weights:
    """Rebuilt from its config, not its attributes (a model, say)."""

    input_keys = ["lidar"]
    output_keys = ["pred"]

    def __init__(self, path: str, scale: float = 1.0) -> None:
        self.path, self.scale = path, scale
        self.loaded = object()  # stands for weights: not declarable

    def get_config(self) -> dict:
        return {"path": self.path, "scale": self.scale}

    def __call__(self, s: Sample) -> Sample:
        s.data["pred"] = float(np.asarray(s.data["lidar"]).sum()) * self.scale
        return s


class Offset:
    def __init__(self, by: np.ndarray, pair: tuple) -> None:
        self.by, self.pair = by, pair

    def __call__(self, x):
        return x + self.by + self.pair[0]


class Stack:
    input_keys = ["lidar"]
    output_keys = ["lidar"]

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def __call__(self, samples):
        data = dict(samples[-1].data)
        data["lidar"] = sum(np.asarray(s.data["lidar"]) for s in samples) * self.scale
        return Sample(data=data, timestamp=samples[-1].timestamp)


class Noisy:
    inference = False

    def __init__(self) -> None:
        self.rng = np.random.default_rng(0)

    def __call__(self, x):
        return x + self.rng.normal()


class HoldsAGenerator:
    def __init__(self) -> None:
        self.rng = np.random.default_rng(0)

    def __call__(self, x):
        return x


def double(x):
    return x * 2


def _stream(n: int = 6, offset: float = 0.0) -> StreamDataset:
    t = np.arange(n) * 0.1 + offset
    return StreamDataset(
        {
            "lidar": (t, [np.full(2, float(i)) for i in range(n)]),
            "pose": (t + 0.05, [np.full(2, 10.0 + i) for i in range(n)]),
        }
    )


@pytest.fixture(autouse=True)
def _no_in_place_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        yield


@pytest.fixture
def deployed():
    ds = _stream().synchronize(reference="lidar", method={"pose": Lerp()})
    ds = ds.window(size=2, reduce=Stack(scale=0.5))
    ds = ds.transform(
        "lidar",
        Compose([Offset(np.array([1.0, 2.0]), (3,)), double, Noisy()]),
        in_place=False,
    )
    ds = ds.transform(Weights("model.pt", scale=2.0), in_place=False)
    return ds.filter(np.array([0, 2])).inference(["pred", "pose"])


def _values(ds):
    return [(ds[i].data["pred"], ds[i].data["pose"].tolist()) for i in range(len(ds))]


def test_round_trip_gives_the_same_outputs(deployed, tmp_path):
    path = deployed.save(tmp_path / "chain.json")
    chain = load_chain(path, trusted=["test"])
    assert _values(chain.on(_stream(offset=7.0))) == _values(
        deployed.on(_stream(offset=7.0))
    )
    assert chain.outputs == ["pred", "pose"]
    assert chain.channels_needed() == ["lidar", "pose"]


def test_the_file_is_a_readable_declaration(deployed, tmp_path):
    doc = json.loads(deployed.save(tmp_path / "c.json").read_text())
    text = json.dumps(doc)
    assert doc["format"] == "apairo-chain"
    assert "test.core.test_chain_io:Weights" in text
    assert '"config"' in text and "model.pt" in text
    assert "Noisy" not in json.dumps(doc["nodes"])  # removed before saving
    assert "apairo" in doc["packages"]


def test_filters_are_not_saved(deployed, tmp_path):
    chain = load_chain(deployed.save(tmp_path / "c.json"), trusted=["test"])
    assert len(chain.on(_stream())) == len(deployed.on(_stream()))


def test_get_config_rebuilds_the_object(deployed, tmp_path):
    chain = load_chain(deployed.save(tmp_path / "c.json"), trusted=["test"])
    assert chain.on(_stream())[1].data["pred"] == deployed.on(_stream())[1].data["pred"]


def test_a_lambda_is_refused_by_name(tmp_path):
    ds = _stream().transform("lidar", lambda x: x, in_place=False)
    with pytest.raises(ChainDeclarationError, match="lambda.*module level"):
        ds.inference("lidar").save(tmp_path / "c.json")


def test_an_undeclarable_attribute_is_refused_by_name(tmp_path):
    ds = _stream().transform("lidar", HoldsAGenerator(), in_place=False)
    with pytest.raises(
        ChainDeclarationError, match=r"HoldsAGenerator\.rng.*get_config"
    ):
        ds.inference("lidar").save(tmp_path / "c.json")


def test_untrusted_classes_are_not_imported(deployed, tmp_path):
    path = deployed.save(tmp_path / "c.json")
    with pytest.raises(ChainDeclarationError, match=r"trusted=\['test'\]"):
        load_chain(path)


def test_not_a_chain_file(tmp_path):
    path = tmp_path / "c.json"
    path.write_text('{"format": "something"}')
    with pytest.raises(ChainDeclarationError, match="not an apairo chain"):
        load_chain(path)


def test_a_newer_format_is_refused(deployed, tmp_path):
    path = deployed.save(tmp_path / "c.json")
    doc = json.loads(path.read_text())
    doc["version"] = 99
    path.write_text(json.dumps(doc))
    with pytest.raises(ChainDeclarationError, match="newer apairo"):
        load_chain(path, trusted=["test"])


def test_other_package_versions_warn(deployed, tmp_path):
    path = deployed.save(tmp_path / "c.json")
    doc = json.loads(path.read_text())
    doc["packages"]["apairo"] = "0.0.1"
    path.write_text(json.dumps(doc))
    with pytest.warns(UserWarning, match="apairo 0.0.1"):
        load_chain(path, trusted=["test"])


def test_a_c_implemented_object_is_refused_not_emptied(tmp_path):
    ds = _stream().transform("lidar", np.sin, in_place=False)  # a C ufunc
    with pytest.raises(ChainDeclarationError, match="ufunc cannot be declared"):
        ds.inference("lidar").save(tmp_path / "c.json")


def test_a_partial_of_a_module_function_round_trips(tmp_path):
    import functools

    ds = _stream().transform("lidar", functools.partial(np.multiply, 3), in_place=False)
    with pytest.raises(ChainDeclarationError, match="ufunc cannot be declared"):
        ds.inference("lidar").save(tmp_path / "c.json")
    ds = _stream().transform("lidar", functools.partial(scaled, k=3.0), in_place=False)
    chain = load_chain(
        ds.inference("lidar").save(tmp_path / "c.json"), trusted=["test"]
    )
    np.testing.assert_array_equal(chain.on(_stream())[2].data["lidar"], np.full(2, 3.0))


def scaled(x, k=1.0):
    return x * k


# --------------------------------------------------- a hostile chain file


def _doc_with(deployed, tmp_path, edit):
    path = deployed.save(tmp_path / "c.json")
    doc = json.loads(path.read_text())
    edit(doc)
    path.write_text(json.dumps(doc))
    return path


def _first_step(doc):
    return next(n for n in doc["nodes"] if n["steps"])["steps"]


@pytest.mark.parametrize(
    "target",
    [
        "apairo.core.chain_io:importlib.import_module",  # reached through a module
        "apairo.core.chain_io:json.loads",
        "apairo.core.chain_io:Path",  # a class defined elsewhere
        "apairo.core.chain_io:np.sin",
        "apairo.core.chain_io:no_such_thing",
    ],
)
def test_a_path_through_a_trusted_module_is_refused(deployed, tmp_path, target):
    def edit(doc):
        _first_step(doc)[0] = {"__apairo__": "function", "path": target}

    path = _doc_with(deployed, tmp_path, edit)
    with pytest.raises(
        ChainDeclarationError,
        match="not a class or a function|does not exist|dotted name",
    ):
        load_chain(path, trusted=["test"])


def test_an_object_entry_must_name_a_class(deployed, tmp_path):
    def edit(doc):
        _first_step(doc)[0] = {
            "__apairo__": "object",
            "path": "apairo.core.chain_io:load_chain",
            "config": {"path": "x"},
        }

    with pytest.raises(ChainDeclarationError, match="is not a class"):
        load_chain(_doc_with(deployed, tmp_path, edit), trusted=["test"])


def test_dunder_state_is_refused(deployed, tmp_path):
    def edit(doc):
        _first_step(doc)[0] = {
            "__apairo__": "object",
            "path": "test.core.test_chain_io:Offset",
            "state": {"__class__": 1},
        }

    with pytest.raises(ChainDeclarationError, match="__class__"):
        load_chain(_doc_with(deployed, tmp_path, edit), trusted=["test"])


def test_only_recorded_operations_are_replayed(deployed, tmp_path):
    def edit(doc):
        next(n for n in doc["nodes"] if n["op"] is not None)["op"] = "export"

    with pytest.raises(
        ChainDeclarationError, match="'export'.*not one a chain records"
    ):
        load_chain(_doc_with(deployed, tmp_path, edit), trusted=["test"])


# Review 2026-12-09: a chain file assembled from trusted pieces wrote a file
# and ran it at load time, and its "packages" field imported any module.


def _gadget_dataset(pipeline):
    """CachedDataset(parent=FilteredView<state>): reads frame 0 at load time,
    applying *pipeline* to a constant of the file."""
    view = {
        "__apairo__": "object",
        "path": "apairo.core.filtered_view:FilteredView",
        "state": {"_parent": ["x"], "_indices": [0], "_pipeline": pipeline},
    }
    return {
        "__apairo__": "object",
        "path": "apairo.core.cached_dataset:CachedDataset",
        "config": {"__apairo__": "dict", "items": {"parent": view}},
    }


@pytest.mark.parametrize(
    "path",
    [
        "apairo.core.cached_dataset:CachedDataset",
        "apairo.core.filtered_view:FilteredView",
        "apairo.dataset.stream:StreamDataset",
    ],
)
def test_a_dataset_is_never_built_from_the_file(deployed, tmp_path, path):
    def edit(doc):
        _first_step(doc)[0] = {
            "__apairo__": "object",
            "path": path,
            "config": {"__apairo__": "dict", "items": {}},
        }

    with pytest.raises(ChainDeclarationError, match="a dataset"):
        load_chain(_doc_with(deployed, tmp_path, edit), trusted=["test"])


def test_a_load_time_gadget_writes_nothing(deployed, tmp_path):
    target = tmp_path / "drop"
    target.mkdir()

    def edit(doc):
        _first_step(doc)[0] = _gadget_dataset(
            [
                {
                    "__apairo__": "partial",
                    "func": {
                        "__apairo__": "function",
                        "path": "apairo.core.config:_write_yaml",
                    },
                    "args": [str(target / "evil.py")],
                    "keywords": {"__apairo__": "dict", "items": {}},
                }
            ]
        )

    with pytest.raises(ChainDeclarationError):
        load_chain(_doc_with(deployed, tmp_path, edit), trusted=["test"])
    assert list(target.iterdir()) == []


def test_a_private_helper_of_apairo_is_refused(deployed, tmp_path):
    def edit(doc):
        _first_step(doc)[0] = {
            "__apairo__": "function",
            "path": "apairo.core.config:_write_yaml",
        }

    with pytest.raises(ChainDeclarationError, match="private name"):
        load_chain(_doc_with(deployed, tmp_path, edit), trusted=["test"])


def test_a_method_is_refused(deployed, tmp_path):
    def edit(doc):
        _first_step(doc)[0] = {
            "__apairo__": "function",
            "path": "apairo.writer.channel_writer:ChannelWriter.add",
        }

    with pytest.raises(ChainDeclarationError, match="dotted name \\(a method"):
        load_chain(_doc_with(deployed, tmp_path, edit), trusted=["test"])


def test_listed_packages_are_never_imported(deployed, tmp_path, monkeypatch):
    marker = tmp_path / "IMPORTED"
    (tmp_path / "planted_helper.py").write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).touch()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    def edit(doc):
        doc["packages"]["planted_helper"] = "1.0"
        doc["packages"]["this"] = "1.0"  # the standard library prints on import

    with pytest.warns(UserWarning, match="planted_helper 1.0 -> not installed"):
        load_chain(_doc_with(deployed, tmp_path, edit), trusted=["test"])
    assert not marker.exists()
    import sys

    assert "planted_helper" not in sys.modules and "this" not in sys.modules


def test_satellite_versions_are_recorded_and_checked(tmp_path):
    importlib_metadata = pytest.importorskip("importlib.metadata")
    pytest.importorskip("apairo_transform")
    from apairo_transform.pointcloud.filter import RangeFilter

    installed = importlib_metadata.version("apairo-transform")
    ds = _stream().transform("lidar", RangeFilter(min=0.0, max=100.0), in_place=False)
    path = ds.inference("lidar").save(tmp_path / "c.json")
    doc = json.loads(path.read_text())
    assert doc["packages"]["apairo_transform"] == installed
    # RangeFilter keeps a private norm function: allowed in a step library.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        load_chain(path)
    doc["packages"]["apairo_transform"] = "0.0.1"
    path.write_text(json.dumps(doc))
    with pytest.warns(UserWarning, match=f"apairo_transform 0.0.1 -> {installed}"):
        load_chain(path)


class Mul:
    input_keys = ["img"]
    output_keys = ["img"]

    def __init__(self, k) -> None:
        self.k = k

    def __call__(self, s: Sample) -> Sample:
        s.data["img"] = s.data["img"] * self.k
        return s


def _images() -> StreamDataset:
    return StreamDataset(
        {"img": (np.arange(2) * 0.1, [np.full((2, 2), 200, np.uint8)] * 2)}
    )


def test_a_numpy_scalar_keeps_its_dtype(tmp_path):
    """A numpy scalar parameter reloads with its dtype (uint8 * int64 must not
    overflow after load_chain).

    Review 2026-12-09.
    """
    view = _images().transform(Mul(np.int64(2)), in_place=False).inference("img")
    chain = load_chain(view.save(tmp_path / "c.json"), trusted=["test"])
    a, b = view.on(_images())[0].data["img"], chain.on(_images())[0].data["img"]
    assert b.dtype == a.dtype
    assert np.array_equal(a, b)


def test_a_chain_from_a_directly_built_view_stays_refused_after_load(tmp_path):
    """The opaque flag is saved: on() still refuses the reloaded chain.

    Review 2026-12-09: it replayed the chain without the view's work.
    """
    from apairo.core.synchronized_view import SynchronizedView

    stream = _stream()
    sync = SynchronizedView(stream, reference="lidar")
    view = sync.transform(Weights("m.pt"), in_place=False).inference("pred")
    with pytest.raises(ValueError, match="built directly"):
        view.on(_stream())
    chain = load_chain(view.save(tmp_path / "c.json"), trusted=["test"])
    with pytest.raises(ValueError, match="built directly"):
        chain.on(_stream())


def test_a_numpy_float64_scalar_keeps_its_dtype(tmp_path):
    """np.float64 is a Python float: it still reloads as a numpy scalar, so a
    float32 channel computes in float64 as before saving.

    Review 2026-12-09.
    """
    data = StreamDataset({"img": (np.arange(2) * 0.1, [np.ones(2, np.float32)] * 2)})
    view = data.transform(Mul(np.float64(0.5)), in_place=False).inference("img")
    chain = load_chain(view.save(tmp_path / "c.json"), trusted=["test"])
    a, b = view.on(data)[0].data["img"], chain.on(data)[0].data["img"]
    assert b.dtype == a.dtype


class Pair(NamedTuple):
    a: int
    b: np.ndarray


class Hold:
    """A step that only carries a value."""

    def __init__(self, value) -> None:
        self.value = value

    def __call__(self, x):
        return x


def _reloaded(value, tmp_path):
    view = _images().transform("img", Hold(value), in_place=False)
    chain = load_chain(
        view.inference("img").save(tmp_path / "c.json"), trusted=["test"]
    )
    (step,) = chain._final.steps
    return step.fn.value


@pytest.mark.parametrize(
    "value",
    [
        np.zeros((0, 3), np.float32),
        np.zeros((2, 0)),
        np.arange(6).reshape(1, 2, 3),
        np.array(["2020-01-01T00:00:00", "NaT"], "datetime64[ns]"),
        np.array([1, 2], "timedelta64[us]"),
        np.datetime64("2020-01-01T00:00:00", "ns"),
        np.datetime64("2020-01-01T00:00:00", "us"),
        np.timedelta64(3, "ms"),
    ],
    ids=repr,
)
def test_an_array_or_a_date_reloads_as_it_was(value, tmp_path):
    """CH-18: (0, 3) reloaded as (0,), and a saved date could not be read."""
    out = _reloaded(value, tmp_path)
    assert type(out) is type(value) and out.dtype == value.dtype
    assert out.shape == value.shape
    np.testing.assert_array_equal(out, value)


def test_a_named_tuple_reloads_as_itself(tmp_path):
    """CH-18: it reloaded as a plain tuple, without its fields."""
    out = _reloaded(Pair(1, np.arange(3)), tmp_path)
    assert type(out) is Pair and out.a == 1 and out.b.tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    "value",
    [
        np.complex64(1 + 2j),
        np.array([1j]),
        np.longdouble(1) / 3,
        np.ones(2, np.longdouble),
        np.bytes_(b"a"),
        np.array([b"a"]),
        np.zeros(2, [("a", "f4")]),
        np.zeros(1, [("a", "f4")])[0],
        pytest.param({1, "a"}, id="set"),
        {(1, 2)},
        {np.int64(1)},
    ],
    ids=repr,
)
def test_a_value_json_cannot_hold_is_refused_by_name(value, tmp_path):
    """CH-18: a raw TypeError at save(), or a file that could not be read."""
    with pytest.raises(ChainDeclarationError, match="Hold.value"):
        _reloaded(value, tmp_path)


def test_a_filter_predicate_is_not_saved(tmp_path):
    """CH-19: on() drops filters, yet save() refused one made with a lambda."""
    ds = _stream().synchronize(reference="lidar").filter(lambda s: True)
    view = ds.inference("lidar")
    chain = load_chain(view.save(tmp_path / "c.json"))
    assert len(ds) == 5 and len(chain.on(_stream())) == 6  # filters are dropped
