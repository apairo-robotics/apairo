"""The chain behind a dataset, as a recipe: prune it, replay it, save it.

A dataset built in notebook style records how it was made: each method that
returns a new dataset stores the call on its result (:mod:`apairo.core._ops`)
and each dataset keeps its transform steps (``_pipeline``). Read back from
the final dataset, that is a recipe from one or more *sources* (datasets
built directly, such as a ``RawDataset`` or a ``StreamDataset``) to the
samples a model consumes.

:meth:`AbstractDataset.inference` turns that recipe into the chain to deploy:

- steps that do not lead to the requested outputs are pruned, from what each
  step declares it reads and writes (:func:`step_io`);
- steps that only belong in training declare ``inference = False`` on their
  class (augmentations) and are removed;
- frame filters, caches and repeats are curation, not computation: they are
  kept on the original data and dropped when the chain runs on another
  source (:meth:`Chain.on`).

The result is a :class:`InferenceView`, a dataset like any other, with a
:attr:`~InferenceView.summary` of what was kept, removed and flagged.
"""

from __future__ import annotations

import inspect
import json
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from apairo.core._ops import Op
from apairo.core.abstract_dataset import (
    AbstractDataset,
    _ChannelStep,
    _PreprocessorStep,
)
from apairo.core.sample import Sample
from apairo.core.transform import Compose

if TYPE_CHECKING:
    from pathlib import Path

__all__ = [
    "Chain",
    "InferenceView",
    "Summary",
    "SummaryEntry",
    "step_io",
    "load_chain",
]

# Frame filters: curation of the original data, replayed there by index.
_FILTERS = frozenset({"filter", "filter_sequences", "filter_split"})
# Dropped wherever the chain runs: they change speed or epoch length, not values.
# Except a repeat() that later positions count on, kept on the data it was built
# on (see _positioned).
_PASSTHROUGH = frozenset({"cache", "repeat"})
# Nodes that keep the channels their dataset lists: a source; a cache, which
# lists what it stored; a concat, which keeps those its datasets share.
_KEYED = frozenset({None, "cache", "concat"})
_CAUSAL_STRATEGIES = frozenset({"previous", "latest"})

Channels = frozenset[str] | None  # None: any channel (unknown)


# --------------------------------------------------------------- step facts


def _name(fn: Any) -> str:
    """A readable label for a step or the callable inside it."""
    if isinstance(fn, _ChannelStep):
        return f"{_name(fn.fn)}({fn.key!r}" + (
            f" -> {fn.output!r})" if fn.output is not None else ")"
        )
    if isinstance(fn, _PreprocessorStep):
        return type(fn.preprocessor).__name__
    if isinstance(fn, Compose):
        return f"Compose([{', '.join(_name(t) for t in fn.transforms)}])"
    name = getattr(fn, "__name__", None)
    if name is None:
        return type(fn).__name__
    if name.startswith("<") or name in {"fn", "step", "inner", "wrapper"}:
        parts = getattr(fn, "__qualname__", "").split(".<locals>.")
        if len(parts) >= 2:
            return parts[-2].split(".")[-1]
    return name


def _declared(obj: Any, attr: str) -> frozenset[str] | None:
    keys = getattr(obj, attr, None)
    if isinstance(keys, str):
        return frozenset([keys])
    if isinstance(keys, (list, tuple, set, frozenset)):
        return frozenset(keys)
    return None


def _io(fn: Any) -> tuple[Channels, Channels]:
    """What a sample-level callable reads and writes, if it declares it."""
    if isinstance(fn, Compose):
        parts = [_io(t) for t in fn.transforms]
        if not parts or any(r is None or w is None for r, w in parts):
            return None, None
        reads: frozenset[str] = frozenset()
        writes: frozenset[str] = frozenset()
        for r, w in parts:
            reads |= r - writes  # type: ignore[operator]
            writes |= w  # type: ignore[operator]
        return reads, writes
    return _declared(fn, "input_keys"), _declared(fn, "output_keys")


def step_io(step: Callable) -> tuple[Channels, Channels]:
    """The channels a pipeline step reads and writes; ``None`` when unknown.

    - ``transform(key, fn, output=...)`` reads *key* and writes *output*
      (or *key*): known from the call itself.
    - ``transform(preprocessor)`` reads the preprocessor's ``input_keys`` and
      writes its outputs.
    - ``transform(fn)`` on a whole sample is opaque unless *fn* declares
      ``input_keys`` and ``output_keys`` (attributes or properties).
      A ``Compose`` of declared callables is declared.
    """
    if isinstance(step, _ChannelStep):
        return frozenset([step.key]), frozenset(
            [step.output if step.output is not None else step.key]
        )
    if isinstance(step, _PreprocessorStep):
        p = step.preprocessor
        outputs = [step.output] if step.output is not None else list(p.outputs)
        return frozenset(p.input_keys), frozenset(outputs)
    return _io(step)


def _training_only(fn: Any) -> bool:
    return getattr(fn, "inference", True) is False


def _strip_training(step: Callable) -> tuple[Callable | None, list[str]]:
    """*step* without its training-only parts, and the labels removed.

    ``None`` when the whole step is training-only. A ``Compose`` loses only
    the parts that are, so ``Compose([RangeFilter(), RandomRotation()])``
    keeps its filter.
    """

    def strip(fn: Any) -> tuple[Any | None, list[str]]:
        if _training_only(fn):
            return None, [_name(fn)]
        if isinstance(fn, Compose):
            kept, removed = [], []
            for part in fn.transforms:
                p, r = strip(part)
                removed += r
                if p is not None:
                    kept.append(p)
            if not removed:
                return fn, []
            return (Compose(kept) if kept else None), removed
        return fn, []

    if isinstance(step, _ChannelStep):
        if _training_only(step.fn):
            return None, [_name(step)]
        fn, removed = strip(step.fn)
        if fn is None:
            return None, removed
        return (step if fn is step.fn else _ChannelStep(step.key, fn, step.output)), (
            removed
        )
    if isinstance(step, _PreprocessorStep):
        return (
            (None, [_name(step)])
            if _training_only(step.preprocessor)
            else (
                step,
                [],
            )
        )
    return strip(step)


def _stateful(fn: Any) -> bool:
    inner = getattr(fn, "fn", None) or getattr(fn, "preprocessor", None) or fn
    return bool(getattr(inner, "stateful", False))


# ------------------------------------------------------------------ summary


@dataclass(frozen=True)
class SummaryEntry:
    """One line of a :class:`Summary`.

    Attributes:
        where: The dataset in the chain (``"RawDataset"``, ``"window"``, ...).
        item: The step or operation concerned.
        action: ``"kept"``, ``"removed"`` or ``"flag"``.
        reason: Why, in a few words.
    """

    where: str
    item: str
    action: str
    reason: str = ""


@dataclass
class Summary:
    """What :meth:`AbstractDataset.inference` kept, removed and flags.

    ``print(view.summary)`` lists every step; ``summary.removed`` and
    ``summary.flags`` give the entries to check before deploying.
    """

    outputs: list[str]
    entries: list[SummaryEntry] = field(default_factory=list)

    @property
    def kept(self) -> list[SummaryEntry]:
        return [e for e in self.entries if e.action == "kept"]

    @property
    def removed(self) -> list[SummaryEntry]:
        return [e for e in self.entries if e.action == "removed"]

    @property
    def flags(self) -> list[SummaryEntry]:
        return [e for e in self.entries if e.action == "flag"]

    def __str__(self) -> str:
        lines = [f"inference(outputs={self.outputs})"]
        marks = {"kept": "  kept    ", "removed": "  removed ", "flag": "  ⚠       "}
        for e in self.entries:
            reason = f"  -- {e.reason}" if e.reason else ""
            lines.append(f"{marks[e.action]}{e.where}: {e.item}{reason}")
        return "\n".join(lines)

    __repr__ = __str__


# ------------------------------------------------------------------- recipe


@dataclass(eq=False)
class _Node:
    """One dataset of the chain, detached from the live objects.

    A source has ``op is None``; any other node is ``inputs[0].<op>(...)``.
    ``steps`` and ``drop`` are its own transform pipeline.
    """

    op: str | None
    inputs: list[_Node]
    args: tuple
    kwargs: dict
    steps: list
    drop: set[str]
    label: str
    dataset: AbstractDataset | None = None  # the live source, on capture
    keys: list[str] | None = None  # the channels it lists, for _KEYED ones
    indices: np.ndarray | None = None  # a filter's kept frames
    opaque: bool = False  # a view built directly: its upstream is unknown
    required: Channels = None  # after pruning: what it must provide (None: any)
    source_id: int = 0  # a source's dataset: two states of one are one source
    ignored: list[str] = field(default_factory=list)  # steps synchronize() skips


def _looks_like_view(ds: AbstractDataset) -> bool:
    return any(hasattr(ds, a) for a in ("_parent", "_datasets", "datasets", "_cache"))


def _resolved_reference(ds: AbstractDataset) -> str | None:
    ref = getattr(ds, "reference", None)
    if ref is None and getattr(ds, "datasets", None):
        ref = getattr(ds.datasets[0], "reference", None)  # type: ignore[attr-defined]
    return ref if isinstance(ref, str) else None


def _own_steps(ds: AbstractDataset) -> tuple[list, set[str]]:
    """The steps registered on *ds* itself, and the channels they drop."""
    return (
        list(getattr(ds, "_pipeline", []) or []),
        set(getattr(ds, "_drop_keys", set()) or set()),
    )


def _pipelines_behind(ds: AbstractDataset) -> dict[int, tuple[list, set[str]]]:
    """The steps and dropped channels of *ds* and every dataset it came from,
    as they are now. cache() keeps them: what it stored has no later step."""
    out: dict[int, tuple[list, set[str]]] = {}
    todo = [ds]
    while todo:
        d = todo.pop()
        if id(d) in out:
            continue
        out[id(d)] = _own_steps(d)
        if isinstance(d, InferenceView):
            todo.append(d._inner)
        op = getattr(d, "_op", None)
        if op is not None:
            todo.extend(op.inputs)
    return out


class _Capture:
    """Reads a dataset's recipe, sharing the nodes the chain shares.

    One dataset gives several nodes when it is reached in several states: as
    it is now, and as a cache() stored it before a step was added in place.
    A node is thus identified by the dataset, its steps and its inputs.
    """

    def __init__(self) -> None:
        # The frozen steps are kept beside each node, so their ids stay unique.
        self._visited: dict[tuple, tuple[_Node, dict | None]] = {}
        self._nodes: dict[tuple, _Node] = {}

    def node(
        self,
        ds: AbstractDataset,
        frozen: dict[int, tuple[list, set[str]]] | None = None,
        stored: bool = False,
    ) -> _Node:
        """The recipe that produced *ds*.

        *frozen* holds the steps a cache() stored for the datasets behind it:
        they replace the current ones, which may have grown since. *stored*
        leaves the steps of *ds* itself out: its consumer reads the stored
        channels.
        """
        visit = (id(ds), id(frozen), stored)
        if visit not in self._visited:
            self._visited[visit] = (self._read(ds, frozen, stored), frozen)
        return self._visited[visit][0]

    def _read(self, ds: AbstractDataset, frozen: dict | None, stored: bool) -> _Node:
        def steps_of(d: AbstractDataset) -> tuple[list, set[str]]:
            return frozen[id(d)] if frozen and id(d) in frozen else _own_steps(d)

        steps, drop = ([], set()) if stored else steps_of(ds)
        if isinstance(ds, InferenceView):
            # The steps registered on the view itself apply after its outputs.
            node = _Node(
                "select",
                [self.node(ds._inner, frozen)],
                (list(ds._outputs),),
                {},
                steps,
                drop,
                "select",
            )
            return self._shared(ds, node)
        op = getattr(ds, "_op", None)
        if op is None:
            node = _Node(
                None,
                [],
                (),
                {},
                steps,
                drop,
                type(ds).__name__,
                dataset=ds,
                source_id=id(ds),
                keys=list(ds.keys),
                opaque=_looks_like_view(ds),
            )
            return self._shared(ds, node)
        if op.name == "cache":
            # What the cache stored is fixed: its ancestors keep the steps they
            # had when cache() ran, whatever was registered on them since.
            frozen = {**(frozen or {}), **getattr(ds, "_upstream_pipelines", {})}
        kwargs = dict(op.kwargs)
        ignored: list[str] = []
        if op.name == "synchronize":
            kwargs = _bind(op, "synchronize")
            if kwargs.get("reference") is None:
                kwargs["reference"] = _resolved_reference(ds)
                kwargs["_reference_resolved"] = True
            ignored = [_name(step) for step in steps_of(op.inputs[0])[0]]
        node = _Node(
            op.name,
            # synchronize() reads the stored channels: the steps registered on
            # its input before it are not part of the chain.
            [self.node(i, frozen, op.name == "synchronize") for i in op.inputs],
            op.args,
            kwargs,
            steps,
            drop,
            op.name,
            keys=list(ds.keys) if op.name in _KEYED else None,
            indices=getattr(ds, "indices", None) if op.name in _FILTERS else None,
            ignored=ignored,
        )
        return self._shared(ds, node)

    def _shared(self, ds: AbstractDataset, node: _Node) -> _Node:
        """The node already read for *ds* in this state, else *node*."""
        state = (
            id(ds),
            tuple(map(id, node.steps)),
            frozenset(node.drop),
            tuple(map(id, node.inputs)),
        )
        return self._nodes.setdefault(state, node)


def _bind(op: Any, name: str) -> dict:
    """*op*'s arguments by parameter name (``self`` and datasets excluded)."""
    method = getattr(type(op.inputs[0]), name)
    bound = inspect.signature(method).bind(op.inputs[0], *op.args, **op.kwargs)
    bound.apply_defaults()
    return {k: v for k, v in bound.arguments.items() if k != "self"}


def _topological(final: _Node) -> list[_Node]:
    """Nodes from *final* to the sources, every consumer before its inputs."""
    order: list[_Node] = []
    seen: set[int] = set()

    def visit(n: _Node) -> None:
        if id(n) in seen:
            return
        seen.add(id(n))
        for i in n.inputs:
            visit(i)
        order.append(n)

    visit(final)
    return order[::-1]


def _sources(final: _Node) -> list[_Node]:
    return [n for n in _topological(final) if n.op is None]


def _source_ids(final: _Node) -> set[int]:
    """The distinct datasets the recipe starts from."""
    return {n.source_id for n in _sources(final)}


def _union(a: Channels, b: Channels) -> Channels:
    return None if a is None or b is None else a | b


def _param(node: _Node, name: str, position: int, default: Any = None) -> Any:
    if name in node.kwargs:
        return node.kwargs[name]
    return node.args[position] if len(node.args) > position else default


# ------------------------------------------------------------------ pruning


def _prune(final: _Node, outputs: list[str], report: list[SummaryEntry]) -> _Node:
    """A copy of the recipe keeping only what *outputs* need, outside training."""
    order = _topological(final)
    required: dict[int, Channels] = {id(final): frozenset(outputs)}
    pruned: dict[int, _Node] = {}
    per_node: dict[int, list[SummaryEntry]] = {}

    for node in order:
        need = required.get(id(node), frozenset())
        provided = need
        where = node.label
        kept: list = []
        local: list[SummaryEntry] = []
        for step in reversed(node.steps):
            step2, removed = _strip_training(step)
            for label in removed:
                local.append(SummaryEntry(where, label, "removed", "training only"))
            if step2 is None:
                continue
            reads, writes = step_io(step2)
            if writes is not None and need is not None and not (writes & need):
                local.append(
                    SummaryEntry(
                        where, _name(step2), "removed", "does not lead to the outputs"
                    )
                )
                continue
            kept.append(step2)
            local.append(SummaryEntry(where, _name(step2), "kept"))
            if _stateful(step2):
                local.append(
                    SummaryEntry(
                        where,
                        _name(step2),
                        "flag",
                        "keeps state: depends on read order, behaves differently "
                        "on a stream",
                    )
                )
            if reads is None or writes is None:
                local.append(
                    SummaryEntry(
                        where,
                        _name(step2),
                        "flag",
                        "opaque: declares no input_keys / output_keys, so every "
                        "step before it is kept",
                    )
                )
                need = None
            elif need is not None:
                need = (need - writes) | reads
        kept.reverse()
        local.reverse()
        per_node[id(node)] = local

        for label in reversed(node.ignored):
            local.insert(
                0,
                SummaryEntry(
                    node.inputs[0].label,
                    label,
                    "removed",
                    "registered before synchronize, which reads the stored channels",
                ),
            )
        args, kwargs = node.args, node.kwargs
        if node.op == "select":
            # A channel pruned upstream, or that a source need not have, must
            # not be selected either.
            selected = _param(node, "keys", 0, [])
            args, kwargs = ([k for k in selected if need is None or k in need],), {}
        keys = node.keys
        if node.op == "concat":
            have = [_provides(i) for i in node.inputs]
            read = _needed_by_op(node, need, 0, [])
            keys = [
                k
                for k in node.keys or []
                if (read is None or k in read)
                and all(h is None or k in h for h in have)
            ]

        for i, inp in enumerate(node.inputs):
            need_in = _needed_by_op(node, need, i, local)
            required[id(inp)] = (
                need_in
                if id(inp) not in required
                else _union(required[id(inp)], need_in)
            )
        pruned[id(node)] = _Node(
            node.op,
            [],
            args,
            kwargs,
            kept,
            {k for k in node.drop if any(_writes(s, k) for s in kept)},
            node.label,
            dataset=node.dataset,
            keys=keys,
            indices=node.indices,
            opaque=node.opaque,
            required=need if node.op is None else provided,
            source_id=node.source_id,
        )

    for node in order:
        pruned[id(node)].inputs = [pruned[id(i)] for i in node.inputs]
    for node in reversed(order):  # sources first: the order the chain runs
        report.extend(per_node[id(node)])
    return pruned[id(final)]


def _writes(step: Callable, key: str) -> bool:
    w = step_io(step)[1]
    return w is None or key in w


def _needed_by_op(
    node: _Node, need: Channels, i: int, report: list[SummaryEntry]
) -> Channels:
    """What input *i* of *node* must provide for *node* to provide *need*."""
    if node.op == "select":
        keys = frozenset(_param(node, "keys", 0, []))
        return keys if need is None else need & keys
    if node.op == "window":
        reduce = _param(node, "reduce", 2)
        reads, writes = _io(reduce)
        if reads is None:
            report.append(
                SummaryEntry(
                    "window",
                    _name(reduce),
                    "flag",
                    "reducer declares no input_keys: every channel is kept upstream",
                )
            )
            return None
        if need is None:
            return None
        # What the reducer writes is made by the window, not read upstream.
        return (need - (writes or frozenset())) | reads
    if node.op == "synchronize":
        # synchronize reads its parent's raw channels; the reference must stay.
        ref = node.kwargs.get("reference")
        if need is None or not isinstance(ref, str):
            return None
        return need | {ref}
    if need is None:
        return None
    if node.op == "join":
        # Each input is asked for what it provides: another one has the rest.
        provided = _provides(node.inputs[i])
        return need if provided is None else need & provided
    if node.op == "concat":
        # concat() needs a channel its datasets share, even if none is read.
        shared = _keys_of(node)
        return need if need & shared else need | frozenset(sorted(shared)[:1])
    return need


# ---------------------------------------------------------------- flagging


def _unread_by_on(node: _Node) -> list[str]:
    """The channels given a method or tolerance in a synchronize *node* that
    the chain never reads: on() ignores both (see :func:`_only_needed`)."""
    keep = node.inputs[0].required
    if keep is None:
        return []
    named: set[str] = set()
    for arg, default in (("method", "previous"), ("tolerance", None)):
        given = node.kwargs.get(arg, default)
        if isinstance(given, dict):
            named |= set(given)
        elif given != default:
            named |= set(_provides(node.inputs[0]) or ())
    return sorted(named - keep)


def _positioned(final: _Node) -> set[int]:
    """The nodes whose frames are picked (a filter) or paired (a join) by
    position further down the chain: their length must stay what it was."""
    below: set[int] = set()
    for node in _topological(final):
        if node.op in _FILTERS or node.op == "join" or id(node) in below:
            below.update(map(id, node.inputs))
    return below


def _flag_ops(final: _Node, report: list[SummaryEntry]) -> None:
    sources = _sources(final)
    positioned = _positioned(final)
    for node in _topological(final):
        if node.op == "synchronize":
            ref = node.kwargs.get("reference")
            if node.kwargs.get("_reference_resolved", False) and ref is not None:
                report.append(
                    SummaryEntry(
                        "synchronize",
                        f"reference={ref!r}",
                        "flag",
                        "resolved from reference=None (the lowest-rate channel); "
                        "fixed so another source uses the same clock",
                    )
                )
            if ref is not None and not isinstance(ref, str):
                report.append(
                    SummaryEntry(
                        "synchronize",
                        "reference=<array>",
                        "flag",
                        "an explicit clock cannot be replayed on another source",
                    )
                )
            unread = _unread_by_on(node)
            if unread:
                report.append(
                    SummaryEntry(
                        "synchronize",
                        ", ".join(unread),
                        "flag",
                        "not read by the chain: .on() ignores their method/tolerance",
                    )
                )
            for channel, why in _non_causal(node.kwargs.get("method", "previous")):
                report.append(
                    SummaryEntry(
                        "synchronize", f"{channel}: {why}", "flag", "non-causal"
                    )
                )
        elif node.op in _FILTERS:
            report.append(
                SummaryEntry(
                    node.op,
                    f"{len(node.indices) if node.indices is not None else '?'} frames",
                    "flag",
                    "kept on this data, dropped by .on() on another source",
                )
            )
        elif node.op == "repeat" and id(node) in positioned:
            report.append(
                SummaryEntry(
                    "repeat",
                    "repeat",
                    "flag",
                    "kept on this data, where later frames are picked by "
                    "position; dropped by .on() on another source",
                )
            )
        elif node.op in _PASSTHROUGH:
            report.append(
                SummaryEntry(node.op, node.op, "removed", "speed or epoch length only")
            )
        elif node.op == "join":
            for inp in node.inputs[1:]:
                if not _source_ids(inp) & _source_ids(node.inputs[0]):
                    report.append(
                        SummaryEntry(
                            "join",
                            " + ".join(s.label for s in _sources(inp)),
                            "flag",
                            "joins a second source: it must be available online",
                        )
                    )
    for s in sources:
        if s.opaque:
            report.append(
                SummaryEntry(
                    s.label,
                    s.label,
                    "flag",
                    "built directly, not through a dataset method: what is "
                    "upstream of it is not inspected",
                )
            )


def _non_causal(method: Any) -> list[tuple[str, str]]:
    from apairo.core.interpolator import Interpolator

    items = method.items() if isinstance(method, dict) else [("*", method)]
    out = []
    for channel, strategy in items:
        if isinstance(strategy, str):
            if strategy not in _CAUSAL_STRATEGIES:
                out.append((channel, f"{strategy!r} needs a later event"))
        elif isinstance(strategy, Interpolator):
            out.append(
                (
                    channel,
                    f"{type(strategy).__name__} interpolates up to the next event",
                )
            )
        else:
            out.append((channel, f"custom matching {_name(strategy)} (unknown)"))
    return out


# ------------------------------------------------------------------ replay


def _keep_channels(ds: AbstractDataset, keep: frozenset[str]) -> None:
    """Restrict a view on() just built to *keep*: on a root, each sequence's
    view too, which otherwise reads every channel of its frames."""
    for child in getattr(ds, "datasets", ()):
        _keep_channels(child, keep)
    ds.keys = [k for k in ds.keys if k in keep]


def _value_id(value: Any) -> str:
    """What identifies *value* in a chain: its declaration, so that two copies
    are one (after a reload, say), or the object when it has none."""
    from apairo.core.chain_io import ChainDeclarationError, _encode

    try:
        return json.dumps(_encode(value, ""), sort_keys=True)
    except (ChainDeclarationError, RecursionError):
        return f"{type(value).__name__} at {id(value)}"


def _replayed(node: _Node, memo: dict[int, tuple]) -> tuple:
    """What on() runs for *node*, as a value: equal for two nodes that give
    the same frames on a new source, where filters, caches and repeats are
    dropped."""
    if id(node) not in memo:
        ins = tuple(_replayed(i, memo) for i in node.inputs)
        if node.op is None:
            run: tuple = ("source", node.source_id)
        elif node.op in _FILTERS | _PASSTHROUGH:
            run = ins[0]
        elif node.op == "concat" and len(set(ins)) == 1:
            run = ins[0]
        else:
            args = tuple(map(_value_id, node.args))
            kwargs = tuple(sorted((k, _value_id(v)) for k, v in node.kwargs.items()))
            run = (node.op, ins, args, kwargs)
        if node.steps:
            steps = tuple(map(_value_id, node.steps))
            run = ("steps", run, steps, tuple(sorted(node.drop)))
        memo[id(node)] = run
    return memo[id(node)]


def _build(
    node: _Node,
    sources: dict[int, AbstractDataset],
    deploy: bool,
    memo: dict[int, AbstractDataset],
    repeats: set[int] | frozenset = frozenset(),
) -> AbstractDataset:
    """Run the recipe: each operation called again on rebuilt inputs.
    *repeats* are the repeat() nodes to run; the others change nothing."""
    if id(node) in memo:
        return memo[id(node)]
    if node.op is None:
        base = sources[id(node)]
        inherited = list(getattr(base, "_pipeline", []) or []) if deploy else []
        drop = set(getattr(base, "_drop_keys", set()) or set()) if deploy else set()
        out = base._branch()
        out._pipeline = inherited + list(node.steps)
        out._drop_keys = drop | node.drop
        memo[id(node)] = out
        return out

    ins = [_build(i, sources, deploy, memo, repeats) for i in node.inputs]
    if node.op == "concat" and not deploy:
        # concat() keeps the channels its datasets list. Pruned, they may no
        # longer list one they still give: published before a cache that is
        # gone, or written over by a step that does not read it.
        ins = [i.select(node.keys or []) if i.is_synchronous else i for i in ins]
    if node.op in _FILTERS:
        if deploy:
            built = ins[0]
        else:
            from apairo.core.filtered_view import FilteredView

            built = FilteredView(ins[0], node.indices)
            # the call it stands for, so a chain read from it goes on upstream
            built._op = Op(node.op, (ins[0],), node.args, node.kwargs)
    elif node.op == "repeat" and id(node) in repeats:
        from apairo.dataset.concat import _Repeated

        built = _Repeated([ins[0]] * _param(node, "n", 0))
        built._op = Op(node.op, (ins[0],), node.args, node.kwargs)
    elif node.op in _PASSTHROUGH:
        built = ins[0]
    elif node.op == "concat" and deploy:
        # Without their filters, parts of one recording are that recording:
        # once is enough, as for repeat().
        runs: dict[int, tuple] = {}
        if len({_replayed(i, runs) for i in node.inputs}) > 1:
            raise ValueError(
                "The chain concatenates datasets made from one source by "
                "different steps, so on() would give each frame of the new "
                "source once per variant. Run inference() on the one to deploy."
            )
        built = ins[0]
    elif node.op == "synchronize":
        kwargs = {k: v for k, v in node.kwargs.items() if not k.startswith("_")}
        # An unknown need (an opaque step) is every channel the original had.
        read = node.inputs[0]
        keep = (
            read.required if read.required is not None else frozenset(read.keys or ())
        )
        if not deploy and node.kwargs.get("_reference_resolved"):
            # On its own data the view keeps the original call: each
            # sequence picks its own reference. The frozen one is for on().
            kwargs["reference"] = None
        if deploy:
            kwargs = _only_needed(kwargs, list(ins[0].keys), keep)
        with warnings.catch_warnings():
            # Replaying reproduces the original call, whose warning (steps
            # registered before synchronize() are not applied) was already
            # given when the chain was built.
            warnings.filterwarnings(
                "ignore", message="synchronize\\(\\) reads the stored"
            )
            warnings.filterwarnings(
                "ignore", message="synchronize\\(\\) without reference picked"
            )
            warnings.filterwarnings("ignore", message="Channel .* is not in method=")
            built = ins[0].synchronize(**kwargs)
        if deploy:
            _keep_channels(built, keep)  # a fresh view
    else:
        method = getattr(ins[0], node.op)
        built = method(*ins[1:], *node.args, **node.kwargs)

    out = built._branch()
    out._pipeline = list(getattr(built, "_pipeline", []) or []) + list(node.steps)
    out._drop_keys = set(getattr(built, "_drop_keys", set()) or set()) | node.drop
    memo[id(node)] = out
    return out


def _only_needed(kwargs: dict, keys: list[str], keep: frozenset[str]) -> dict:
    """synchronize()'s arguments on a source, as if it held *keep* only.

    The strategies and tolerances of the channels the chain does not read are
    dropped, and these channels are matched to the nearest event without
    bound: they never drop a frame. A full recording then gives the frames of
    a live source that subscribes to *keep* alone.
    """
    unread = [k for k in keys if k not in keep]
    method, tolerance = kwargs.get("method"), kwargs.get("tolerance")
    if isinstance(method, dict) or unread:
        given = method if isinstance(method, dict) else dict.fromkeys(keys, method)
        method = {k: v for k, v in given.items() if k in keep and k in keys}
        method.update(dict.fromkeys(unread, "nearest"))
    if isinstance(tolerance, dict):
        tolerance = {k: v for k, v in tolerance.items() if k in keep and k in keys}
    elif unread and tolerance is not None:
        tolerance = {k: tolerance for k in keys if k in keep}
    return {**kwargs, "method": method, "tolerance": tolerance}


def _provides(node: _Node) -> Channels:
    """The channels *node*'s samples hold, when it can be told."""
    if node.op is None:
        if node.opaque:
            return None
        have: Channels = frozenset(node.keys or [])
    elif node.op == "select":
        have = frozenset(_param(node, "keys", 0, []))
    elif node.op == "join":
        have = frozenset()
        for i in node.inputs:
            have = _union(have, _provides(i))
    elif node.op == "concat":
        # concat() projects on its datasets' common keys, which do not list
        # what their steps publish.
        have = _keys_of(node)
    elif node.op == "cache":
        have = _keys_of(node) | (_provides(node.inputs[0]) or frozenset())
    elif node.op == "window":
        _, writes = _io(_param(node, "reduce", 2))
        have = _union(_provides(node.inputs[0]), writes)
    else:
        have = _provides(node.inputs[0])
    for step in node.steps:
        kept, _ = _strip_training(step)
        if kept is not None:
            have = _union(have, step_io(kept)[1])
    return None if have is None else have - node.drop


def _keys_of(node: _Node) -> frozenset[str]:
    """The ``keys`` of the dataset *node* stands for. Unlike its samples, they
    leave out what its steps publish."""
    if node.op in _KEYED:
        return frozenset(node.keys or [])
    if node.op == "select":
        return frozenset(_param(node, "keys", 0, []))
    keys = [_keys_of(i) for i in node.inputs]
    if node.op == "join":
        return frozenset().union(*keys)
    return keys[0]


# -------------------------------------------------------------------- chain


class Chain:
    """A pruned recipe, ready to run on its original data or another source.

    Obtained from :attr:`InferenceView.chain` or :func:`load_chain`. Holds no
    data: :meth:`on` runs it on a source.
    """

    def __init__(self, final: _Node, outputs: list[str], summary: Summary) -> None:
        self._final = final
        self._outputs = list(outputs)
        self._summary = summary

    @property
    def outputs(self) -> list[str]:
        return list(self._outputs)

    @property
    def summary(self) -> Summary:
        return self._summary

    @property
    def sources(self) -> list[str]:
        """The class names of the sources the chain was built on."""
        return list({s.source_id: s.label for s in _sources(self._final)}.values())

    @property
    def reference(self) -> str | None:
        """The channel whose clock the chain follows: the reference of its
        ``synchronize`` closest to the source, or ``None`` without one (each
        event of the source is then a frame)."""
        for node in reversed(_topological(self._final)):  # sources first
            if node.op == "synchronize":
                ref = node.kwargs.get("reference")
                return ref if isinstance(ref, str) else None
        return None

    @property
    def lookback(self) -> int:
        """How many earlier reference frames one output can read: the reach of
        the chain's ``window`` operations (``(size - 1) * stride`` each). A
        stream executor keeps at least this many past frames."""
        reach = 0
        for node in _topological(self._final):
            if node.op == "window":
                size = int(_param(node, "size", 0, 1))
                stride = int(_param(node, "stride", 1, 1))
                reach += (size - 1) * stride
        return reach

    @property
    def causal(self) -> bool:
        """Whether every output depends on past events only."""
        return not any(e.reason == "non-causal" for e in self._summary.flags)

    def channels_needed(self) -> list[str] | None:
        """The channels a new source must provide; ``None`` when unknown."""
        (_,) = _source_ids(self._final)
        needed: Channels = frozenset()
        for src in _sources(self._final):
            needed = _union(needed, src.required)
        return sorted(needed) if needed is not None else src.keys

    def on(self, source: AbstractDataset) -> InferenceView:
        """Run the chain on *source* instead of the data it was built on.

        *source* must provide the channels the chain reads, under the same
        names (see :meth:`channels_needed`). Every operation is called again
        on it -- ``synchronize`` with the same reference and strategies,
        ``window`` with the same reducer -- and the steps registered on the
        original source are registered on *source*. Frame filters, caches and
        repeats are dropped: they selected or repeated frames of the original
        data. So is a ``concat`` of parts of one dataset
        (``ds.filter(a).concat(ds.filter(b))``), the same chain once its
        filters are gone.

        ``synchronize`` sees *source* as if it held :meth:`channels_needed`
        only, as a live source subscribed to them does: a channel the chain
        does not read never drops a frame, and its entries in ``method`` and
        ``tolerance`` are ignored. On a recording with more channels, on()
        can thus give frames that the training data, synchronized on all of
        them, did not have.

        Raises:
            ValueError: If the chain has several sources (``join`` with a
                second dataset, ``concat``) or concatenates variants of one,
                was built on a view whose upstream is unknown, or *source*
                lacks a channel.
        """
        if len(self.sources) != 1:
            raise ValueError(
                f"on() replaces the one source of a chain; this chain has "
                f"{len(self.sources)} ({', '.join(self.sources)}), through "
                f"join() or concat(). Run each branch's chain on its own source "
                f"and join the results."
            )
        sources = _sources(self._final)
        src = sources[0]
        if src.opaque:
            raise ValueError(
                f"The chain starts at a {src.label} built directly, not through a "
                f"dataset method, so what produced it is unknown and cannot be "
                f"replayed. Build it with the dataset methods (filter, select, "
                f"synchronize, ...)."
            )
        for node in _topological(self._final):
            ref = node.kwargs.get("reference") if node.op == "synchronize" else None
            if ref is not None and not isinstance(ref, str):
                raise ValueError(
                    "synchronize() was given an explicit clock array: it belongs "
                    "to the original recording and cannot be replayed on another "
                    "source. Synchronize on a channel name."
                )
        needed = self.channels_needed() or []
        missing = sorted(set(needed) - set(source.keys))
        if missing:
            raise ValueError(
                f"The source lacks channels the chain reads: {missing} (it has "
                f"{sorted(source.keys)}). Name the source's channels as the "
                f"training data's, e.g. a topic mapping."
            )
        inner = _build(
            self._final, {id(s): source for s in sources}, deploy=True, memo={}
        )
        return InferenceView(inner, self._outputs, self)

    def save(self, path: str | Path) -> Path:
        """Write the chain as a JSON declaration (see :mod:`apairo.core.chain_io`)."""
        from apairo.core.chain_io import save_chain

        return save_chain(self, path)

    def __repr__(self) -> str:
        return f"Chain(outputs={self._outputs}, sources={self.sources})"


def load_chain(path: str | Path, *, trusted: Iterable[str] = ()) -> Chain:
    """Read a chain written by :meth:`Chain.save` -- see :mod:`apairo.core.chain_io`."""
    from apairo.core.chain_io import load_chain as _load

    return _load(path, trusted=trusted)


def inference(
    ds: AbstractDataset, outputs: str | list[str], causal: bool = False
) -> InferenceView:
    """Implementation of :meth:`AbstractDataset.inference`."""
    outputs = [outputs] if isinstance(outputs, str) else list(outputs)
    if not outputs:
        raise ValueError("inference() needs at least one output channel.")
    captured = _Capture().node(ds)
    have = _provides(captured)
    unknown = [
        o for o in outputs if o in captured.drop or (have is not None and o not in have)
    ]
    if unknown:
        available = "" if have is None else f" Available: {sorted(have)}."
        raise ValueError(
            f"inference(outputs=...) names channels the chain does not "
            f"produce: {unknown}.{available}"
        )
    entries: list[SummaryEntry] = []
    final = _prune(captured, outputs, entries)
    _flag_ops(final, entries)
    summary = Summary(outputs, entries)
    if causal:
        non_causal = [e for e in summary.flags if e.reason == "non-causal"]
        if non_causal:
            raise ValueError(
                "inference(causal=True): the chain needs future events: "
                + "; ".join(e.item for e in non_causal)
                + ". Use method='previous' for these channels."
            )
    sources = {id(n): n.dataset for n in _sources(final)}
    inner = _build(
        final,
        sources,  # type: ignore[arg-type]
        deploy=False,
        memo={},
        repeats=_positioned(final),
    )
    return InferenceView(inner, outputs, Chain(final, outputs, summary))


# ------------------------------------------------------------- the dataset


class InferenceView(AbstractDataset):
    """The chain of a dataset as deployed: only what *outputs* need, without
    training-only steps. Returned by :meth:`AbstractDataset.inference`.

    A full dataset: index it, iterate it, hand it to a ``DataLoader``. Its
    samples hold the requested outputs only. :meth:`on` runs the same chain
    on another source; :meth:`save` writes it beside a model checkpoint.
    """

    def __init__(
        self, inner: AbstractDataset, outputs: list[str], chain: Chain
    ) -> None:
        self._inner = inner
        self._outputs = list(outputs)
        self._chain = chain

    @property
    def outputs(self) -> list[str]:
        """The channels of the samples: those asked of inference(), and those
        published since by steps registered on the view (which its ``keys``
        leave out, as on any dataset)."""
        steps, drop = _own_steps(self)
        out = dict.fromkeys(self._outputs)
        for step in steps:
            kept, _ = _strip_training(step)
            if kept is not None:
                out.update(dict.fromkeys(sorted(step_io(kept)[1] or ())))
        return [k for k in out if k not in drop]

    @property
    def keys(self) -> list[str]:
        return list(self._outputs)

    @keys.setter
    def keys(self, keys) -> None:
        raise AttributeError("An inference view's channels are its outputs.")

    @property
    def summary(self) -> Summary:
        """What the chain kept, removed and flags -- ``print()`` it."""
        return self.chain.summary

    @property
    def chain(self) -> Chain:
        # Steps registered on the view itself came after the chain was
        # built: read it again so on() and save() carry them.
        if getattr(self, "_pipeline", None) or getattr(self, "_drop_keys", None):
            return inference(self, self.outputs).chain
        return self._chain

    @property
    def is_synchronous(self) -> bool:
        return self._inner.is_synchronous

    @property
    def root_dir(self):
        return getattr(self._inner, "root_dir", None)

    @property
    def frame_sequence_ids(self) -> np.ndarray:
        return self._inner.frame_sequence_ids

    @property
    def frame_stems(self) -> np.ndarray:
        return self._inner.frame_stems

    @property
    def frame_channel_ids(self) -> np.ndarray:
        return self._inner.frame_channel_ids

    def _frame_source(self) -> tuple[AbstractDataset, None]:
        return self._inner, None

    def frame_info(self, idx: int):
        return self._inner.frame_info(idx)

    def on(self, source: AbstractDataset) -> InferenceView:
        """The same chain on another source -- see :meth:`Chain.on`."""
        return self.chain.on(source)

    def save(self, path: str | Path) -> Path:
        """Write the chain as a declaration -- see :meth:`Chain.save`."""
        return self.chain.save(path)

    def __len__(self) -> int:
        return len(self._inner)

    def _load(self, idx: int) -> Sample:
        sample = self._inner[idx]
        missing = [k for k in self._outputs if k not in sample.data]
        if missing:
            raise KeyError(
                f"inference outputs {missing} are absent from the sample (it "
                f"holds {sorted(sample.data)})."
            )
        return Sample(
            data={k: sample.data[k] for k in self._outputs},
            timestamp=sample.timestamp,
        )

    def __repr__(self) -> str:
        return (
            f"InferenceView(n={len(self)}, outputs={self.outputs}, "
            f"sources={self._chain.sources})"
        )
