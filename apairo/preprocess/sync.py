"""The synchronization a preprocess runs over: what ``sync=`` accepts, and what
``.apairo`` keeps of it.

An output computed from channels on different clocks depends on how they were
paired as much as on the preprocessor. The pairing is therefore re-derived by
the runner from its parameters, on the dataset it opens itself, and those
parameters are recorded with the output. A pairing that cannot be written down
-- a lambda as matcher, an external clock, a transform or a filter on top of the
view -- is refused rather than left out of the record.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from apairo.core.views import _real_names, source_fingerprints

if TYPE_CHECKING:
    from apairo.core.synchronized_view import SynchronizedView

_PARAMETERS = ("reference", "method", "tolerance")
_MATCHES = ("previous", "next", "nearest")


class SyncRequest(NamedTuple):
    """A validated ``sync=``: the arguments of ``synchronize()``, the channels
    they involve besides the inputs, and the views to agree with, if given."""

    arguments: dict[str, Any]
    channels: list[str]
    views: list[SynchronizedView] | None


def read_request(sync: Any) -> SyncRequest:
    """``sync=`` as given to ``run_preprocess``: a mapping of ``synchronize()``
    arguments, or the view ``synchronize()`` or ``load_view()`` returned."""
    if isinstance(sync, Mapping):
        unknown = sorted(str(k) for k in set(sync) - set(_PARAMETERS))
        if unknown:
            raise ValueError(
                f"sync= takes the arguments of synchronize() "
                f"({', '.join(_PARAMETERS)}), not {', '.join(unknown)}."
            )
        reference = _named_reference(sync.get("reference"))
        return SyncRequest(dict(sync), [reference], None)
    views = _views_of(sync)
    for view in views:
        _named_reference(view.reference)
    first = views[0]
    parameters = [_declared(view) for view in views]
    if any(p != parameters[0] for p in parameters):
        raise ValueError(
            "The view given as sync= is not synchronized the same way in every "
            "sequence (reference, method or tolerance differ), so one output "
            "channel would not mean one thing. Name the reference, and use one "
            "method and one tolerance."
        )
    return SyncRequest(
        {
            "reference": first.reference,
            "method": dict(first._strategies),
            "tolerance": first._tolerance,
        },
        list(first._strategies),
        views,
    )


def _named_reference(reference: Any) -> str:
    if not isinstance(reference, str):
        given = "none was given" if reference is None else "an external clock was given"
        raise ValueError(
            f"sync= needs the name of a reference channel, and {given}: the "
            f"output is stamped by that channel's clock, and .apairo records "
            f"its name. Pass sync={{'reference': '<channel>', ...}}."
        )
    return reference


def _views_of(sync: Any) -> list[SynchronizedView]:
    """The per-sequence views behind *sync*, refusing anything that is not
    exactly a synchronization."""
    from apairo.core.synchronized_view import SynchronizedView
    from apairo.dataset.concat import SynchronizedSequences

    parts = [sync]
    if isinstance(sync, SynchronizedSequences):
        parts = list(sync.datasets)
    if not parts or not all(isinstance(p, SynchronizedView) for p in parts):
        raise TypeError(
            f"sync= takes the arguments of synchronize() as a dict, or the view "
            f"synchronize() or load_view() returned, not a {type(sync).__name__}. "
            f"A step on top of the view (filter, select, cache, window...) is not "
            f"part of the synchronization and could not be recorded: give the "
            f"view itself, and let the preprocessor do the rest."
        )
    if any(
        getattr(d, "_pipeline", None) or getattr(d, "_drop_keys", None)
        for d in (sync, *parts)
    ):
        raise ValueError(
            "The view given as sync= has transform steps registered on it. They "
            "would change the output without being recorded: give the view "
            "without them, and apply them in the preprocessor."
        )
    return parts


def synchronize(dataset: Any, request: SyncRequest, label: str) -> list:
    """One :class:`SynchronizedView` per sequence of *dataset*, matched afresh.

    A view given by the user has to come out identical: it may have been built
    under another declaration, or over other sequences, and what is recorded
    would then not be what was computed."""
    view = dataset.synchronize(**request.arguments)
    is_root = getattr(dataset, "_is_root", False)
    views = list(view.datasets) if is_root else [view]
    if request.views is not None:
        _check_same(views, request.views)
    for v in views:
        if len(v) == 0:
            raise ValueError(
                f"{label}: in '{Path(v.root_dir).name}', no frame of the reference "
                f"'{v.reference}' has a match in every channel within the "
                f"tolerance, so there is nothing to compute. Nothing was written."
            )
    return views


def _check_same(fresh: list, given: list) -> None:
    def directories(views: list) -> list[Path | None]:
        return [
            None if v.root_dir is None else Path(v.root_dir).resolve() for v in views
        ]

    if directories(fresh) != directories(given):
        raise ValueError(
            "The view given as sync= does not cover the sequences this run "
            "writes to. Synchronize the dataset the preprocess runs on, or pass "
            "the parameters: sync={'reference': ..., 'method': ..., "
            "'tolerance': ...}."
        )
    for a, b in zip(fresh, given, strict=True):
        if not np.array_equal(a.reference_timestamps, b.reference_timestamps) or any(
            not np.array_equal(a.frame_indices[key], b.frame_indices[key])
            for key in b.frame_indices
        ):
            raise ValueError(
                f"The view given as sync= does not match what its parameters "
                f"give in '{Path(a.root_dir).name}' as this run opens it: the "
                f"data changed since, or the view was opened through another "
                f"declaration (pass the same declare=)."
            )


def _declared(view: SynchronizedView) -> dict[str, Any]:
    """The parameters of *view*, in full and as YAML can hold them: every
    channel's strategy and tolerance, under the channels' real names."""
    from apairo.core.chain_io import ChainDeclarationError, _encode

    to_real = _real_names(view._parent)
    method: dict[str, Any] = {}
    for key, strategy in view._strategies.items():
        if isinstance(strategy, str) and strategy not in _MATCHES:
            # A custom matcher of a reloaded view: only its name was kept.
            raise ValueError(
                f"Channel '{key}' was matched by a function this view no longer "
                f"holds ('{strategy}'), so the synchronization cannot be "
                f"re-derived. Pass its parameters: sync={{'reference': ..., "
                f"'method': {{'{key}': <the function>}}}}."
            )
        try:
            method[to_real.get(key, key)] = _encode(strategy, f"method['{key}']")
        except ChainDeclarationError as exc:
            raise ValueError(
                f"The synchronization of '{key}' cannot be recorded with the "
                f"output, which could then not be told from one computed "
                f"another way: {exc}"
            ) from None
    tolerances = view._resolve_tolerances(view._tolerance, list(view._strategies))
    reference = view.reference
    return {
        "reference": None if reference is None else to_real.get(reference, reference),
        "method": method,
        "tolerance": {to_real.get(k, k): v for k, v in tolerances.items()},
    }


def parameters(views: list) -> dict[str, Any]:
    """What identifies the synchronization, whatever the sequence: part of the
    output's recipe."""
    return _declared(views[0])


def record(view: SynchronizedView) -> dict[str, Any]:
    """The ``sync`` entry of an output in ``channels.yaml``: the parameters, and
    the fingerprint of the channels they were applied to in this sequence."""
    return {**_declared(view), "sources": source_fingerprints(view)}


def shared_clock(view: SynchronizedView) -> str | None:
    """The reference's real name when the output shares its clock frame for
    frame; ``None`` when frames were dropped, since the reference's clock is
    then longer than the output."""
    reference = view.reference
    if reference is None or not np.array_equal(
        view.reference_timestamps, view._channel_ts[reference]
    ):
        return None
    return _real_names(view._parent).get(reference, reference)
