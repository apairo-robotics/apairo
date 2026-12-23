"""A synchronization, frozen: named views in ``.apairo``.

``synchronize()`` recomputes its matching every session. Reduced to its state, a
synchronization is not data but an index matrix: for each kept reference tick,
the event each channel contributes (or the bracketing pair an interpolator
blends). Persisting that matrix -- with the reference clock, the method, the
tolerance and a fingerprint of every source channel -- lets a later session,
or a colleague, reload the very same frames as a synchronous dataset without
copying any data, and refuses the reload once a source has changed.

On disk, in a sequence's ``.apairo``::

    views.yaml          the registry: one entry per view, with its parameters
                        and the fingerprint of its sources
    views/<name>.npz    the reference timestamps and one index array per channel
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from apairo.core.config import (
    CONFIG_DIR,
    SCHEMA_VERSION,
    ConfigError,
    config_lock,
    safe_config_name,
)
from apairo.core.interpolator import Interpolator

if TYPE_CHECKING:
    from apairo.core.synchronized_view import SynchronizedView

VIEWS_FILE = "views.yaml"
VIEWS_DIR = "views"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_VIEW_FIELDS = frozenset(
    {"file", "reference", "method", "tolerance", "frames", "sources", "created"}
)
_REQUIRED_FIELDS = ("file", "reference", "method", "tolerance", "frames", "sources")


def _registry_path(seq_dir: Path) -> Path:
    return Path(seq_dir) / CONFIG_DIR / VIEWS_FILE


def read_views(seq_dir: str | Path) -> dict[str, dict]:
    """The views persisted in a sequence, by name; empty when there are none."""
    path = _registry_path(Path(seq_dir))
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return {}  # `check` reports it (verify_views)
    views = data.get("views") if isinstance(data, dict) else None
    return views if isinstance(views, dict) else {}


def _registry_for_update(seq_dir: Path) -> dict[str, dict]:
    """The registry a ``persist`` is about to rewrite. Unlike :func:`read_views`,
    a registry that exists but cannot be read is an error, not an empty one:
    rewriting it would drop every view it listed."""
    path = _registry_path(seq_dir)
    if path.is_file():
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(
                f"{path} is not valid YAML ({getattr(exc, 'problem', exc)}); "
                f"persisting would replace the views it lists. Fix or delete it, "
                f"then persist again."
            ) from None
        if not isinstance(data, dict) or not isinstance(data.get("views", {}), dict):
            raise ConfigError(
                f"{path} is not a views registry; persisting would replace it. "
                f"Fix or delete it, then persist again."
            )
    return read_views(seq_dir)


def _real_names(dataset: Any) -> dict[str, str]:
    """Public channel name -> the directory's real name (aliases undone)."""
    alias_of = getattr(dataset, "_alias_of", None) or {}
    return {alias: real for real, alias in alias_of.items()}


def _public_names(dataset: Any) -> dict[str, str]:
    """A channel directory's real name -> the name it is exposed under."""
    return dict(getattr(dataset, "_alias_of", None) or {})


def _entry_issues(name: str, entry: Any, seq_dir: Path) -> list[str]:
    """What is wrong with one view's registry entry, for check and load."""
    if not isinstance(entry, dict):
        return [f"view '{name}' is not a mapping"]
    issues = [
        f"view '{name}': unknown field '{f}'" for f in sorted(set(entry) - _VIEW_FIELDS)
    ]
    issues += [f"view '{name}': no '{f}'" for f in _REQUIRED_FIELDS if f not in entry]
    file = entry.get("file")
    if "file" in entry and (
        not isinstance(file, str) or not (seq_dir / CONFIG_DIR / file).is_file()
    ):
        issues.append(f"view '{name}': index file {file!r} not found")
    if "method" in entry and (
        not isinstance(entry["method"], dict) or not entry["method"]
    ):
        issues.append(f"view '{name}': 'method' names no channel")
    if "sources" in entry and not isinstance(entry["sources"], dict):
        issues.append(f"view '{name}': 'sources' is not a mapping")
    if "tolerance" in entry:
        issues += _tolerance_issues(name, entry["tolerance"], entry.get("method"))
    return issues


def _tolerance_issues(name: str, tolerance: Any, method: Any) -> list[str]:
    """A registry ``tolerance``: ``null``, a number of seconds, or (given per
    channel) a mapping of the view's channels to seconds or ``null``."""
    from apairo.core.synchronized_view import _is_duration

    if tolerance is None or _is_duration(tolerance):
        return []
    if not isinstance(tolerance, dict):
        return [f"view '{name}': 'tolerance' is not a duration: {tolerance!r}"]
    channels = method if isinstance(method, dict) else {}
    issues = [
        f"view '{name}': 'tolerance' names channel '{key}', not one of the view's"
        for key in tolerance
        if channels and key not in channels
    ]
    issues += [
        f"view '{name}': the tolerance of '{key}' is not a duration: {value!r}"
        for key, value in tolerance.items()
        if value is not None and not _is_duration(value)
    ]
    return issues


def _renamed_tolerance(tolerance: Any, names: dict[str, str]) -> Any:
    """*tolerance* with a per-channel mapping's channels renamed by *names*
    (public <-> real); a single bound, or none, as it is."""
    if not isinstance(tolerance, dict):
        return None if tolerance is None else float(tolerance)
    return {
        names.get(key, key): None if value is None else float(value)
        for key, value in tolerance.items()
    }


def _sequence_dir(dataset: Any) -> Path:
    """The directory of the sequence *dataset* reads, where its views live."""
    directory = getattr(dataset, "root_dir", None)
    if directory is None:
        raise TypeError(
            f"{type(dataset).__name__} has no sequence directory to keep views in."
        )
    return Path(directory)


def clock_fingerprint(timestamps: np.ndarray) -> str:
    """A short hash of a channel's clock: equal clocks, equal fingerprints."""
    data = np.ascontiguousarray(timestamps, dtype=np.float64).tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


def source_fingerprints(view: SynchronizedView) -> dict[str, dict]:
    """Per channel of *view*, under its real name: its frame count and a hash of
    its clock. A difference means the matching may not be the same any more."""
    to_real = _real_names(view._parent)
    loaders = view._parent.loaders
    return {
        to_real.get(key, key): {
            "frames": len(loaders[key]),
            "clock": clock_fingerprint(view._channel_ts[key]),
        }
        for key in view._index_map
    }


def _strategy_spec(strategy: Any) -> str:
    """How a channel was matched, as a string the registry can hold."""
    if isinstance(strategy, Interpolator):
        cls = type(strategy)
        return f"interpolate:{cls.__module__}.{cls.__qualname__}"
    if callable(strategy):
        qualname = getattr(strategy, "__qualname__", type(strategy).__qualname__)
        return f"custom:{qualname}"
    return str(strategy)


def persist_view(view: SynchronizedView, name: str, *, overwrite: bool = False) -> Path:
    """Write *view* into its sequence's ``.apairo`` under *name*; the path of
    the index file. See :meth:`SynchronizedView.persist`."""
    from apairo.dataset.async_layout.dataset import AsyncLayoutDataset

    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(
            f"A view name is letters, digits, '_', '-' and '.', not starting "
            f"with a dot; got {name!r}."
        )
    parent = view._parent
    if not isinstance(parent, AsyncLayoutDataset):
        raise TypeError(
            f"Only a view synchronized directly on a sequence can be persisted: "
            f"its indices address that sequence's channels. This one was "
            f"synchronized on a {type(parent).__name__}."
        )
    seq_dir = _sequence_dir(parent)
    # The registry lists every view: read, check and written back as one step,
    # so two views persisted at once do not lose each other's entry.
    with config_lock(seq_dir):
        views = _registry_for_update(seq_dir)
        if name in views and not overwrite:
            raise FileExistsError(
                f"A view named '{name}' is already persisted in {seq_dir}. Pass "
                f"overwrite=True to replace it, or load it with load_view('{name}')."
            )

        keys = list(view._keys)
        # Stored under the directories' real names: an alias is how a channel is
        # shown, and may change without changing the data.
        to_real = _real_names(parent)
        real = {key: to_real.get(key, key) for key in keys}
        arrays = {"reference_timestamps": np.asarray(view._ref_timestamps, dtype=float)}
        for i, key in enumerate(keys):
            arrays[f"index_{i}"] = np.asarray(view._index_map[key], dtype=np.int64)
        rel = Path(VIEWS_DIR) / f"{name}.npz"
        target = seq_dir / CONFIG_DIR / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(target, **arrays)  # type: ignore[arg-type]

        views[name] = {
            "file": rel.as_posix(),
            "reference": None
            if view._reference is None
            else to_real.get(view._reference, view._reference),
            "method": {
                real[key]: _strategy_spec(view._strategies[key]) for key in keys
            },
            # A single bound is stored as a number, as 0.9 did; a bound per
            # channel as a mapping, under the real names.
            "tolerance": _renamed_tolerance(view._tolerance, to_real),
            "frames": len(view),
            "sources": source_fingerprints(view),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        # Atomically, like the other sidecars: the registry lists every view.
        registry = _registry_path(seq_dir)
        tmp = registry.with_name(f".{registry.name}.tmp")
        tmp.write_text(
            yaml.safe_dump({"version": SCHEMA_VERSION, "views": views}, sort_keys=False)
        )
        tmp.replace(registry)
    return target


def load_view(
    dataset: Any, name: str, *, interpolators: dict[str, Interpolator] | None = None
) -> SynchronizedView:
    """Reload view *name* of a sequence over *dataset* (that sequence, opened
    as the view was made: same declaration). See
    :meth:`~apairo.dataset.async_layout.dataset.AsyncLayoutDataset.load_view`."""
    from apairo.core.synchronized_view import SynchronizedView

    seq_dir = _sequence_dir(dataset)
    views = read_views(seq_dir)
    if name not in views:
        known = ", ".join(sorted(views)) or "none"
        raise KeyError(f"No view named '{name}' in {seq_dir} (persisted: {known}).")
    entry = views[name]
    issues = _entry_issues(name, entry, seq_dir)
    if issues:
        raise ValueError(f"View '{name}' cannot be loaded: {'; '.join(issues)}.")
    real_keys = list(entry["method"])
    to_public = _public_names(dataset)
    public = {real: to_public.get(real, real) for real in real_keys}
    keys = [public[real] for real in real_keys]
    missing = [k for k in keys if k not in dataset.keys]
    if missing:
        dataset = dataset._reopened(keys)

    # Stale: a source channel changed since the view was frozen.
    for real, was in entry["sources"].items():
        key = public.get(real, real)
        if key not in dataset.keys:
            raise ValueError(f"View '{name}' is stale: channel '{key}' is gone.")
        frames, clock = len(dataset.loaders[key]), dataset.timestamps[key]
        if frames != was["frames"]:
            raise ValueError(
                f"View '{name}' is stale: channel '{key}' has {frames} frames, "
                f"{was['frames']} when the view was persisted. Recompute it: "
                f"synchronize(...).persist('{name}', overwrite=True)."
            )
        if clock_fingerprint(clock) != was["clock"]:
            raise ValueError(
                f"View '{name}' is stale: the clock of channel '{key}' changed "
                f"since the view was persisted (a timestamp, a key, a latency, or "
                f"a different declaration). Recompute it: "
                f"synchronize(...).persist('{name}', overwrite=True)."
            )

    strategies: dict[str, Any] = {}
    for real, spec in entry["method"].items():
        key = public[real]
        if spec.startswith("interpolate:"):
            given = (interpolators or {}).get(key) or (interpolators or {}).get(real)
            wanted = spec.split(":", 1)[1]
            if given is None:
                raise ValueError(
                    f"View '{name}' interpolates channel '{key}' with {wanted}: "
                    f"pass it again, load_view('{name}', interpolators="
                    f"{{'{key}': ...}}) -- an interpolator is code, not state."
                )
            got = f"{type(given).__module__}.{type(given).__qualname__}"
            if got != wanted:
                raise ValueError(
                    f"View '{name}' interpolated channel '{key}' with {wanted}, "
                    f"not {got}."
                )
            strategies[key] = given
        else:
            strategies[key] = spec  # matched: the indices are all it needs

    # The index file is state, not data that was checked when it was written:
    # it is validated like any other input before a frame is read through it.
    index_file = (
        seq_dir
        / CONFIG_DIR
        / safe_config_name(entry["file"], label=f"view '{name}' file")
    )
    try:
        with np.load(index_file) as data:
            ref_ts = np.asarray(data["reference_timestamps"], dtype=float)
            index_map = {
                key: np.asarray(data[f"index_{i}"]) for i, key in enumerate(keys)
            }
    except KeyError as exc:
        raise ValueError(
            f"View '{name}' cannot be loaded: its index file lacks {exc}."
        ) from None
    if ref_ts.ndim != 1 or len(ref_ts) != entry["frames"]:
        raise ValueError(
            f"View '{name}' cannot be loaded: its index file holds "
            f"{ref_ts.shape} reference times for {entry['frames']} frame(s)."
        )
    for key, index in index_map.items():
        width = 2 if isinstance(strategies[key], Interpolator) else 1
        frames = len(dataset.loaders[key])
        ok = (
            np.issubdtype(index.dtype, np.integer)
            and index.shape == ((len(ref_ts), 2) if width == 2 else (len(ref_ts),))
            and (index.size == 0 or (index.min() >= 0 and index.max() < frames))
        )
        if not ok:
            raise ValueError(
                f"View '{name}' cannot be loaded: the indices of channel "
                f"'{key}' in its index file are not {len(ref_ts)} row(s) of "
                f"frame numbers below {frames}. Recompute it: "
                f"synchronize(...).persist('{name}', overwrite=True)."
            )
    reference = entry["reference"]
    return SynchronizedView._from_state(
        dataset,
        reference=None if reference is None else public.get(reference, reference),
        strategies=strategies,
        tolerance=_renamed_tolerance(entry["tolerance"], public),
        reference_timestamps=ref_ts,
        index_map=index_map,
    )


def verify_views(seq_dir: str | Path) -> list[str]:
    """Issues with a sequence's view registry, for ``check``: its fields and
    its index files. (Staleness needs the channels' clocks: ``load_view``
    refuses a stale view, naming the channel.)"""
    seq_dir = Path(seq_dir)
    path = _registry_path(seq_dir)
    if not path.is_file():
        return []
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        return [f"{VIEWS_FILE}: cannot parse: {exc}"]
    views = data.get("views") if isinstance(data, dict) else None
    if not isinstance(views, dict):
        return [f"{VIEWS_FILE}: 'views' is missing or not a mapping"]
    issues: list[str] = []
    if data.get("version") != SCHEMA_VERSION:
        issues.append(
            f"{VIEWS_FILE}: unknown version {data.get('version')!r} (expected "
            f"{SCHEMA_VERSION})"
        )
    for name, entry in views.items():
        issues += [
            f"{VIEWS_FILE}: {issue}" for issue in _entry_issues(name, entry, seq_dir)
        ]
    return issues
