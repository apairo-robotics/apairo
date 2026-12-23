"""apairo command-line interface.

A thin wrapper over the library -- no third-party dependencies. Commands mirror
familiar terminal/git verbs:

* ``apairo init``   -- write the ``.apairo`` sidecar(s) by scanning a directory
                       (sequence -> ``channels.yaml``; root -> ``dataset.yaml``).
* ``apairo status`` -- report what a dataset directory contains: sequences,
                       tracked channels, channel coverage across sequences
                       (common vs exceptional; ``--missing`` for the per-sequence
                       breakdown), channels detected on disk but not yet
                       registered ("untracked"), event count, and config issues.

* ``apairo check``  -- validate the ``.apairo`` schema (channels, manifest,
                       calibration) and report issues; exit 1 if any.

``add`` (register an untracked channel) is deferred to post-1.0: ``status``
already surfaces the untracked channels it would act on, and they can be
registered today from Python (``register_raw_channel`` / ``register_channel``)
or by re-running ``apairo init`` (which re-scans and merges).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import yaml

from apairo.core.config import (
    DECLARATION_FILE,
    ConfigError,
    alias_conflict,
    channel_dependents,
    config_exists,
    declaration_exists,
    declaration_path,
    inherited_declaration,
    latency_seconds,
    merge_declared_channels,
    read_calibration,
    read_config,
    read_declaration,
    read_manifest,
    remove_channel,
    set_alias,
    verify_calibration,
    verify_config,
    verify_declaration,
    verify_manifest,
)
from apairo.core.formats import Facts, Format, find_format, get_format
from apairo.core.keys import epoch_unit
from apairo.core.naming import channel_frame_files
from apairo.core.profiled_dataset import ProfiledDataset
from apairo.core.utils.exceptions import KeysEmptyError
from apairo.core.views import read_views, verify_views
from apairo.dataset.async_layout.dataset import (
    NoNewChannels,
    _bare_channel_entries,
    _detect_loader,
)
from apairo.dataset.raw import RawDataset
from apairo.dataset.raw.dataset import (
    bootstrap_channels,
    directory_role,
    sequence_dirs,
)
from apairo.dataset.registry import (
    dataset_names,
    declaration_names,
    find_dataset,
    get_dataset,
    resolve_declaration,
)
from apairo.loader import load_timestamps

# Datasets selectable with ``--as`` come from the registry: the profile-free
# RawDataset, the standard datasets that ship with apairo, and any installed
# through the ``apairo.datasets`` entry point group.
_BAR = "-" * 52


# ── helpers ─────────────────────────────────────────────────────────────────


def _read_timestamps(channel_dir: Path):
    """The clock in ``channel_dir/timestamps.txt``, or ``None`` when there is
    none or it is not one loading reads (:func:`_timestamps_problem` says why)."""
    ts_path = channel_dir / "timestamps.txt"
    if not ts_path.exists():
        return None
    try:
        return load_timestamps(ts_path)
    except Exception:
        return None


def _timestamps_problem(channel_dir: Path) -> str | None:
    """Why loading refuses ``channel_dir/timestamps.txt``, if it does: it does
    not parse, holds several columns, a value that is not finite, or times
    that go back."""
    ts_path = channel_dir / "timestamps.txt"
    if not ts_path.exists():
        return None
    try:
        clock = load_timestamps(ts_path)
    except Exception as exc:
        if "columns" in str(exc):
            return "holds several columns (a clock file lists one time per line)"
        return f"cannot be read ({exc})"
    if not np.all(np.isfinite(clock)):
        return "holds a timestamp that is not a finite number"
    if clock.size > 1 and np.any(np.diff(clock) < 0):
        row = int(np.flatnonzero(np.diff(clock) < 0)[0]) + 1
        return (
            f"is not ascending (frame {row} is at {clock[row]}, after {clock[row - 1]})"
        )
    return None


def _rate_span(ts):
    """Average rate (Hz) and (first, last) timestamps from a timestamp array."""
    if ts is None or len(ts) == 0:
        return None, None
    t0, t1 = float(ts[0]), float(ts[-1])
    return _rate(len(ts), t0, t1), (t0, t1)


def _rate(n: int, t0: float, t1: float) -> float | None:
    """Average rate (Hz) of *n* timestamps from *t0* to *t1*."""
    return (n - 1) / (t1 - t0) if n >= 2 and t1 > t0 else None


def _count_files(channel_dir: Path) -> int:
    if not channel_dir.is_dir():
        return 0
    return sum(
        1 for p in channel_dir.iterdir() if p.is_file() and p.name != "timestamps.txt"
    )


def _unread_frames(cdir: Path, loader: str | None) -> int | None:
    """The frame count of a channel whose format could not say: its files, one
    per frame -- unknown for a stacked format, whose files are not frames."""
    fmt = find_format(loader)
    if fmt is not None and not fmt.per_frame:
        return None
    return _count_files(cdir)


def _sharing(cfg: dict, channel: str) -> dict:
    """What the other channels on *channel*'s directory say about which frame
    files are its own (the ``suffixes`` / ``base`` of
    :func:`~apairo.core.naming.channel_frame_files`), as loading resolves it."""
    meta = cfg.get(channel) or {}
    directory = meta.get("directory", channel)
    others = [
        m
        for k, m in cfg.items()
        if k != channel and isinstance(m, dict) and m.get("directory", k) == directory
    ]
    if not meta.get("suffix"):
        return {"suffixes": [m["suffix"] for m in others if m.get("suffix")]}
    owners = [m for m in others if not (m.get("suffix") or m.get("array_file"))]
    return {"base": owners[0] if owners else None}


def _frame_facts(
    cdir: Path,
    meta: dict,
    loader: str | None,
    cache: dict | None = None,
    sharing: dict | None = None,
) -> tuple[Facts, list[str] | None]:
    """What the channel's format says about it (frames, shape, dtype, and the
    span of a clock form of its own), read the way loading reads it -- with the
    frame files the core resolves from a ``key``/``order`` regex or a suffix,
    which are returned too. Unknown facts when the format is unknown or the
    channel does not open; ``check`` reports why. *cache* keeps one reading per
    channel for the length of a ``status``, which asks twice."""
    if cache is None:
        return _read_frame_facts(cdir, meta, loader, sharing)
    key = (str(cdir), loader, json.dumps([meta, sharing], sort_keys=True, default=str))
    if key not in cache:
        cache[key] = _read_frame_facts(cdir, meta, loader, sharing)
    return cache[key]


def _read_frame_facts(
    cdir: Path, meta: dict, loader: str | None, sharing: dict | None = None
) -> tuple[Facts, list[str] | None]:
    fmt = find_format(loader)
    if fmt is None or not cdir.is_dir():
        return Facts(), None
    try:
        files = channel_frame_files(fmt, cdir, meta, **(sharing or {}))
    except Exception:
        return Facts(), None
    try:
        return fmt.facts(cdir, meta, files), files
    except Exception:
        return Facts(), files


def _keyed_clock(channel_dir: Path, meta: dict, files: list[str] | None):
    """The clock a declarative ``key`` gives a channel -- parsed from its frame
    filenames (``{name: <regex>}``) or read from a named sidecar (``{file}``),
    as loading does -- sorted, for the rate and the span. ``None`` when the
    channel declares no such key or it does not parse; ``check`` says why."""
    from apairo.core.keys import parse_filename_key

    spec = meta.get("key")
    if not isinstance(spec, dict) or not ("name" in spec or "file" in spec):
        return None
    try:
        names = (files or []) if "name" in spec else []
        return np.sort(parse_filename_key(names, spec, directory=channel_dir))
    except Exception:
        return None


def _key_file_issues(
    ch: str, cdir: Path, meta: dict, key: dict, cache: dict | None
) -> list[str]:
    """What loading refuses in a ``key: {file: ...}`` clock: a sidecar that
    cannot be read, holds a value that is not finite, goes back, or does not
    give one value per frame."""
    from apairo.core.keys import parse_filename_key

    try:
        clock = parse_filename_key([], key, directory=cdir)
    except Exception as exc:
        return [f"channel '{ch}': key file '{key['file']}': {exc}; loading refuses it"]
    where = f"key file '{key['file']}'"
    if not np.all(np.isfinite(clock)):
        return [
            f"channel '{ch}': {where} holds a timestamp that is not a finite "
            f"number; loading refuses it"
        ]
    if clock.size > 1 and np.any(np.diff(clock) < 0):
        row = int(np.flatnonzero(np.diff(clock) < 0)[0]) + 1
        return [
            f"channel '{ch}': {where} is not ascending (frame {row} is at "
            f"{clock[row]}, after {clock[row - 1]}); loading refuses it"
        ]
    n_frames = _frame_facts(cdir, meta, meta.get("loader"), cache)[0].frames
    if n_frames is not None and n_frames != len(clock):
        return [
            f"channel '{ch}': {n_frames} frame(s) but {len(clock)} value(s) in "
            f"{where} -- every frame needs exactly one; loading refuses this channel"
        ]
    return []


def _declared_names(seq_dir: Path, declare: Path | None) -> set[str]:
    """The channels a human declared (inherited, in-tree or ``--declare``), as
    opposed to those a scan detected."""
    own = declaration_path(seq_dir) if declaration_exists(seq_dir) else None
    names: set[str] = set()
    for decl in (inherited_declaration(seq_dir), own, declare):
        if decl is not None and Path(decl).is_file():
            try:
                names.update(read_declaration(decl))
            except ValueError:
                pass
    return names


def _clock_coverage_issues(
    seq_dir: Path, cfg: dict, cache: dict | None, declared: set[str]
) -> list[str]:
    """A channel with no clock at all, or whose clock -- its own
    ``timestamps.txt``, or the one it borrows with ``timestamps_from`` -- does not
    hold one timestamp per frame. Loading refuses both; ``check`` says so before
    anyone tries. A ``key: {file: ...}`` clock is read as loading reads it; a
    ``key: {name: ...}`` one is parsed by loading, which sorts it."""
    alias_to_real = {m.get("alias"): k for k, m in cfg.items() if isinstance(m, dict)}
    issues: list[str] = []
    aside: list[str] = []
    for ch, meta in sorted(cfg.items()):
        if not isinstance(meta, dict):
            continue
        cdir = seq_dir / str(meta.get("directory", ch))
        key = meta.get("key")
        if key:
            if isinstance(key, dict) and "file" in key and cdir.is_dir():
                issues += _key_file_issues(ch, cdir, meta, key, cache)
            continue
        if not cdir.is_dir():
            continue
        problem = _timestamps_problem(cdir)
        if problem is not None:
            issues.append(
                f"channel '{ch}': {cdir.name}/timestamps.txt {problem}; loading "
                f"refuses it"
            )
            continue
        own = _read_timestamps(cdir)
        src = meta.get("timestamps_from")
        if own is not None:
            clock, where = own, f"{cdir.name}/timestamps.txt"
        elif src is not None:
            src_real = alias_to_real.get(src, src)
            found = cfg.get(src_real)
            src_meta: dict = found if isinstance(found, dict) else {}
            clock = _read_timestamps(seq_dir / str(src_meta.get("directory", src_real)))
            where = f"borrowed from '{src}' via timestamps_from"
        elif ch not in declared and meta.get("kind", "raw") == "raw":
            aside.append(ch)  # detected, not declared: see below
            continue
        else:
            issues.append(
                f"channel '{ch}': no clock -- no timestamps.txt, `key` or "
                f"`timestamps_from`; loading refuses it (`apairo declare` suggests "
                f"a `key` when the filenames or a table column carry one)"
            )
            continue
        if clock is None:
            continue
        facts = _frame_facts(cdir, meta, meta.get("loader"), cache, _sharing(cfg, ch))[
            0
        ]
        n_frames = facts.frames
        if n_frames is not None and n_frames != len(clock):
            issues.append(
                f"channel '{ch}': {n_frames} frame(s) but {len(clock)} timestamp(s) "
                f"in its clock ({where}) -- every frame needs exactly one; loading "
                f"refuses this channel"
            )
    # A detected channel with no clock is set aside by loading, with a warning,
    # as long as something else loads; when nothing does, it is the failure.
    if aside and len(aside) == sum(isinstance(m, dict) for m in cfg.values()):
        issues += [
            f"channel '{ch}': no clock -- no timestamps.txt, `key` or "
            f"`timestamps_from`; loading refuses it (`apairo declare` suggests "
            f"a `key` when the filenames or a table column carry one)"
            for ch in aside
        ]
    return issues


def _sample_reports(
    seq_dir: Path, cfg: dict, cache: dict | None
) -> tuple[list[str], list[str]]:
    """What each format's own look at a sample of the frames finds: issues, then
    warnings. A file read by two channels gives its warning once."""
    issues: list[str] = []
    warned: dict[str, list[str]] = {}
    for ch, meta in sorted(cfg.items()):
        fmt = find_format(meta.get("loader")) if isinstance(meta, dict) else None
        cdir = seq_dir / str(meta.get("directory", ch)) if fmt else None
        if fmt is None or cdir is None or not cdir.is_dir():
            continue
        if fmt.per_frame:
            files = _frame_facts(cdir, meta, meta["loader"], cache, _sharing(cfg, ch))[
                1
            ]
            if files is None:
                files = [f.name for f in fmt.data_files(cdir)]
            if not files:
                continue
        else:
            array_file = meta.get("array_file")
            files = [str(array_file)] if array_file else []
        issues += fmt.sample_issues(ch, cdir, files)
        for text in fmt.sample_warnings(cdir, files):
            warned.setdefault(text, []).append(ch)
    return issues, [
        f"channel {', '.join(repr(c) for c in chs)}: {text}"
        for text, chs in warned.items()
    ]


def _channel_detail(
    seq_dir: Path,
    channel: str,
    meta: dict | None,
    cache: dict | None = None,
    sharing: dict | None = None,
) -> dict:
    """Per-channel facts for the channel directory ``seq_dir/channel``.

    A sub-channel that shares another channel's directory (a suffixed variant, or
    a colocated ``array_file``) is resolved through its ``directory`` field rather
    than the non-existent ``seq_dir/channel``."""
    subdir = meta.get("directory", channel) if meta else channel
    return _channel_detail_dir(seq_dir / subdir, meta, cache, sharing)


def _channel_detail_dir(
    cdir: Path,
    meta: dict | None,
    cache: dict | None = None,
    sharing: dict | None = None,
) -> dict:
    """Per-channel facts for an explicit directory, all cheap: the format gives
    frames, shape and dtype (a listing, a header, the first frame); the clock --
    a timestamps.txt, a declared ``key``, or the span of a clock the format
    provides -- gives the rate and the span. ``meta=None`` marks an untracked
    channel. Taking the directory explicitly lets a profiled dataset point this
    at a nested, resolved channel dir (canonical name != dir)."""
    loader = meta.get("loader") if meta else _detect_loader(cdir)
    facts, files = _frame_facts(cdir, meta or {}, loader, cache, sharing)
    ts = _read_timestamps(cdir)
    if meta and cdir.is_dir():
        # A declared key is the channel's clock, ahead of any timestamps.txt --
        # the precedence loading uses.
        keyed = _keyed_clock(cdir, meta, files)
        ts = keyed if keyed is not None else ts
    # A declared latency moves the clock back, as loading does (`check`
    # reports one that is not a number).
    try:
        own = meta.get("latency") if meta else None
        latency = latency_seconds(own) if own is not None else 0.0
    except ValueError:
        latency = 0.0
    if ts is not None:
        ts = ts - latency
    rate, span = _rate_span(ts)
    if facts.span is not None and facts.frames is not None:
        # A clock form of the format's own (a table's column): its span, read
        # off the first and last rows, and the frame count give the rate.
        span = (facts.span[0] - latency, facts.span[1] - latency)
        rate = _rate(facts.frames, *span)
    detail = {
        "kind": meta.get("kind", "raw") if meta else "untracked",
        "frame": meta.get("frame") if meta else None,
        "transform": meta.get("transform") if meta else None,
        "alias": meta.get("alias") if meta else None,
        "loader": loader,
        "frames": facts.frames
        if facts.frames is not None
        else len(ts)
        if ts is not None
        else _unread_frames(cdir, loader),
        "rate_hz": rate,
        "span": list(span) if span else None,
        "shape": facts.shape,
        "dtype": facts.dtype,
    }
    if meta and meta.get("timestamps_from"):
        detail["timestamps_from"] = meta["timestamps_from"]
    if meta and meta.get("sources"):
        detail["sources"] = list(meta["sources"])
    return detail


def _untracked_channels(seq_dir: Path) -> list[str]:
    """Channel-like sub-directories present on disk but absent from channels.yaml."""
    tracked = (
        set(read_config(seq_dir).get("channels", {}))
        if config_exists(seq_dir)
        else set()
    )
    return [
        d.name
        for d in sorted(seq_dir.iterdir())
        if d.is_dir()
        and not d.name.startswith(".")
        and d.name not in tracked
        and _detect_loader(d) is not None
    ]


def _declared_over(seq_dir: Path, cfg: dict, declare: Path | None) -> dict:
    """*cfg* with the declarations overlaid, as loading does: the inherited root
    declaration, then the in-tree one, then an external ``--declare`` file
    (``declare=`` at load time). A broken declaration is skipped here --
    verify_declaration reports it in issues."""
    own = declaration_path(seq_dir) if declaration_exists(seq_dir) else None
    for decl in (inherited_declaration(seq_dir), own, declare):
        if decl is None or not Path(decl).is_file():
            continue
        try:
            cfg = merge_declared_channels(cfg, read_declaration(decl))
        except ValueError:
            pass
    return cfg


def _detected_channels(seq_dir: Path, declare: Path | None) -> dict:
    """The channels loading would register in a sequence with no ``.apairo``."""
    declares = [
        d
        for d in (inherited_declaration(seq_dir), declare)
        if d is not None and Path(d).is_file()
    ]
    try:
        return bootstrap_channels(seq_dir, *declares)
    except ValueError:  # a broken declaration -- reported in issues
        try:
            return bootstrap_channels(seq_dir)
        except ValueError:  # the sequence's own declaration is the broken one
            return {}


def _seq_info(seq_dir: Path, declare: Path | None = None) -> dict:
    initialized = config_exists(seq_dir)
    # Status must see what loading sees: the declarations overlay the registry
    # -- key/order specs drive the frame count and the clock checks below.
    cfg = _declared_over(
        seq_dir,
        read_config(seq_dir).get("channels", {}) if initialized else {},
        declare,
    )
    cache: dict = {}
    channels = {
        k: _channel_detail(
            seq_dir, k, _with_owner_latency(k, v, cfg), cache, _sharing(cfg, k)
        )
        for k, v in sorted(cfg.items())
    }
    # A directory a declared channel reads (renamed by an alias, say) is tracked.
    read = {m.get("directory", k) for k, m in cfg.items() if isinstance(m, dict)}
    untracked = {
        u: _channel_detail(seq_dir, u, None)
        for u in _untracked_channels(seq_dir)
        if u not in read
    }
    starts = [c["span"][0] for c in {**channels, **untracked}.values() if c["span"]]
    if initialized:
        names = {
            a for m in cfg.values() if isinstance(m, dict) and (a := m.get("alias"))
        }
        issues = verify_config(seq_dir, declared=[*cfg, *names])
        loaded = cfg
    else:
        # No .apairo: loading registers the channels it detects (in memory on a
        # read-only mount), so the issues are those of that reading. Neither
        # check nor status needs `apairo init`, and neither writes.
        issues = []
        loaded = _declared_over(seq_dir, _detected_channels(seq_dir, declare), declare)
    issues += verify_declaration(declaration_path(seq_dir), seq_dir)
    issues += _clock_coverage_issues(
        seq_dir, loaded, cache, _declared_names(seq_dir, declare)
    )
    sample_issues, sample_warnings = _sample_reports(seq_dir, loaded, cache)
    issues += sample_issues
    issues += verify_views(seq_dir)
    if not issues and (refusal := _load_refusal(seq_dir, declare)):
        issues.append(refusal)
    return {
        "channels": channels,
        "untracked": untracked,
        "views": {
            name: {
                "frames": entry.get("frames"),
                "reference": entry.get("reference"),
                "channels": sorted(entry.get("method") or {}),
            }
            for name, entry in read_views(seq_dir).items()
            if isinstance(entry, dict)
        },
        "start": min(starts) if starts else None,
        "events": sum(c["frames"] or 0 for c in channels.values()),
        "issues": issues,
        "warnings": sample_warnings,
    }


def _with_owner_latency(key: str, meta, cfg: dict):
    """*meta*, with the latency of the channel owning its directory when it is
    a suffixed or colocated sub-channel declaring none -- as loading reads it."""
    if not isinstance(meta, dict) or meta.get("latency") is not None:
        return meta
    if not (meta.get("suffix") or meta.get("array_file")):
        return meta
    directory = meta.get("directory", key)
    for other, entry in cfg.items():
        if (
            isinstance(entry, dict)
            and entry.get("directory", other) == directory
            and not entry.get("suffix")
            and not entry.get("array_file")
            and entry.get("latency") is not None
        ):
            return {**meta, "latency": entry["latency"]}
    return meta


def _is_sequence(path: Path, declare: Path | None = None) -> bool:
    """As ``RawDataset`` decides: see :func:`directory_role`."""
    return directory_role(path, declare, inherited_declaration(path)) == "sequence"


def _sequence_dirs(root: Path, declare: Path | None = None) -> list[Path]:
    return sequence_dirs(root, declare)[0]


def _fmt_channels(d: dict) -> str:
    return ", ".join(f"{k} ({v})" for k, v in sorted(d.items())) if d else "-"


# ── status ──────────────────────────────────────────────────────────────────


def _profiled_status_class(path: Path):
    """The profiled dataset class this directory was initialized as, if any.

    Read from the root manifest (``.apairo/dataset.yaml``) written by
    ``init --as <Class>``.  Returns ``None`` for a generic (profile-free)
    directory, so status falls through to the generic reading."""
    name = read_manifest(path).get("class")
    cls = find_dataset(name)
    if cls is not None and issubclass(cls, ProfiledDataset):
        return cls
    return None


def _build_profiled_status(path: Path, cls) -> dict:
    """Status for a profiled dataset, built from the dataset's own layout.

    The dataset resolves canonical channel names to their real (nested,
    per-sequence) directories via :meth:`ProfiledDataset.inventory`; the CLI then
    runs its generic per-directory census on those resolved paths.  Neither side
    re-derives the other's job (mapping vs counting)."""
    inv = cls.inventory(path)
    sequences = inv["sequences"]
    raw_channels = inv["raw"]["channels"]

    raw = {k: c["loader"] for k, c in raw_channels.items() if c["present"]}
    preprocess = {k: v.get("loader", "?") for k, v in inv["preprocess"].items()}

    # Census (frames) over the resolved per-sequence directories.
    def _count(seq: str, subdir: str) -> int:
        return sum(
            _count_files(d) for d in cls.sequence_channel_dirs(path, seq, subdir)
        )

    events = 0
    for seq in sequences:
        for c in raw_channels.values():
            if c["present"] and not c["sequence_file"]:
                events += _count(seq, c["dir"])
        for key in inv["preprocess"]:
            events += _count(seq, key)

    issues = [
        f"raw channel '{k}' declared in {cls.__name__} profile but not found on disk"
        for k in inv["raw"]["missing"]
        if not raw_channels[k]["optional"]
    ]

    return {
        "name": inv["name"],
        "class": inv["class"],
        "kind": "root",
        "sequences": sequences,
        "raw": raw,
        "preprocess": preprocess,
        "tf": {},
        "untracked": [],
        "calibration": inv["calibration"],
        "events": events,
        "issues": issues,
        "warnings": [],
    }


def _build_profiled_sequence_status(path: Path, cls, seq_id: str) -> dict | None:
    """Per-channel detail for one sequence of a profiled dataset, addressed by id.

    Resolves each canonical channel to its nested per-sequence directory and runs
    the generic per-directory census on it, so the table shows canonical names
    (``lidar``) with real frames/shape/rate -- which a plain
    ``status Rellis-3D/<seq>`` cannot, the profile mapping being unknown there."""
    inv = cls.inventory(path)
    if seq_id not in inv["sequences"]:
        return None

    def _chan_dir(subdir: str) -> Path:
        found = cls.sequence_channel_dirs(path, seq_id, subdir)
        return found[0] if found else path / seq_id / subdir

    channels: dict = {}
    present = [k for k, c in inv["raw"]["channels"].items() if c["present"]]
    # A profile describes its raw modalities (extension, dtype, reshape, mask)
    # itself: read the sequence the way loading does, rather than through a
    # format named like the profile's loader.
    try:
        ds = cls(path, keys=present, sequences=[seq_id])
    except Exception:
        ds = None
    rate, span = _rate_span(getattr(ds, "timestamps", None) if ds is not None else None)
    for key in present:
        c = inv["raw"]["channels"][key]
        loader = ds.loaders.get(key) if ds is not None else None
        if loader is None:
            if not c["sequence_file"]:
                channels[key] = _channel_detail_dir(
                    _chan_dir(c["dir"]), {"loader": c["loader"], "kind": "raw"}
                )
            continue
        first = np.asarray(loader[0]) if len(loader) else None
        channels[key] = {
            "kind": "raw",
            "frame": None,
            "transform": None,
            "alias": None,
            "loader": c["loader"],
            "frames": len(loader),
            "rate_hz": rate,
            "span": list(span) if span else None,
            "shape": list(first.shape) if first is not None else None,
            "dtype": str(first.dtype) if first is not None else None,
        }
    for key, meta in inv["preprocess"].items():
        channels[key] = _channel_detail_dir(
            _chan_dir(key), {**meta, "kind": "preprocess"}
        )

    starts = [c["span"][0] for c in channels.values() if c["span"]]
    return {
        "name": seq_id,
        "class": inv["class"],
        "kind": "sequence",
        "calibration": inv["calibration"],
        "channels": channels,
        "untracked": {},
        "start": min(starts) if starts else None,
        "events": sum(c["frames"] or 0 for c in channels.values()),
        "issues": [],
        "warnings": [],
    }


def _available_sequences(path: Path) -> list[str]:
    """Sequence ids under *path*, profile-aware -- for error hints."""
    profiled = _profiled_status_class(path)
    if profiled is not None:
        return profiled.inventory(path)["sequences"]
    return [d.name for d in _sequence_dirs(path)]


def _build_sequence_status(
    path: Path, seq_id: str, declare: Path | None = None
) -> dict | None:
    """Per-sequence status addressed by id from the root (``status -s <id>``).

    Profiled datasets resolve the sequence through the profile; generic datasets
    resolve it to the ``<root>/<id>`` sub-directory."""
    profiled = _profiled_status_class(path)
    if profiled is not None:
        return _build_profiled_sequence_status(path, profiled, seq_id)
    seq_dir = path / seq_id
    if not _is_sequence(seq_dir, declare):
        return None
    return _build_status(seq_dir, declare)


def _build_status(path: Path, declare: Path | None = None) -> dict | None:
    """Status of a dataset root or sequence. *declare* is an external
    declaration file to read the generic (RawDataset) layout through, exactly as
    ``RawDataset(..., declare=...)`` would; profiled datasets ignore it."""
    profiled = _profiled_status_class(path)
    if profiled is not None:
        return _build_profiled_status(path, profiled)

    if _is_sequence(path, declare):
        return {
            "name": path.name,
            "class": "RawDataset",
            "kind": "sequence",
            "calibration": sorted(read_calibration(path)),
            **_seq_info(path, declare),
        }

    # Loading reads the sequences the manifest lists, when it lists any.
    seq_dirs = _sequence_dirs(path, declare)
    manifest = read_manifest(path)
    manifest_issues = verify_manifest(path)
    listed = manifest.get("sequences")
    if isinstance(listed, list) and listed:
        on_disk = {d.name: d for d in seq_dirs}
        seq_dirs = [on_disk[s] for s in listed if isinstance(s, str) and s in on_disk]
    if not seq_dirs:
        return None
    per = {d.name: _seq_info(d, declare) for d in seq_dirs}
    raw: dict = {}
    preprocess: dict = {}
    tf: dict = {}
    aliases: dict = {}
    present: dict[str, set[str]] = {}  # non-transform channel -> sequences declaring it
    untracked: set[str] = set()
    issues: list[str] = list(manifest_issues)
    warned: list[str] = []
    calibration: set[str] = set()
    events = 0
    for name, info in per.items():
        for ch, d in info["channels"].items():
            if d.get("transform"):
                tf[ch] = d["loader"]
            else:
                (raw if d["kind"] == "raw" else preprocess)[ch] = d["loader"]
                present.setdefault(ch, set()).add(name)
            if d.get("alias"):
                aliases[ch] = d["alias"]
        untracked.update(f"{name}/{u}" for u in info["untracked"])
        issues += [f"{name}: {i}" for i in info["issues"]]
        warned += [f"{name}: {w}" for w in info["warnings"]]
        events += info["events"]
    for d in seq_dirs:
        calibration.update(read_calibration(d))

    # Channel coverage across sequences. ``common`` = present in every sequence
    # (the strict intersection the flat root loads); ``exceptional`` = present in
    # a subset; ``missing`` = per sequence, the channels it lacks vs the union.
    # One presence map, read both ways -- by channel (common/exceptional) and by
    # sequence (missing).
    seq_set = set(per)
    n = len(per)
    common = sorted(ch for ch, seqs in present.items() if seqs == seq_set)
    exceptional = {
        ch: {
            "kind": "preprocess" if ch in preprocess else "raw",
            "loader": (preprocess if ch in preprocess else raw)[ch],
            "seqs": sorted(present[ch]),
            "coverage": f"{len(present[ch])}/{n}",
        }
        for ch in sorted(present)
        if present[ch] != seq_set
    }
    missing = {
        name: sorted(ch for ch, seqs in present.items() if name not in seqs)
        for name in per
    }

    return {
        "name": manifest.get("name", path.name),
        "class": "RawDataset",
        "kind": "root",
        "sequences": list(per),
        "raw": raw,
        "preprocess": preprocess,
        "tf": tf,
        "aliases": aliases,
        "common": common,
        "exceptional": exceptional,
        "missing": missing,
        "untracked": sorted(untracked),
        "calibration": sorted(calibration),
        "events": events,
        "issues": issues,
        "warnings": warned,
    }


def _fmt_shape(detail: dict) -> str:
    if detail["shape"] is None:
        return "?"
    s = f"({', '.join(map(str, detail['shape']))})"
    return f"{s} {detail['dtype']}" if detail.get("dtype") else s


def _print_channel_table(channels: dict, untracked: dict, t0_ref: float | None) -> None:
    ref = t0_ref or 0.0
    all_ch = list(channels.items()) + list(untracked.items())
    show_frame = any(c.get("frame") for _, c in all_ch)  # only when declared
    headers = (
        ["channel", "kind"]
        + (["frame"] if show_frame else [])
        + ["loader", "frames", "rate", "span", "shape", ""]
    )
    rows = []
    for name, c in all_ch:
        r = c["rate_hz"]
        # A sparse channel (a frame every few seconds) would round to 0.0 Hz.
        rate = (f"{r:.1f} Hz" if r >= 1 else f"{r:.2g} Hz") if r else "-"
        span = (
            f"{c['span'][0] - ref:.2f}-{c['span'][1] - ref:.2f}s" if c["span"] else "-"
        )
        if c["kind"] == "untracked":
            note = "<- run `apairo init`"
        elif isinstance(c.get("transform"), dict):
            tf = c["transform"]
            note = f"<- tf {tf.get('parent')}->{tf.get('child')}"
            if tf.get("static"):
                note += " (static)"
        elif c.get("timestamps_from"):
            note = f"<- from {c['timestamps_from']}"
        else:
            note = ""
        # An aliased channel is shown alias-first (the name you load it by), with
        # its on-disk directory in parentheses.
        display = f"{c['alias']} ({name})" if c.get("alias") else name
        row = (
            [display, c["kind"]]
            + ([c.get("frame") or "-"] if show_frame else [])
            + [
                c["loader"] or "?",
                "-" if c["frames"] is None else str(c["frames"]),
                rate,
                span,
                _fmt_shape(c),
                note,
            ]
        )
        rows.append(row)
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))
    ]

    def line(cols):
        return "  ".join(c.ljust(widths[i]) for i, c in enumerate(cols)).rstrip()

    print(line(headers))
    for r in rows:
        print(line(r))


def _print_exceptional(exceptional: dict) -> None:
    """Channels present in only some sequences -- the negative space of `common`.
    Shown by default (when any exist) so a heterogeneous root reads at a glance."""
    if not exceptional:
        return
    items = sorted(exceptional.items())
    w_ch = max(len(f"{ch} ({c['loader']})") for ch, c in items)
    w_cov = max(len(c["coverage"]) for _, c in items)
    for i, (ch, c) in enumerate(items):
        label = "exceptional" if i == 0 else ""
        chan = f"{ch} ({c['loader']})".ljust(w_ch)
        print(
            f"{label:<12}{chan}  {c['coverage'].ljust(w_cov)}  [{', '.join(c['seqs'])}]"
        )


def _print_missing(missing: dict) -> None:
    """Per-sequence breakdown of which channels a sequence lacks vs the union."""
    lacking = sorted((seq, chans) for seq, chans in missing.items() if chans)
    if not lacking:
        print("missing     none -- every sequence has every channel")
        return
    w = max(len(seq) for seq, _ in lacking)
    for i, (seq, chans) in enumerate(lacking):
        label = "missing" if i == 0 else ""
        print(f"{label:<12}{seq.ljust(w)}  {', '.join(chans)}")


def _print_status(s: dict, show_tf: bool = False, show_missing: bool = False) -> None:
    cls = s.get("class", "RawDataset")
    if s["kind"] == "root":
        print(f"{cls} - {s['name']}   (root, {len(s['sequences'])} sequences)")
        print(_BAR)
        print(f"sequences   {', '.join(s['sequences'])}")
        print(f"raw         {_fmt_channels(s['raw'])}")
        print(f"preprocess  {_fmt_channels(s['preprocess'])}")
        _print_exceptional(s.get("exceptional") or {})
        if s.get("aliases"):
            shown = ", ".join(
                f"{real} as {alias}" for real, alias in sorted(s["aliases"].items())
            )
            print(f"aliases     {shown}")
        if s["untracked"]:
            print(
                f"untracked   {', '.join(s['untracked'])}   <- run `apairo init` to register"
            )
        n_tf = len(s.get("tf", {}))
        if show_tf and s.get("tf"):
            print(f"tf          {_fmt_channels(s['tf'])}")
        if show_missing:
            _print_missing(s.get("missing") or {})
    else:
        print(f"{cls} - {s['name']}   (sequence)")
        print(_BAR)
        if s.get("start") is not None:
            print(f"start       {s['start']:.2f}s   (span shown relative to this)")
        channels = (
            s["channels"]
            if show_tf
            else {k: v for k, v in s["channels"].items() if not v.get("transform")}
        )
        n_tf = sum(1 for v in s["channels"].values() if v.get("transform"))
        if channels or s["untracked"]:
            _print_channel_table(channels, s["untracked"], s.get("start"))
        else:
            print("(no channels)")
    n_cal = len(s.get("calibration") or [])
    if show_tf:
        if s.get("calibration"):
            print(
                f"calibration {', '.join(s['calibration'])}   (static, in .apairo/calibration.yaml)"
            )
    elif n_tf or n_cal:
        bits = []
        if n_tf:
            bits.append(f"{n_tf} channel{'s' if n_tf > 1 else ''}")
        if n_cal:
            bits.append(f"{n_cal} static")
        print(f"tf          hidden ({', '.join(bits)}) -- pass --show-tf to show")
    for i, (name, view) in enumerate(sorted((s.get("views") or {}).items())):
        clock = view["reference"] or "an external clock"
        print(
            f"{'views' if i == 0 else '':<12}{name}  ({view['frames']} frames on "
            f"{clock}; {', '.join(view['channels'])})"
        )
    print(f"events      {s['events']}")
    print(f"issues      {'none' if not s['issues'] else ''}")
    for issue in s["issues"]:
        print(f"            - {issue}")
    for i, warning in enumerate(s.get("warnings") or []):
        print(f"{'warnings' if i == 0 else '':<12}- {warning}")


def cmd_status(args: argparse.Namespace) -> int:
    path = Path(args.path).expanduser()
    if not path.is_dir():
        print(f"Not a directory: {path}", file=sys.stderr)
        return 2
    declare = Path(args.declare).expanduser() if args.declare else None
    if args.sequence:
        status = _build_sequence_status(path, args.sequence, declare)
        if status is None:
            avail = _available_sequences(path)
            hint = f" Available: {', '.join(avail)}." if avail else ""
            print(
                f"Sequence '{args.sequence}' not found under '{path}'.{hint}",
                file=sys.stderr,
            )
            return 1
    else:
        status = _build_status(path, declare)
        if status is None:
            print(
                f"'{path}' is not an apairo dataset (no .apairo, no sequences). "
                f"Run `apairo init` to set it up.",
                file=sys.stderr,
            )
            return 1
    declare_issues = (
        _external_declare_issues(path, args.declare) if args.declare else None
    )
    if declare_issues is not None:
        status["declare_issues"] = declare_issues
    if args.json:
        print(json.dumps(status, indent=2, sort_keys=True))
    else:
        _print_status(status, show_tf=args.show_tf, show_missing=args.missing)
        if declare_issues is not None:
            if declare_issues:
                print(f"\ndeclaration ({args.declare}): {len(declare_issues)} issue(s)")
                for issue in declare_issues:
                    print(f"  - {issue}")
            else:
                print(f"\ndeclaration ({args.declare}): ok")
    return 0


# ── check ─────────────────────────────────────────────────────────────────────


def _external_declare_issues(path: Path, declare: str) -> list[str]:
    """Issues in an external declaration file, validated against *path* -- per
    sequence when *path* is a root (the file applies to every sequence)."""
    f = Path(declare).expanduser()
    if not f.is_file():
        return [
            f"declaration file not found: {f} (nor a declaration that ships with "
            f"apairo: {', '.join(declaration_names())})"
        ]
    if _is_sequence(path, f):
        return verify_declaration(f, path)
    seq_dirs = _sequence_dirs(path, f)
    if not seq_dirs:
        return verify_declaration(f, path)
    return [f"{d.name}: {i}" for d in seq_dirs for i in verify_declaration(f, d)]


def _check_issues(
    path: Path, declare: Path | None = None
) -> tuple[list[str], list[str]] | None:
    """All version-1 schema / consistency issues for a dataset, and the warnings
    beside them, or ``None`` if *path* is not an apairo dataset.

    Reuses the (profile-aware) ``status`` reading to validate channels, then adds
    the optional manifest and calibration files. *declare* is an external
    declaration the layout is read through, as loading would."""
    status = _build_status(path, declare)
    if status is None:
        return None
    issues = list(status.get("issues", []))
    issues += [i for i in verify_manifest(path) if i not in issues]
    issues += verify_calibration(path)
    # Generic roots can carry per-sequence calibration; profiled roots keep it at
    # the root (covered above) and expose no generic sequence dirs here.
    if status.get("kind") == "root":
        for d in _sequence_dirs(path, declare):
            issues += [f"{d.name}: {i}" for i in verify_calibration(d)]
    if status.get("kind") == "root":
        issues += _root_declaration_issues(path)
    if not issues:
        refusal = _load_refusal(path, declare)
        if refusal is not None:
            issues.append(refusal)
    return issues, list(status.get("warnings") or [])


@contextlib.contextmanager
def _writing_nothing():
    """Open datasets as on a read-only mount: no sidecar gets written."""

    def refuse(*_args, **_kwargs):
        raise OSError("read-only")

    with (
        mock.patch("apairo.core.configurable_dataset.config_lock", refuse),
        mock.patch("apairo.core.configurable_dataset.logger.warning"),
    ):
        yield


def _root_declaration_issues(root: Path) -> list[str]:
    """Channels a declaration at the dataset root names that no sequence holds:
    the declaration applies per sequence, and silently skips such a channel."""
    if not declaration_exists(root):
        return []
    try:
        declared = read_declaration(declaration_path(root))
    except ValueError:  # reported by the declaration checks
        return []
    seqs = _sequence_dirs(root)
    return [
        f"{DECLARATION_FILE}: channel '{name}' is declared at the root but none of "
        f"the {len(seqs)} sequence(s) ({', '.join(d.name for d in seqs)}) has "
        f"'{directory}'; declare it in the sequence that holds it"
        for name, meta in declared.items()
        if isinstance(meta, dict)
        and not meta.get("suffix")
        and not any(
            (d / (directory := meta.get("directory", name))).exists() for d in seqs
        )
    ]


def _load_refusal(path: Path, declare: Path | None) -> str | None:
    """Why opening the dataset fails, if it does.

    The checks above read the sidecars and the clocks; this one asks the
    question itself, so `check` never answers OK for a dataset that does not
    open -- whatever refusal loading gains later. Only run when nothing else
    was found: a known issue is clearer than the exception it leads to.

    `check` writes nothing, and opening a directory that has no ``.apairo``
    yet writes one: it is opened with the write refused, as on a read-only
    mount (loading then keeps its detection in memory)."""
    profiled = _profiled_status_class(path)
    if profiled is not None and not config_exists(path):
        return None
    try:
        with warnings.catch_warnings(), _writing_nothing():
            warnings.simplefilter("ignore")
            if profiled is not None:
                profiled(path)
            else:
                RawDataset(path, declare=str(declare) if declare else None)
    except Exception as exc:
        return f"loading refuses this dataset: {exc}"
    return None


def cmd_check(args: argparse.Namespace) -> int:
    path = Path(args.path).expanduser()
    if not path.is_dir():
        print(f"Not a directory: {path}", file=sys.stderr)
        return 2
    found = _check_issues(
        path, Path(args.declare).expanduser() if args.declare else None
    )
    if found is None:
        print(
            f"'{path}' is not an apairo dataset (no .apairo, no sequences). "
            f"Run `apairo init` to set it up.",
            file=sys.stderr,
        )
        return 1
    issues, warned = found
    if args.declare:
        issues += _external_declare_issues(path, args.declare)
    if args.json:
        print(
            json.dumps(
                {"ok": not issues, "issues": issues, "warnings": warned},
                indent=2,
                sort_keys=True,
            )
        )
    else:
        if issues:
            print(f"{len(issues)} issue{'s' if len(issues) != 1 else ''}:")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("OK -- no issues")
        if warned:
            print(f"{len(warned)} warning{'s' if len(warned) != 1 else ''}:")
            for warning in warned:
                print(f"  - {warning}")
    return 1 if issues else 0


# ── declare (scaffold) ────────────────────────────────────────────────────────

_DECLARE_HEADER = """\
# apairo declaration -- how to read this dataset. This file is yours: apairo
# reads it and never edits it. Uncomment the hints you need, delete the rest.
# Named <sequence>/apairo.yaml it is auto-discovered; under any other name or
# location, pass it explicitly: RawDataset(..., declare=...) / --declare FILE.
version: 1
channels:"""


def _yaml_scalar(name: str) -> str:
    """*name* as a YAML scalar that reads back as the same string.

    A bare word is kept bare unless YAML would resolve it to a non-string
    (``0``, ``2011_09_26``, ``yes``, ``null``). Anything else is a JSON string,
    which YAML reads as double-quoted and which stays ASCII-only whatever the
    locale the file is read in."""
    if re.fullmatch(r"[A-Za-z0-9_-]+", name) and isinstance(yaml.safe_load(name), str):
        return name
    return json.dumps(name)


def _declare_key_hint(channel_dir: Path, fmt: Format) -> str | None:
    """A ``key:`` line for a channel with no clock on disk.

    Without a ``timestamps.txt`` the channel cannot load at all until a key is
    declared, so when the stems of a per-frame format carry a confident epoch
    (a trailing digit run wide enough to name its unit, possibly followed by a
    literal tail like ``_toaster``) the line is emitted **uncommented** -- the
    scaffold should load as generated. Otherwise a commented hint marks the
    homework: a filename regex, or a sidecar for a stacked format. A clock form
    of the format's own is its :meth:`~apairo.core.formats.Format.declare_hints`."""
    if (channel_dir / "timestamps.txt").exists() or fmt.key_forms:
        return None
    if not fmt.per_frame:
        return (
            "    # key: {file: <one timestamp per row>}"
            "   # no timestamps.txt -- declare the clock"
        )
    stems = [f.stem for f in fmt.data_files(channel_dir)]
    if not stems:
        return None
    m = re.search(r"(\d+)(\D*)$", stems[0])
    if m is None:
        return (
            "    # key: {name: '<regex, one capture group>'}"
            "   # no timestamps.txt -- declare the clock"
        )
    # <sec>.<fraction> (or <sec>_<fraction>): the last digit run is the
    # fraction, not an epoch. Two groups combine as float("<sec>.<fraction>"),
    # whatever the width of the fraction.
    two = re.search(r"(\d+)[._](\d+)(\D*)$", stems[0])
    if two is not None and two.start(2) == m.start(1):
        pattern = "(\\d+)[._](\\d+)" + re.escape(m.group(2)) + "$"
        n, unit = epoch_unit(two.group(1))
        if unit is None:
            return (
                f"    # key: {{name: '{pattern}'}}"
                "   # two digit runs per stem -- check how they combine"
            )
        return (
            f"    key: {{name: '{pattern}'}}"
            f"   # <sec>.<fraction> stems, {n}-digit seconds -- verify"
        )
    n, unit = epoch_unit(m.group(1))
    pattern = "(\\d+)" + re.escape(m.group(2)) + "$"
    if unit is not None and _is_counter(stems, m.group(2)):
        unit = None
    if unit is None:
        return f"    # key: {{name: '{pattern}'}}   # index parsed from the stems"
    return (
        f"    key: {{name: '{pattern}', units: [{unit}]}}"
        f"   # {n}-digit epoch guessed from the stems -- verify"
    )


def _is_counter(stems: list[str], tail: str) -> bool:
    """Whether the trailing numbers of *stems* are a frame index, not a date:
    zero-padded below their width (``0000000004``) or consecutive integers."""
    runs = [re.search(r"(\d+)" + re.escape(tail) + "$", s) for s in stems]
    digits = [r.group(1) for r in runs if r is not None]
    if len(digits) != len(stems):
        return False
    if int(digits[0]) < 10 ** (len(digits[0]) - 1):
        return True
    values = sorted(int(d) for d in digits)
    return len(values) > 1 and all(
        b - a == 1 for a, b in zip(values, values[1:], strict=False)
    )


def cmd_declare(args: argparse.Namespace) -> int:
    path = Path(args.path).expanduser()
    if not path.is_dir():
        print(f"Not a directory: {path}", file=sys.stderr)
        return 2

    if _is_sequence(path):
        seq_dirs, is_root = [path], False
    else:
        seq_dirs, is_root = _sequence_dirs(path), True
    if not seq_dirs:
        print(f"'{path}' has no recognizable channels or sequences.", file=sys.stderr)
        return 1

    out: Path | None
    if args.output is None:
        out = path / DECLARATION_FILE
    else:
        out = None if args.output == "-" else Path(args.output).expanduser()
    if out is not None and out.exists():
        print(
            f"Refusing to overwrite '{out}' -- the declaration is yours; "
            f"delete it first for a fresh scaffold.",
            file=sys.stderr,
        )
        return 1

    # name -> (loader, channel directory, location fields to declare)
    channels: dict[str, tuple[str, Path, dict]] = {}
    for seq in seq_dirs:
        for d in sorted(seq.iterdir()):
            if not d.is_dir() or d.name.startswith(".") or d.name in channels:
                continue
            loader = _detect_loader(d)
            if loader is not None:
                channels[d.name] = (loader, d, {})
        # A directory holding its data files itself: its channels read from ".".
        for name, entry in _bare_channel_entries(seq).items():
            if name in channels or entry.get("suffix"):
                continue
            location = {k: entry[k] for k in ("directory", "array_file") if k in entry}
            channels[name] = (entry["loader"], seq, location)
    if not channels:
        print(f"No recognizable channels under '{path}'.", file=sys.stderr)
        return 1

    lines = [_DECLARE_HEADER]
    for name, (loader, d, location) in channels.items():
        lines.append(f"  {_yaml_scalar(name)}:")
        lines.append(f"    loader: {loader}")
        if "directory" in location:
            lines.append(f"    directory: {_yaml_scalar(location['directory'])}")
        if "array_file" in location:
            lines.append(f"    array_file: {_yaml_scalar(location['array_file'])}")
        lines.append("    # alias: <public name at load time>")
        fmt = get_format(loader)
        try:
            lines += fmt.declare_hints(d, location)
        except Exception as exc:
            # A hint is a convenience, but its failure is the plugin author's to see.
            print(
                f"apairo declare: format '{loader}' failed to hint channel "
                f"'{name}' ({type(exc).__name__}: {exc}); no hint written.",
                file=sys.stderr,
            )
        key_hint = _declare_key_hint(d, fmt)
        if key_hint:
            lines.append(key_hint)
    text = "\n".join(lines) + "\n"

    if out is None:
        print(text, end="")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    where = "applies to every sequence; " if is_root else ""
    print(f"wrote {out}  ({len(channels)} channel(s) -- {where}a scaffold; edit it)")
    return 0


# ── init ────────────────────────────────────────────────────────────────────


def _hint_unregistered(cls, path: Path) -> None:
    """After init, surface directories that look like preprocessed channels but
    were not registered, so the user can declare the ones they want. Report-only."""
    detect = getattr(cls, "unregistered_channels", None)
    if detect is None:
        return
    try:
        candidates = detect(path)
    except Exception:
        return
    if not candidates:
        return
    print("\nLooks like preprocessed channels, not registered:")
    for name, loader in sorted(candidates.items()):
        print(f"  - {name} ({loader})")
    print(
        f"Declare the ones you want with {cls.__name__}.register_channel("
        f"root, '<name>', '<loader>', timestamps_from=..., sources=[...])."
    )


def _print_registered(path: Path) -> None:
    """List the channels a profiled init just wrote. The generic status is
    profile-unaware (it would look for canonical names as root-level dirs), so we
    report what was registered rather than re-interpreting the config."""
    channels = read_config(path).get("channels", {}) if config_exists(path) else {}
    listing = ", ".join(
        f"{k} ({v.get('loader', '?')})" for k, v in sorted(channels.items())
    )
    print(f"registered: {listing or '-'}")


def cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.path).expanduser()
    if not path.is_dir():
        print(f"Not a directory: {path}", file=sys.stderr)
        return 2
    cls = get_dataset(args.as_)
    extra = {}
    if args.declare:
        if issubclass(cls, ProfiledDataset):
            print(
                f"--declare applies to the RawDataset family; "
                f"{cls.__name__} channels come from its built-in profile.",
                file=sys.stderr,
            )
            return 2
        extra["declare"] = args.declare
    try:
        written = cls.init(
            path, merge=not args.force, overwrite=args.force, name=args.name, **extra
        )
    except NoNewChannels:
        print(f"'{path}' is already up to date: no new channel to register.")
        return 0
    except (FileNotFoundError, ValueError, FileExistsError) as exc:
        print(f"init failed: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(
            f"init failed: cannot write in '{path}' ({exc}). Run it on a writable "
            f"copy; loading the dataset needs no init, it keeps its registry in memory.",
            file=sys.stderr,
        )
        return 1
    rel = written.relative_to(path) if written.is_relative_to(path) else written
    print(f"wrote {rel}  (as {cls.__name__})")
    if issubclass(cls, ProfiledDataset):
        _print_registered(path)
        _hint_unregistered(cls, path)
    else:
        status = _build_status(
            path, Path(args.declare).expanduser() if args.declare else None
        )
        if status is not None:
            _print_status(status)
    return 0


# ── export ────────────────────────────────────────────────────────────────────


def cmd_export(args: argparse.Namespace) -> int:
    src = Path(args.src).expanduser()
    if not src.is_dir():
        print(f"Not a directory: {src}", file=sys.stderr)
        return 2
    refusal = (
        "`apairo export` covers the RawDataset family only (folders of channel "
        "directories); a profiled dataset's own layout (SemanticKITTI, Rellis-3D, "
        "GOOSE) is not exported."
    )
    try:
        # Read as a RawDataset, a profiled layout fails on whatever it lacks
        # first (a clock), which is not the reason.
        cls = find_dataset(read_manifest(src).get("class"))
        if cls is not None and issubclass(cls, ProfiledDataset):
            print(f"export failed: {refusal}", file=sys.stderr)
            return 1
        ds: Any = RawDataset(src, keys=args.keys or None, declare=args.declare)
        if args.sequences:
            ds = ds.filter_sequences(args.sequences)
        out = ds.export(args.dest, overwrite=args.overwrite, link=args.link)
    except KeysEmptyError:
        print(
            f"export failed: no channel to export under '{src}'. {refusal}",
            file=sys.stderr,
        )
        return 1
    except (FileNotFoundError, ValueError, FileExistsError, KeyError) as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return 1
    print(f"exported {out}")
    return 0


# ── alias ─────────────────────────────────────────────────────────────────────


def _alias_targets(path: Path, channel: str) -> list[Path]:
    """Sequence directories under *path* whose config declares *channel*.

    A single sequence resolves to itself; a root resolves to every sequence
    holding the channel -- so one command aliases the channel everywhere."""
    if config_exists(path) and channel in read_config(path).get("channels", {}):
        return [path]
    return [
        d
        for d in _sequence_dirs(path)
        if config_exists(d) and channel in read_config(d).get("channels", {})
    ]


def _declared_alias_clash(seq: Path, channel: str, alias: str | None) -> str | None:
    """Why an alias for *channel* cannot be set or cleared from the registry: a
    declaration (``apairo.yaml``, which loading lays over ``channels.yaml``)
    already gives the channel its alias, or gives *alias* to another channel."""
    for decl in (declaration_path(seq), inherited_declaration(seq)):
        if decl is None or not Path(decl).is_file():
            continue
        try:
            declared = read_declaration(decl)
        except ValueError:
            continue
        mine = declared.get(channel, {}).get("alias")
        if mine:
            return (
                f"'{channel}' takes its alias '{mine}' from {decl}, which "
                f"`apairo alias` does not edit; change it there"
            )
        for other, meta in declared.items():
            if alias and other != channel and meta.get("alias") == alias:
                return (
                    f"'{alias}' is already the alias of '{other}', declared in "
                    f"{decl}; change it there"
                )
    return None


def cmd_alias(args: argparse.Namespace) -> int:
    path = Path(args.path).expanduser()
    if not path.is_dir():
        print(f"Not a directory: {path}", file=sys.stderr)
        return 2
    if not args.remove and not args.alias:
        print(
            "Provide an alias (`apairo alias <channel> <alias>`) or pass --remove.",
            file=sys.stderr,
        )
        return 2

    targets = _alias_targets(path, args.channel)
    if not targets:
        print(
            f"Channel '{args.channel}' is not declared under '{path}'.", file=sys.stderr
        )
        return 1

    new_alias = None if args.remove else args.alias
    # Validate every target before writing any, so a clash leaves nothing half-set.
    # With --force an alias-vs-alias clash is allowed; a directory-name clash is not.
    clashes = [
        (seq, msg)
        for seq in targets
        if (
            msg := _declared_alias_clash(seq, args.channel, new_alias)
            or alias_conflict(seq, args.channel, new_alias, force=args.force)
        )
    ]
    if clashes:
        for seq, msg in clashes:
            print(f"cannot alias in '{seq.name}': {msg}", file=sys.stderr)
        if any("change it there" in msg for _, msg in clashes):
            return 1  # a declaration holds it: the message says where to edit
        directory = any("directory name" in msg for _, msg in clashes)
        print(
            "Pick another name"
            + (
                "."
                if directory
                else ", clear the conflicting alias with `apairo alias <channel> "
                "--remove`, or pass --force to reassign it."
            ),
            file=sys.stderr,
        )
        return 1

    displaced: set[str] = set()
    for seq in targets:
        displaced.update(set_alias(seq, args.channel, new_alias, force=args.force))

    where = "1 sequence" if len(targets) == 1 else f"{len(targets)} sequences"
    if args.remove:
        print(f"removed alias of '{args.channel}' ({where})")
    else:
        print(f"aliased '{args.channel}' as '{args.alias}' ({where})")
    if displaced:
        print(f"  displaced: {', '.join(sorted(displaced))} (now unaliased)")
    return 0


def _channel_targets(path: Path, channel: str) -> list[Path]:
    """Sequence directories under *path* whose config declares *channel*.

    Mirrors :func:`_alias_targets`: a single sequence resolves to itself, a root
    to every sequence holding the channel -- so one command removes it everywhere."""
    if config_exists(path) and channel in read_config(path).get("channels", {}):
        return [path]
    return [
        d
        for d in _sequence_dirs(path)
        if config_exists(d) and channel in read_config(d).get("channels", {})
    ]


def cmd_channel_remove(args: argparse.Namespace) -> int:
    path = Path(args.path).expanduser()
    if not path.is_dir():
        print(f"Not a directory: {path}", file=sys.stderr)
        return 2

    targets = _channel_targets(path, args.channel)
    if not targets:
        print(
            f"Channel '{args.channel}' is not declared under '{path}'.", file=sys.stderr
        )
        return 1

    # A profiled dataset keeps one root channels.yaml but stores data per
    # sequence; its own remove_channel cascades --purge across the sequences,
    # which the generic root/key deletion cannot reach.
    profiled = _profiled_status_class(path)
    where = (
        "the dataset"
        if profiled is not None
        else "1 sequence"
        if len(targets) == 1
        else f"{len(targets)} sequences"
    )

    # Across every target: is it raw anywhere, and what still depends on it?
    is_raw = False
    dependents: set[str] = set()
    for seq in targets:
        channels = read_config(seq).get("channels", {})
        if channels[args.channel].get("kind", "raw") == "raw":
            is_raw = True
        dependents.update(channel_dependents(channels, args.channel))

    # Removing a raw (source) channel, or deleting data, is hard to undo: warn,
    # then confirm unless --yes. A preprocessed channel without --purge is cheap
    # (regenerable, data untouched) and removed silently.
    if dependents:
        print(
            f"warning: '{args.channel}' is still referenced by "
            f"{', '.join(sorted(dependents))} (timestamps_from/sources/shared directory).",
            file=sys.stderr,
        )
    if is_raw:
        print(f"warning: '{args.channel}' is a RAW (source) channel.", file=sys.stderr)
    if args.purge:
        print(
            "warning: --purge will delete the channel's data directory on disk.",
            file=sys.stderr,
        )

    if (is_raw or args.purge) and not args.yes:
        verb = "Remove and delete data for" if args.purge else "Remove"
        try:
            resp = input(f"{verb} '{args.channel}' in {where}? [y/N] ")
        except EOFError:
            resp = ""
        if resp.strip().lower() not in ("y", "yes"):
            print("aborted")
            return 1

    deleted: list[Path] = []
    try:
        if profiled is not None:
            profiled.remove_channel(
                path, args.channel, data=args.purge, deleted=deleted
            )
        else:
            for seq in targets:
                remove_channel(seq, args.channel, data=args.purge, deleted=deleted)
    except (ValueError, KeyError, FileNotFoundError, TimeoutError) as exc:
        print(f"channel remove failed: {exc}", file=sys.stderr)
        return 1

    suffix = ""
    if args.purge:
        suffix = " (data deleted)" if deleted else " (no data found to delete)"
    print(f"removed channel '{args.channel}' from {where}{suffix}")
    if args.purge and not deleted:
        print(
            f"warning: --purge deleted nothing: the data of '{args.channel}' is "
            f"not stored under a path apairo can attribute to it alone (a "
            f"folder shared with other channels, or a suffixed channel with no "
            f"matching file); remove it by hand if it is not wanted.",
            file=sys.stderr,
        )
    return 0


# ── entry point ───────────────────────────────────────────────────────────────


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "path", nargs="?", default=".", help="dataset directory (default: .)"
    )


BUILTIN_COMMANDS = frozenset(
    {"init", "declare", "status", "check", "alias", "channel", "export"}
)


def _discover_plugins() -> dict:
    """Ecosystem subcommands registered under the ``apairo.cli_plugins`` entry
    point group (e.g. ``apairo extractor`` from ``apairo_ros``).

    Discovery is by installed metadata only -- apairo never imports or depends
    on its tools; it dispatches to whatever is installed.
    """
    from importlib.metadata import entry_points

    # A plugin never takes the name of a command apairo ships: `apairo status`
    # is apairo's whatever is installed beside it.
    return {
        ep.name: ep
        for ep in entry_points(group="apairo.cli_plugins")
        if ep.name not in BUILTIN_COMMANDS
    }


def _build_parser(plugin_names) -> argparse.ArgumentParser:
    epilog = None
    if plugin_names:
        epilog = (
            "ecosystem commands: "
            + ", ".join(sorted(plugin_names))
            + "   (run `apairo <command> --help`)"
        )
    parser = argparse.ArgumentParser(
        prog="apairo",
        description="Inspect and initialize apairo datasets.",
        epilog=epilog,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser(
        "init", help="write .apairo sidecars by scanning a directory"
    )
    _add_common(p_init)
    p_init.add_argument(
        "--as",
        dest="as_",
        metavar="CLASS",
        choices=dataset_names(),
        default="RawDataset",
        help="initialize with this dataset class (default: RawDataset)",
    )
    p_init.add_argument("--name", help="dataset name for the root manifest")
    p_init.add_argument(
        "--force",
        action="store_true",
        help="rebuild from scratch (default: merge, non-destructive)",
    )
    p_init.add_argument(
        "--declare",
        metavar="FILE|NAME",
        help="external declaration the scan should respect -- a file, or the "
        "name of one that ships with apairo (the in-tree apairo.yaml is always "
        "read)",
    )

    p_declare = sub.add_parser(
        "declare",
        help="scaffold a declaration file (apairo.yaml) from a directory scan",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Scaffold a declaration -- the human-owned half of the channel\n"
            "metadata: HOW to read this dataset (loaders, aliases, filename-key\n"
            "regexes, pcd `fields` contracts). apairo reads it and never edits\n"
            "it, so `init --force` cannot destroy it.\n"
            "\n"
            "The scan pre-fills every detected channel: its loader, the actual\n"
            "field list from the first PCD header, and -- when a channel has no\n"
            "timestamps.txt -- an active `key:` guessed from the stems (epoch\n"
            "width -> unit, literal tails kept) or from a table's clock column,\n"
            "so the scaffold loads as generated. Commented hints mark the\n"
            "optional refinements (a sidecar `key: {file: ...}` for a stacked\n"
            "array)."
        ),
        epilog=(
            "naming (like a Dockerfile):\n"
            f"  <dir>/{DECLARATION_FILE} is the conventional name, auto-discovered.\n"
            "  On a dataset ROOT it applies to every sequence (a sequence's own\n"
            f"  {DECLARATION_FILE} refines it). Any other name/location works,\n"
            "  passed explicitly: RawDataset(..., declare=...) or --declare FILE\n"
            "  (or the name of a declaration that ships with apairo)\n"
            "  on init/status/check.\n"
            "\n"
            "examples:\n"
            "  apairo declare /data/seq              # writes /data/seq/apairo.yaml\n"
            "  apairo declare /data/root             # root: applies to every sequence\n"
            "  apairo declare /data/seq -o -         # print to stdout\n"
            "  apairo declare /data/seq -o eval.yaml # your name, passed via --declare\n"
            "\n"
            "Refuses to overwrite an existing declaration: the file is yours the\n"
            "moment it exists. Validate with `apairo status` / `apairo check`."
        ),
    )
    _add_common(p_declare)
    p_declare.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help=f"write here instead of <dir>/{DECLARATION_FILE} ('-' for stdout)",
    )

    p_status = sub.add_parser("status", help="show what a dataset directory contains")
    _add_common(p_status)
    p_status.add_argument("--json", action="store_true", help="machine-readable output")
    p_status.add_argument(
        "--declare",
        metavar="FILE|NAME",
        help="read the dataset through this external declaration -- a file, or "
        "the name of one that ships with apairo -- and validate it",
    )
    p_status.add_argument(
        "--sequence",
        "-s",
        dest="sequence",
        metavar="ID",
        help="show the per-channel detail for a single sequence "
        "(by id), addressed from the dataset root -- avoids "
        "pointing status at the nested sequence directory",
    )
    p_status.add_argument(
        "--show-tf",
        dest="show_tf",
        action="store_true",
        help="include the transform layer: static calibration and "
        "dynamic tf channels (hidden by default)",
    )
    p_status.add_argument(
        "--missing",
        action="store_true",
        help="(root) per-sequence breakdown of which channels each "
        "sequence lacks vs the union of all channels",
    )

    p_check = sub.add_parser(
        "check",
        help="validate a dataset: its channels and clocks, its declarations, "
        "its manifest, calibration and views; exit 1 on any issue",
    )
    _add_common(p_check)
    p_check.add_argument("--json", action="store_true", help="machine-readable output")
    p_check.add_argument(
        "--declare",
        metavar="FILE|NAME",
        help="read the dataset through this external declaration -- a file, or "
        "the name of one that ships with apairo -- and validate it",
    )

    p_alias = sub.add_parser(
        "alias",
        help="expose a channel under a clean public name (e.g. ouster_points as lidar)",
    )
    p_alias.add_argument("channel", help="the channel's on-disk directory name")
    p_alias.add_argument(
        "alias", nargs="?", help="public name to expose it under (omit with --remove)"
    )
    p_alias.add_argument(
        "--path", default=".", help="dataset directory (default: .); root-aware"
    )
    p_alias.add_argument(
        "--remove",
        action="store_true",
        help="clear the channel's alias instead of setting it",
    )
    p_alias.add_argument(
        "--force",
        action="store_true",
        help="reassign the alias even if another channel holds it "
        "(that channel is left unaliased)",
    )

    p_channel = sub.add_parser("channel", help="manage channel declarations in .apairo")
    channel_sub = p_channel.add_subparsers(dest="channel_command", required=True)
    p_channel_remove = channel_sub.add_parser(
        "remove", help="drop a channel's declaration (optionally delete its data)"
    )
    p_channel_remove.add_argument(
        "channel", help="the channel's on-disk directory name"
    )
    p_channel_remove.add_argument(
        "--path", default=".", help="dataset directory (default: .); root-aware"
    )
    p_channel_remove.add_argument(
        "--purge",
        action="store_true",
        help="also delete the channel's data directory on disk "
        "(destructive; default keeps the files)",
    )
    p_channel_remove.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="skip the confirmation prompt for raw channels / --purge",
    )

    p_export = sub.add_parser(
        "export",
        help="copy a subset (sequences x channels) to a new self-contained root",
    )
    p_export.add_argument("src", help="source dataset root or sequence directory")
    p_export.add_argument(
        "dest",
        help="destination root (created; must be empty, or an export with --overwrite)",
    )
    p_export.add_argument(
        "--keys",
        nargs="+",
        metavar="CHANNEL",
        help="channels to include (default: all)",
    )
    p_export.add_argument(
        "--declare",
        metavar="FILE|NAME",
        help="read the dataset through this external declaration -- a file, or "
        "the name of one that ships with apairo; it is folded into the copy's "
        "channels.yaml (the in-tree apairo.yaml is always read)",
    )
    p_export.add_argument(
        "--sequences",
        nargs="+",
        metavar="ID",
        help="sequence ids to include (default: all)",
    )
    p_export.add_argument(
        "--overwrite", action="store_true", help="replace a previous export"
    )
    p_export.add_argument(
        "--link",
        action="store_true",
        help="hardlink data files on the same filesystem (near-free; falls back to copy)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)

    # Ecosystem dispatch: `apairo <plugin> ...` hands the rest to the plugin,
    # which parses its own arguments. Built-ins (init/status) fall through.
    plugins = _discover_plugins()
    if argv and argv[0] in plugins:
        plugin_main = plugins[argv[0]].load()
        result = plugin_main(argv[1:])
        raise SystemExit(result if isinstance(result, int) else 0)

    args = _build_parser(set(plugins)).parse_args(argv)
    if getattr(args, "declare", None):
        # The name of a declaration that ships with apairo stands for its file;
        # a missing file is left for the command to report.
        try:
            args.declare = str(resolve_declaration(args.declare))
        except FileNotFoundError:
            pass
    handler = {
        "init": cmd_init,
        "declare": cmd_declare,
        "status": cmd_status,
        "check": cmd_check,
        "alias": cmd_alias,
        "channel": cmd_channel_remove,  # only sub-action is `remove`
        "export": cmd_export,
    }[args.command]
    try:
        code = handler(args)
    except ConfigError as exc:
        # A sidecar that cannot be read as written: say which, not a traceback.
        print(f"apairo {args.command}: {exc}", file=sys.stderr)
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
