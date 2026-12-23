from __future__ import annotations

import contextlib
import functools
import os
import tempfile
import time
import warnings
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import yaml

from apairo.core.channel_files import (
    channels_sharing,
    incomplete_message,
    is_incomplete,
)
from apairo.core.formats import find_format, format_names, formats

CONFIG_DIR = ".apairo"
CHANNELS_FILE = "channels.yaml"
CALIBRATION_FILE = "calibration.yaml"
DATASET_FILE = "dataset.yaml"
# The human-owned declaration, at the sequence root (NOT inside .apairo): how to
# read this directory. apairo reads it and never writes it -- see read_declaration.
DECLARATION_FILE = "apairo.yaml"
CONFIG_FILENAME = CONFIG_DIR  # alias kept for external code that checks (path / CONFIG_FILENAME).exists()


# Time units for a filename-parsed key's `units:` sugar (each maps to a factor in
# seconds; `units` compiles to `scale`). See docs/datasets/bring-your-own-dataset.md.
KEY_UNITS: dict[str, float] = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


def safe_config_name(name: str, *, label: str = "path") -> str:
    """A config-supplied path component (from a possibly-untrusted ``channels.yaml``
    or profile) must be a plain relative name that stays under its parent: reject an
    absolute path, a drive, a root anchor (a leading ``/`` or ``\\``), or a ``..``
    escape, so a downloaded dataset cannot read or write outside its own tree.
    Checked under BOTH POSIX and Windows rules -- a leading ``/`` is not
    ``is_absolute()`` on Windows, so a single-flavor check would leave a hole."""
    for flavor in (PurePosixPath(name), PureWindowsPath(name)):
        if flavor.is_absolute() or flavor.drive or flavor.root or ".." in flavor.parts:
            raise ValueError(
                f"{label}: '{name}' must be a relative path with no '..', drive, or "
                f"root anchor."
            )
    return name


def _inside(root_dir: Path, name: str, *, label: str) -> Path:
    """``root_dir / name`` resolved, refused unless it stays inside *root_dir*
    -- by its spelling (:func:`safe_config_name`) and once symbolic links are
    followed. For the paths apairo is about to delete."""
    root = Path(root_dir).resolve()
    target = (root / safe_config_name(name, label=label)).resolve()
    if target != root and root not in target.parents:
        raise ValueError(
            f"{label}: '{name}' resolves to {target}, outside the dataset "
            f"directory {root}."
        )
    return target


# ── .apairo schema, version 1 ────────────────────────────────────────────────
# The on-disk contract. Validation is tolerant: an unknown field is reported as a
# warning and otherwise ignored, so a sidecar written by a newer apairo still
# loads on an older one. See docs/datasets/apairo-schema.md.
SCHEMA_VERSION = 1

_DECLARATION_TOP_FIELDS: frozenset[str] = frozenset({"version", "channels"})
# `removed`: channels taken out with `channel remove`, which a profiled dataset
# would otherwise load again by default since its profile names them.
_CHANNELS_TOP_FIELDS: frozenset[str] = _DECLARATION_TOP_FIELDS | {"removed"}
_CHANNEL_FIELDS: frozenset[str] = frozenset(
    {
        "kind",
        "loader",
        "timestamps_from",
        "sources",
        "frame",
        "transform",
        "alias",
        "directory",
        "suffix",
        "array_file",
        "fields",
        "key",
        "order",
        "latency",
        "recipe",
        "frame_order",
        "sync",
    }
)
# What a channel field read by a format is for, in the message given when the
# channel's format does not read it. A plugin's own fields need no entry.
_FORMAT_FIELD_PURPOSE: dict[str, str] = {
    "array_file": "selects a stacked array",
    "fields": "declares a field contract",
}
_CHANNEL_KINDS: frozenset[str] = frozenset({"raw", "preprocess"})
# Machine provenance a declaration may not claim: these fields are written by
# run_preprocess into .apairo/channels.yaml and record what apairo *did*, not
# how to read the tree.
_DECLARATION_REFUSED: frozenset[str] = frozenset(
    {"sources", "recipe", "frame_order", "sync"}
)
# `source` is provenance: the stream the transform was read from (apairo_ros
# records the TF topic).
_TRANSFORM_FIELDS: frozenset[str] = frozenset(
    {"parent", "child", "static", "format", "source"}
)
# Fields older versions wrote and the current schema dropped: reported once per
# file as deprecated, with what to do, rather than once per channel as unknown.
_DEPRECATED_CHANNEL_FIELDS: dict[str, str] = {
    "has_timestamps": "dropped from the schema in apairo 0.2.1 and never read",
}

# class (profiled root) | name/sequences/channels (generic root roll-up).
_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {"version", "class", "name", "sequences", "channels"}
)

_CALIBRATION_TOP_FIELDS: frozenset[str] = frozenset(
    {"version", "transforms", "cameras"}
)
_CALIBRATION_TRANSFORM_FIELDS: frozenset[str] = frozenset({"parent", "child", "matrix"})
# Field names mirror ROS CameraInfo -- the canonical source of intrinsics.
_CALIBRATION_CAMERA_FIELDS: frozenset[str] = frozenset(
    {"K", "D", "distortion_model", "width", "height", "R", "P"}
)


def _unknown(present, known: frozenset[str], where: str) -> list[str]:
    """Warnings for keys in *present* not in the version-1 schema (*known*).

    Tolerant by policy -- unknown fields are ignored at load time; this only
    surfaces them (a typo, or a field from a newer apairo)."""
    if not isinstance(present, dict):
        return []
    return [
        f"{where}: unknown field '{k}' (ignored -- not in the version {SCHEMA_VERSION} schema)"
        for k in present
        if k not in known
    ]


def _regex_groups(pattern) -> int | None:
    """Number of capture groups in *pattern*, or ``None`` if it is not a string
    or does not compile as a regex."""
    import re

    if not isinstance(pattern, str):
        return None
    try:
        return re.compile(pattern).groups
    except re.error:
        return None


def latency_seconds(value) -> float:
    """A channel's declared ``latency``, in seconds: a finite number. A numeric
    string is read as one -- YAML takes ``8e-3`` for a string."""
    if not isinstance(value, bool):
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            seconds = float("nan")
        if np.isfinite(seconds):
            return seconds
    raise ValueError(
        f"'latency' is a number of seconds -- how long before its timestamp each "
        f"frame was captured -- got {value!r}"
    )


def _quoted(names: list[str]) -> str:
    """``'a'``, ``'a' and 'b'``, ``'a', 'b' and 'c'``."""
    quoted = [f"'{n}'" for n in names]
    return (
        quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} and {quoted[-1]}"
    )


def _channel_fields() -> frozenset[str]:
    """The channel fields of the schema, plus those a registered format reads
    (a plugin's own fields are known, not reported as typos)."""
    return _CHANNEL_FIELDS.union(*(f.fields for f in formats()))


def _reads(loader, name: str) -> bool:
    """Does the format of *loader* read the channel field *name*? An absent or
    unknown loader is given the benefit of the doubt (reported elsewhere)."""
    fmt = find_format(loader)
    return fmt is None or name in fmt.fields


def _array_file_found(storage_dir: Path, name: str, loader) -> bool:
    """Would loading find *name*? A file of that name, or for a format that
    takes a glob there, a pattern matching exactly one."""
    if (storage_dir / name).is_file():
        return True
    fmt = find_format(loader)
    if not (name and fmt is not None and fmt._globs_array_file):
        return False
    return len(list(storage_dir.glob(name))) == 1


def _verify_format_fields(key: str, meta: dict, storage_dir: Path) -> list[str]:
    """A field some format reads, set on a channel whose format does not."""
    fmt = find_format(meta.get("loader"))
    if fmt is None:
        return []
    out: list[str] = []
    for name in sorted(set(meta) - fmt.fields):
        readers = [f.name for f in formats() if name in f.fields]
        if not readers:
            continue
        purpose = _FORMAT_FIELD_PURPOSE.get(name, "is a format field")
        out.append(
            f"Channel '{key}': '{name}' {purpose} and is only meaningful for the "
            f"{_quoted(readers)} loader{'s' if len(readers) > 1 else ''} "
            f"(got '{fmt.name}')"
        )
    return out


def _verify_key_order(key: str, meta: dict, storage_dir: Path) -> list[str]:
    """Issues with a channel's ``key`` / ``order`` specs (the filename-parsed
    contract), and with the fields its format reads. Returns issue strings;
    never raises."""
    out: list[str] = []
    loader = meta.get("loader")
    fmt = find_format(loader)
    spec = meta.get("key")
    # Clock forms the data itself provides (a table's column), each with the
    # formats that provide it -- beside the core's filename and sidecar forms.
    providers: dict[str, list[str]] = {}
    for f in formats():
        for form in f.key_forms:
            providers.setdefault(form, []).append(f.name)
    data_forms = sorted(set(spec) & set(providers)) if isinstance(spec, dict) else []
    has_order = meta.get("order") is not None
    if fmt is not None and not fmt.per_frame:
        # A stacked format has no per-frame filenames: no filename regex, no
        # 'order'. Its clock is a form its data provides, or a sidecar file.
        if fmt.key_forms:
            if (isinstance(spec, dict) and "name" in spec) or has_order:
                forms = " or ".join(
                    f"'key: {{{form}: ...}}'" for form in sorted(fmt.key_forms)
                )
                out.append(
                    f"channel '{key}': a '{loader}' channel has no per-frame filenames "
                    f"-- give its clock as {forms} (or 'key: {{file: ...}}'), not a "
                    f"filename regex or an 'order'"
                )
        elif (isinstance(spec, dict) and "name" in spec) or has_order:
            # A sidecar (`key: {file: ...}`) is a stacked channel's clock; a
            # filename regex or an `order` needs files to read it from.
            per_frame = ", ".join(f.name for f in formats() if f.per_frame)
            out.append(
                f"channel '{key}': a filename 'key' or an 'order' needs a per-frame "
                f"loader ({per_frame}), not the stacked '{loader}' loader -- give "
                f"its clock as 'key: {{file: ...}}'"
            )
    for form in data_forms:
        if fmt is not None and form not in fmt.key_forms:
            names = " or ".join(f"'{n}'" for n in providers[form])
            out.append(
                f"channel '{key}': 'key.{form}' reads the clock from the data and "
                f"needs the {names} loader (got '{loader}')"
            )
    if spec is not None:
        if not isinstance(spec, dict):
            out.append(f"channel '{key}': 'key' is not a mapping")
        else:
            has_name, has_file = "name" in spec, "file" in spec
            if has_name + has_file + len(data_forms) != 1:
                known = ["'name'", "'file'", *(f"'{f}'" for f in sorted(providers))]
                out.append(
                    f"channel '{key}': 'key' must specify exactly one of "
                    f"{', '.join(known[:-1])} or {known[-1]}"
                )
            if has_name:
                groups = _regex_groups(spec["name"])
                scale = spec.get("scale")
                units = spec.get("units")
                if groups is None:
                    out.append(f"channel '{key}': 'key.name' is not a valid regex")
                elif groups == 0:
                    out.append(f"channel '{key}': 'key.name' needs a capture group")
                if scale is not None and units is not None:
                    out.append(
                        f"channel '{key}': 'key' has both 'units' and 'scale' -- "
                        f"'units' is sugar for 'scale', give one"
                    )
                if units is not None:
                    if not isinstance(units, list):
                        out.append(f"channel '{key}': 'key.units' must be a list")
                    else:
                        unknown = [
                            u
                            for u in units
                            if not isinstance(u, str) or u not in KEY_UNITS
                        ]
                        if unknown:
                            out.append(
                                f"channel '{key}': 'key.units' has unknown unit(s) "
                                f"{unknown}; known: {sorted(KEY_UNITS)}"
                            )
                        elif groups is not None and len(units) != groups:
                            out.append(
                                f"channel '{key}': 'key.units' has {len(units)} entr(ies) "
                                f"but 'key.name' has {groups} capture group(s)"
                            )
                if scale is not None:
                    if not (
                        isinstance(scale, list)
                        and all(isinstance(x, (int, float)) for x in scale)
                    ):
                        out.append(
                            f"channel '{key}': 'key.scale' must be a list of numbers"
                        )
                    elif groups is not None and len(scale) != groups:
                        out.append(
                            f"channel '{key}': 'key.scale' has {len(scale)} entr(ies) "
                            f"but 'key.name' has {groups} capture group(s)"
                        )
                elif units is None and groups is not None and groups > 2:
                    out.append(
                        f"channel '{key}': 'key.name' has {groups} capture groups; add "
                        f"'key.scale' or 'key.units' to combine more than two"
                    )
            if has_file:
                for field_ in ("scale", "units"):
                    given = spec.get(field_)
                    if given is not None and not (
                        isinstance(given, list) and len(given) == 1
                    ):
                        out.append(
                            f"channel '{key}': 'key.{field_}' with 'key.file' takes "
                            f"one entry (the sidecar's unit), e.g. [ns]"
                        )
                if not (storage_dir / str(spec["file"])).is_file():
                    out.append(
                        f"channel '{key}': 'key.file' {spec['file']!r} not found in "
                        f"{storage_dir}"
                    )
        reads_it = isinstance(spec, dict) and spec.get("file") == "timestamps.txt"
        if (storage_dir / "timestamps.txt").is_file() and not reads_it:
            out.append(
                f"channel '{key}': 'key' overrides the timestamps.txt present in "
                f"{storage_dir}, which is ignored"
            )
        if meta.get("timestamps_from") or meta.get("suffix"):
            out.append(
                f"channel '{key}': 'key' cannot be combined with timestamps_from/suffix "
                f"(they would be ignored)"
            )
    if meta.get("suffix") and fmt is not None and not fmt.suffixes:
        with_suffixes = " or ".join(f"'{f.name}'" for f in formats() if f.suffixes)
        out.append(
            f"channel '{key}': 'suffix' selects a suffixed variant of a channel's "
            f"frames, which the '{loader}' format has none of ({with_suffixes} "
            f"has them)"
        )
    if meta.get("latency") is not None:
        try:
            latency_seconds(meta["latency"])
        except ValueError as exc:
            out.append(f"channel '{key}': {exc}")
    order = meta.get("order")
    if order is not None and (
        not isinstance(order, dict)
        or "name" not in order
        or _regex_groups(order["name"]) is None
    ):
        out.append(
            f"channel '{key}': 'order' must be a mapping with a valid 'name' regex"
        )
    if fmt is not None:
        out += fmt.validate(key, meta, storage_dir)
    return out


def _apairo_dir(root_dir: Path) -> Path:
    return root_dir / CONFIG_DIR


def _channels_path(root_dir: Path) -> Path:
    return _apairo_dir(root_dir) / CHANNELS_FILE


def config_exists(root_dir: Path) -> bool:
    return _channels_path(root_dir).exists()


# The fields loading reads, and the YAML type each must have. A wrong type
# (a list where a name is expected) used to surface as a TypeError far away.
_TEXT_FIELDS = (
    "loader",
    "alias",
    "directory",
    "suffix",
    "array_file",
    "timestamps_from",
    "kind",
)
_MAPPING_FIELDS = ("key", "order", "sync")


def _field_type_issues(key: str, meta: dict) -> list[str]:
    """What is wrong with the *types* of a channel entry's fields."""
    issues = []
    for name in _TEXT_FIELDS:
        value = meta.get(name)
        if value is not None and not isinstance(value, str):
            issues.append(f"channel '{key}': '{name}' must be a name, got {value!r}")
    for name in _MAPPING_FIELDS:
        value = meta.get(name)
        if value is not None and not isinstance(value, dict):
            issues.append(f"channel '{key}': '{name}' must be a mapping, got {value!r}")
    value = meta.get("sources")
    if value is not None and not (
        isinstance(value, list) and all(isinstance(v, str) for v in value)
    ):
        issues.append(
            f"channel '{key}': 'sources' must be a list of names, got {value!r}"
        )
    return issues


class ConfigError(ValueError):
    """A sidecar file (``channels.yaml``) that cannot be used as it is written:
    not YAML, or not the mapping of channel entries the schema describes."""


def _parse_yaml(path: Path):
    """The YAML of a sidecar file, or a :class:`ConfigError` naming the file and,
    when the parser knows it, the line."""
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f", line {mark.line + 1}" if mark is not None else ""
        raise ConfigError(
            f"{path} is not valid YAML{where}: {getattr(exc, 'problem', exc)}."
        ) from None
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path} is not readable as text: {exc}.") from None


def _name_issues(channels: dict) -> list[str]:
    """Channel names YAML did not read as strings (``0:``, ``on:``)."""
    return [
        f"channel name {name!r} is not a string; quote it"
        for name in channels
        if not isinstance(name, str)
    ]


def _load_config(root_dir: Path) -> dict:
    """``.apairo/channels.yaml`` as written, for :func:`verify_config`, which
    reports each problem itself. An empty file reads as ``{}``."""
    path = _channels_path(root_dir)
    data = _parse_yaml(path)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"{path} must be a mapping (version, channels), not a "
            f"{type(data).__name__}."
        )
    return data


def read_config(root_dir: Path) -> dict:
    """Read ``.apairo/channels.yaml``. An empty or whitespace-only file (a
    truncated write, a stray touch) reads as ``{}`` -- callers get a dict, and
    ``verify_config`` flags the missing ``version``/``channels`` fields.

    Raises:
        ConfigError: The file is not YAML, is not a mapping, or holds a
            ``channels`` field or a channel entry that is not a mapping --
            named, so the line to fix is found. Every caller can then rely on
            ``config["channels"]`` being ``{name: {field: value}}``.
    """
    config = _load_config(root_dir)
    path = _channels_path(root_dir)
    channels = config.get("channels", {})
    if not isinstance(channels, dict):
        raise ConfigError(
            f"{path}: 'channels' must be a mapping of channel names to their "
            f"entries, not a {type(channels).__name__}."
        )
    if wrong := _name_issues(channels):
        raise ConfigError(f"{path}: {'; '.join(wrong)}.")
    for name, entry in channels.items():
        if not isinstance(entry, dict):
            raise ConfigError(
                f"{path}: channel '{name}' must be a mapping of fields (for "
                f"example {{loader: npys}}), not {entry!r}."
            )
        wrong = _field_type_issues(name, entry)
        if wrong:
            raise ConfigError(f"{path}: {'; '.join(wrong)}.")
    return config


def _write_yaml(path: Path, data: dict) -> None:
    """Write *data* to *path* atomically: a reader, or a crash, sees the old
    file or the new one, never a truncated one. Written beside the target (the
    same filesystem), flushed, then renamed over it."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


_LOCK_FILE = ".lock"
_LOCK_STALE_S = 60.0


@contextlib.contextmanager
def config_lock(root_dir: str | Path, timeout: float = 30.0):
    """Hold ``<root>/.apairo/.lock`` while a sidecar file is read, changed and
    written back, so two processes registering channels in the same sequence
    (two preprocessors run in parallel) do not lose each other's entry.

    The lock is a file created exclusively, which works the same on every
    platform and on network filesystems. One left by a killed process is
    taken over once it is older than a minute. Reentrant within a thread is
    not needed: the functions that take it do not call each other.

    Raises:
        TimeoutError: If the lock is still held after *timeout* seconds.
    """
    d = _apairo_dir(Path(root_dir))
    d.mkdir(exist_ok=True)
    lock = d / _LOCK_FILE
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                stale = time.time() - lock.stat().st_mtime > _LOCK_STALE_S
            except FileNotFoundError:
                continue  # released meanwhile
            if stale:
                with contextlib.suppress(FileNotFoundError):
                    lock.unlink()
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"{lock} is held by another process (waited {timeout:.0f} s). "
                    f"If no apairo process is running, delete it."
                ) from None
            time.sleep(0.02)
    try:
        yield
    finally:
        os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            lock.unlink()


def _locked(fn):
    """Run *fn* (whose first argument is the root directory) under
    :func:`config_lock`: its read-change-write of a sidecar file is one step."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with config_lock(args[0] if args else kwargs["root_dir"]):
            return fn(*args, **kwargs)

    return wrapper


def write_config(root_dir: Path, config: dict) -> None:
    d = _apairo_dir(root_dir)
    d.mkdir(exist_ok=True)
    _write_yaml(d / CHANNELS_FILE, config)


def declaration_path(root_dir: str | Path) -> Path:
    """``<root>/apairo.yaml`` -- the human-owned declaration of *root_dir*."""
    return Path(root_dir) / DECLARATION_FILE


def declaration_exists(root_dir: str | Path) -> bool:
    return declaration_path(root_dir).is_file()


def inherited_declaration(seq_dir: str | Path) -> Path | None:
    """The parent directory's declaration, if any.

    A dataset root's ``apairo.yaml`` applies to every sequence; a sequence
    opened *standalone* inherits it through this one-level upward look (like a
    tool finding its manifest in the directory above), so
    ``RawDataset(root/"seq")`` reads the same contract as ``RawDataset(root)``.
    """
    parent = Path(seq_dir).resolve().parent
    return declaration_path(parent) if declaration_exists(parent) else None


def read_declaration(path: str | Path) -> dict[str, dict]:
    """Read a declaration file and return its ``channels`` mapping.

    A declaration (``<seq>/apairo.yaml``, or any file passed as ``declare=``)
    is the *human* half of the channel metadata: how to read a directory --
    loaders, aliases, ``key``/``order`` specs, ``fields`` contracts. It shares
    the ``channels.yaml`` version-1 schema, minus machine provenance: apairo
    reads it and **never writes it**, so ``init --overwrite`` and
    ``run_preprocess`` cannot destroy it.

    Hard rules (raise :class:`ValueError` -- a declaration is hand-written, so
    it fails loud):

    * ``kind: preprocess`` is refused -- provenance belongs to ``.apairo``;
    * ``sources`` / ``recipe`` / ``frame_order`` / ``sync`` are refused for the
      same reason.

    A declaration with no ``channels`` key and nothing unknown beside it (a bare
    ``version: 1``) declares nothing (``{}``); it still marks its directory as a
    sequence. With another key (``channel:``, or a channel written at the top
    level) it is refused: the author meant to declare something.

    Unknown fields follow the schema's tolerant policy (ignored at load;
    surfaced by :func:`verify_declaration` / ``apairo status``).
    """
    path = Path(path)
    data = _parse_yaml(path)
    if isinstance(data, dict) and "channels" not in data:
        stray = [str(k) for k in data if k not in _DECLARATION_TOP_FIELDS]
        if stray:
            raise ValueError(
                f"Declaration '{path}' has no 'channels' mapping, but {_quoted(stray)} "
                f"at its top level, which would be ignored: channels are declared "
                f"under 'channels:'."
            )
        data = {**data, "channels": {}}  # `version: 1` alone: a declaration of nothing
    if not isinstance(data, dict) or not isinstance(data.get("channels"), dict):
        raise ValueError(
            f"Declaration '{path}' must be a mapping with a 'channels' mapping "
            f"(the channels.yaml shape)."
        )
    if wrong := _name_issues(data["channels"]):
        raise ConfigError(f"Declaration '{path}': {'; '.join(wrong)}.")
    for key, meta in data["channels"].items():
        if not isinstance(meta, dict):
            raise ValueError(f"Declaration '{path}': channel '{key}' is not a mapping.")
        wrong = _field_type_issues(key, meta)
        if wrong:
            raise ValueError(f"Declaration '{path}': {'; '.join(wrong)}.")
        if meta.get("kind") not in (None, "raw"):
            raise ValueError(
                f"Declaration '{path}': channel '{key}' declares kind "
                f"'{meta['kind']}'. A declaration describes how to read raw "
                f"data; preprocess provenance is recorded by run_preprocess in "
                f".apairo/channels.yaml."
            )
        refused = sorted(_DECLARATION_REFUSED & set(meta))
        if refused:
            raise ValueError(
                f"Declaration '{path}': channel '{key}' carries machine "
                f"provenance field(s) {refused} -- those are written by apairo "
                f"into .apairo/channels.yaml, not declared."
            )
    return data["channels"]


def merge_declared_channels(
    channels: dict[str, dict], declared: dict[str, dict]
) -> dict[str, dict]:
    """Overlay *declared* onto *channels*, per channel and per field.

    A declared channel unknown to *channels* is added (it must then name its
    ``loader`` -- nothing else supplies one); a known one keeps every field the
    declaration does not set, so a declaration can add a ``key`` or ``fields``
    contract without repeating the loader the registry already knows.
    """
    merged = {k: dict(v) for k, v in channels.items()}
    for key, meta in declared.items():
        if key not in merged and "loader" not in meta:
            raise ValueError(
                f"Declared channel '{key}' is not in the channel registry and "
                f"names no 'loader' -- a declaration-only channel must declare "
                f"one."
            )
        entry = merged.setdefault(key, {"kind": "raw"})
        entry.update(meta)
    return merged


def read_manifest(root_dir: str | Path) -> dict:
    """Read ``<root>/.apairo/dataset.yaml`` (the root manifest) if present, else ``{}``.

    The manifest records dataset-root identity -- which dataset ``class`` produced
    the layout, an optional ``name``, and (for the generic root) sequence order --
    as opposed to ``channels.yaml`` which is the per-directory channel registry.
    """
    path = _apairo_dir(Path(root_dir)) / DATASET_FILE
    if not path.exists():
        return {}
    data = _parse_yaml(path) or {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"{path} must be a mapping (class, name, sequences), not a "
            f"{type(data).__name__}."
        )
    return data


def write_manifest(root_dir: str | Path, manifest: dict) -> Path:
    """Write ``<root>/.apairo/dataset.yaml`` (the root manifest). Returns its path.

    Stamps the schema ``version`` (``1``) if the caller did not set one, so the
    manifest carries the same version contract as ``channels.yaml`` and
    ``calibration.yaml``."""
    d = _apairo_dir(Path(root_dir))
    d.mkdir(exist_ok=True)
    path = d / DATASET_FILE
    payload = {"version": SCHEMA_VERSION, **manifest}
    _write_yaml(path, payload)
    return path


@_locked
def register_channel(
    root_dir: str | Path,
    key: str,
    loader: str,
    *,
    timestamps_from: str | None = None,
    sources: list[str] | None = None,
    frame: str | None = None,
    recipe: str | None = None,
    frame_order: int | None = None,
    sync: dict | None = None,
) -> None:
    """Register a preprocessed channel in ``root_dir/.apairo/channels.yaml``.

    This is the low-level standalone function.  Most users will prefer the
    classmethod :meth:`ConfigurableDataset.register_channel` so that the call
    site names the dataset type explicitly.

    Existing channels (raw or preprocessed) are preserved -- only ``key`` is
    updated, and keeps the ``alias``, ``latency`` and ``frame`` it had.

    Args:
        root_dir: Dataset root directory.
        key: Channel name -- must match its subdirectory name.
        loader: Data format: ``"npy"``, ``"npys"``, ``"bin"``, or ``"img"``.
        timestamps_from: Source channel whose timestamps this channel shares
            (provenance only -- the channel always has its own ``timestamps.txt``).
        sources: Provenance -- raw channels this channel was derived from.
        frame: Coordinate frame the channel's data is expressed in (descriptive
            metadata only; apairo does not apply transforms).
        recipe: Content hash of the producing preprocessor's declared config, so
            a later ``run_preprocess(..., reuse=True)`` can tell an identical
            recipe (skip) from a changed one (regenerate). Provenance only.
        frame_order: Version of the frame-order rule its rows follow
            (:data:`apairo.core.naming.FRAME_ORDER`), written by
            ``run_preprocess``. Without it, loading warns when the source's
            order has changed since.
        sync: The synchronization the channel was computed through
            (``run_preprocess(..., sync=...)``): reference, method, tolerance,
            and a fingerprint of each channel. Provenance only.
    """
    root_dir = Path(root_dir)
    # Read existing config to preserve all other channels (raw + preprocessed).
    config: dict = (
        read_config(root_dir)
        if config_exists(root_dir)
        else {"version": 1, "channels": {}}
    )

    entry: dict = {"kind": "preprocess", "loader": loader}
    # What the user said of the channel holds for its recomputed data too.
    previous = config["channels"].get(key) or {}
    entry |= {f: previous[f] for f in ("alias", "latency", "frame") if f in previous}
    if timestamps_from is not None:
        entry["timestamps_from"] = timestamps_from
    if sources:
        entry["sources"] = list(sources)
    if frame is not None:
        entry["frame"] = frame
    if recipe is not None:
        entry["recipe"] = recipe
    if frame_order is not None:
        entry["frame_order"] = frame_order
    if sync is not None:
        entry["sync"] = sync

    config["channels"][key] = entry
    write_config(root_dir, config)


@_locked
def register_raw_channel(
    root_dir: str | Path,
    key: str,
    loader: str,
    *,
    frame: str | None = None,
    transform: dict | None = None,
    alias: str | None = None,
    directory: str | None = None,
    suffix: str | None = None,
    array_file: str | None = None,
    fields: list[str] | None = None,
) -> None:
    """Declare a raw channel in ``root_dir/.apairo/channels.yaml``.

    Use this to record the raw modalities of datasets (e.g. generic KITTI)
    whose channel layout is not defined by a built-in profile, so the dataset
    can be reconstructed without passing ``keys`` and ``dataset_profile``
    every time.

    Existing channels are preserved -- only ``key`` is updated.

    Args:
        root_dir: Dataset root directory (or sequence directory).
        key: Channel name -- must match its subdirectory name.
        loader: Data format: ``"npy"``, ``"npys"``, ``"bin"``, ``"img"``,
            ``"zarr"``, or ``"pcd"``.
        frame: Coordinate frame the channel's data is expressed in (descriptive
            metadata only; apairo does not apply transforms).
        transform: For a channel that *is* a coordinate transform (a pose
            stream), the edge it provides, e.g.
            ``{"parent": "odom", "child": "base_link"}`` (optionally
            ``"static": True``, ``"format": "t_xyz_q_xyzw"``). Descriptive only.
        alias: Public name the channel is exposed under when loaded (e.g. expose
            the on-disk ``ouster_points`` directory as ``lidar``). The directory
            name stays the storage key; the alias is what ``keys=[...]`` and
            ``sample.data`` use. Raises ValueError if it collides with another
            channel's name or alias (same guard as :func:`set_alias`).
        directory: On-disk subdirectory this channel's files actually live in,
            when different from *key* -- used for a suffixed sub-channel that
            shares another channel's directory (e.g. ``velodyne_0_intensity``
            reading ``000000_intensity.npy`` out of ``velodyne_0/``). Defaults
            to *key* itself.
        suffix: When set, only frame files named ``<frame_stem>_<suffix>.npy``
            inside *directory* are loaded for this channel (see
            :func:`apairo.core.naming.suffixed_frame_files`). Pairs with
            *directory*; only meaningful for the ``"npys"`` loader.
        array_file: The exact stacked ``.npy`` file this channel loads within its
            directory, when the directory colocates more than one (e.g. read
            ``valid_mask.npy`` from a ``gicp_poses/`` that also holds
            ``poses.npy``). The whole-array analogue of *suffix*; pairs with
            *directory* to share another channel's directory, and only meaningful
            for the ``"npy"`` loader. Without it, ``npy`` loads the sole ``.npy``
            in the directory.
        fields: The field contract of a ``"pcd"`` channel, e.g.
            ``["x", "y", "z", "intensity"]``. A PCD header is self-describing, so
            two frames may declare different fields; naming them here selects
            those columns in that order and makes the channel's width a declared
            property rather than a per-file accident. A frame missing one raises
            at load time. Only meaningful for the ``"pcd"`` loader; without it
            every field the file declares is returned, in header order.
    """
    root_dir = Path(root_dir)
    config: dict = (
        read_config(root_dir)
        if config_exists(root_dir)
        else {"version": 1, "channels": {}}
    )

    entry: dict = {"kind": "raw", "loader": loader}
    if frame is not None:
        entry["frame"] = frame
    if transform is not None:
        entry["transform"] = transform
    if alias is not None:
        clash = _alias_conflict(config["channels"], key, alias)
        if clash:
            raise ValueError(f"Cannot register '{key}' with alias '{alias}': {clash}.")
        entry["alias"] = alias
    if directory is not None:
        entry["directory"] = directory
    if suffix is not None:
        entry["suffix"] = suffix
    if array_file is not None:
        entry["array_file"] = array_file
    if fields is not None:
        entry["fields"] = list(fields)
    config["channels"][key] = entry
    write_config(root_dir, config)


@_locked
def set_alias(
    root_dir: str | Path, channel: str, alias: str | None, *, force: bool = False
) -> list[str]:
    """Set (or clear) the public alias of a raw channel in ``channels.yaml``.

    An alias is the name the channel is exposed under at load time: the on-disk
    directory keeps its real name, but ``Dataset(root, keys=[alias])`` loads it
    and ``sample.data[alias]`` returns it. Honoured by both
    :class:`~apairo.dataset.raw.RawDataset` and
    :class:`~apairo.core.profiled_dataset.ProfiledDataset`, so channel names can
    be unified across heterogeneous datasets in one pipeline -- naming lives in
    ``.apairo``, not in the call site.

    Args:
        root_dir: Sequence directory holding ``.apairo/channels.yaml``.
        channel: The channel's on-disk directory name. Must already be declared.
        alias: Public name to expose it under; ``None`` clears any alias.
        force: Reassign *alias* even if another channel already holds it -- the
            previous holder is left **unaliased** (reverts to its directory
            name). Has no effect on a clash with a real directory *name*, which
            can never be reassigned.

    Returns:
        The channels whose alias was cleared to make room (empty unless
        ``force`` displaced a previous holder).

    Raises:
        FileNotFoundError: if no ``channels.yaml`` exists at *root_dir*.
        KeyError: if *channel* is not declared in the config.
        ValueError: if *alias* would collide with another channel's directory
            name (never reassignable), or with another channel's alias and
            ``force`` is not set. Clear the conflicting alias first, pass
            ``force=True``, or pick another name.
    """
    root_dir = Path(root_dir)
    if not config_exists(root_dir):
        raise FileNotFoundError(
            f"No {CONFIG_DIR}/{CHANNELS_FILE} in '{root_dir}'. Run `apairo init` first."
        )
    config = read_config(root_dir)
    channels = config.get("channels", {})
    if channel not in channels:
        raise KeyError(
            f"Channel '{channel}' is not declared in '{root_dir}'. "
            f"Available: {sorted(channels)}."
        )
    displaced: list[str] = []
    if alias:
        clash = _alias_conflict(channels, channel, alias, force=force)
        if clash:
            raise ValueError(f"Cannot alias '{channel}' as '{alias}': {clash}.")
        if force:
            displaced = _alias_holders(channels, channel, alias)
            for other in displaced:
                channels[other].pop("alias", None)
        channels[channel]["alias"] = alias
    else:
        channels[channel].pop("alias", None)
    write_config(root_dir, config)
    return displaced


@_locked
def remove_channel(
    root_dir: str | Path,
    channel: str,
    *,
    data: bool = False,
    deleted: list[Path] | None = None,
    tombstone: bool = False,
) -> dict:
    """Remove a channel's declaration from ``root_dir/.apairo/channels.yaml``.

    The inverse of :func:`register_channel` / :func:`register_raw_channel`: drops
    the channel so the dataset stops loading it. By default the on-disk files are
    left untouched, so the removal is reversible (re-run ``init`` or re-register
    the channel); pass ``data=True`` to also delete the channel's directory from
    disk -- destructive and irreversible.

    This is the low-level standalone function. Most users will prefer the
    classmethod :meth:`ConfigurableDataset.remove_channel`, or the CLI
    (``apairo channel remove``), which warns before dropping a *raw* (source)
    channel and before deleting data.

    Args:
        root_dir: Dataset root (or sequence) directory.
        channel: The channel's declared name (its on-disk directory name).
        data: Also delete the channel's directory (``root_dir/channel``) from
            disk. The raw/preprocessed files are gone for good. Note this deletes
            only ``root_dir/channel``; a *profiled* dataset stores data per
            sequence, so use :meth:`ProfiledDataset.remove_channel` (which
            cascades across sequences) rather than this primitive there. A
            channel stored in a directory of its own name elsewhere (a table of
            a shared folder, ``directory: .`` with an ``array_file``) loses that
            file only, never the folder.
        deleted: When given, the paths actually deleted are appended to it, so
            a caller can tell a purge that removed nothing.
        tombstone: Also note the channel under ``removed`` in the file, for a
            dataset whose profile would otherwise load it again by default.
            Registering it, or ``init``, brings it back.

    Returns:
        The removed channel's metadata entry -- so a caller can tell whether it
        was ``raw`` or ``preprocess`` (or restore it).

    Raises:
        FileNotFoundError: if no ``channels.yaml`` exists at *root_dir*.
        KeyError: if *channel* is not declared in the config.
    """
    root_dir = Path(root_dir)
    if not config_exists(root_dir):
        raise FileNotFoundError(
            f"No {CONFIG_DIR}/{CHANNELS_FILE} in '{root_dir}'. Run `apairo init` first."
        )
    config = read_config(root_dir)
    channels = config.get("channels", {})
    if channel not in channels:
        raise KeyError(
            f"Channel '{channel}' is not declared in '{root_dir}'. "
            f"Available: {sorted(channels)}."
        )
    entry = channels[channel]
    directory = entry.get("directory") if isinstance(entry, dict) else None
    suffix = entry.get("suffix") if isinstance(entry, dict) else None
    if data:
        # The names come from channels.yaml, which may have been downloaded
        # with the dataset: nothing is deleted outside the dataset's own tree.
        # Checked before the entry is dropped, so a refusal changes nothing.
        target = _inside(
            root_dir,
            str(directory) if directory and suffix else channel,
            label=f"channel '{channel}'",
        )
        if suffix:
            safe_config_name(str(suffix), label=f"channel '{channel}' suffix")
            if "/" in str(suffix) or "\\" in str(suffix):
                raise ValueError(
                    f"channel '{channel}': suffix {suffix!r} is not a plain name."
                )
        if (root_dir / channel).is_symlink() and (directory or channel) == channel:
            raise ValueError(
                f"Cannot delete the data of '{channel}': {root_dir / channel} is a "
                f"symbolic link to {target}, which may be read elsewhere. Drop "
                f"'{channel}' without --purge, then remove the link, or the data, "
                f"yourself."
            )
        own_file = None
        if directory and not suffix and directory != channel:
            array_file = entry.get("array_file")
            if array_file:
                own_file = _inside(
                    root_dir,
                    str(Path(str(directory)) / str(array_file)),
                    label=f"channel '{channel}' array_file",
                )
        sharing = channels_sharing(channels, channel, root_dir)
        if sharing:
            raise ValueError(
                f"Cannot delete the data of '{channel}': its files are also "
                f"the storage of {', '.join(sharing)}. Remove "
                f"{'that channel' if len(sharing) == 1 else 'those channels'} "
                f"first (`apairo channel remove <name> --purge`), or drop "
                f"'{channel}' without --purge to keep the files."
            )
    channels.pop(channel)
    if tombstone:
        config["removed"] = sorted({*config.get("removed", []), channel})
    write_config(root_dir, config)
    if data:
        import shutil

        if directory and not suffix and directory != channel:
            # Not the channel's own folder: it may hold other channels. Only the
            # stacked file the channel names is its own.
            if own_file is not None and own_file.is_file():
                own_file.unlink()
                if deleted is not None:
                    deleted.append(own_file)
        elif directory and suffix:
            # A suffixed sub-channel shares its directory with another channel
            # (e.g. velodyne_0_intensity <- velodyne_0/*_intensity.npy) -- only
            # the files the loader attributes to it are removed (not a sibling
            # whose suffix merely ends the same way), never the directory.
            if target.is_dir():
                from apairo.core.naming import frame_stem_is_valid

                tail = f"_{suffix}"
                for f in target.iterdir():
                    # <frame stem>_<suffix>: a frame stem holds no '_', so a
                    # sibling variant (raw_intensity) is not this channel's.
                    if (
                        f.is_file()
                        and f.stem.endswith(tail)
                        and frame_stem_is_valid(f.stem[: -len(tail)])
                    ):
                        f.unlink()
                        if deleted is not None:
                            deleted.append(f)
        elif target.is_dir() and target != root_dir.resolve():
            shutil.rmtree(target)
            if deleted is not None:
                deleted.append(target)
    return entry


def _synchronized_channels(meta: dict) -> dict:
    """The channels a channel's ``sync`` provenance names, ``{}`` without one."""
    sync = meta.get("sync")
    sources = sync.get("sources") if isinstance(sync, dict) else None
    return sources if isinstance(sources, dict) else {}


def channel_dependents(channels: dict, channel: str) -> list[str]:
    """Channels that reference *channel* -- borrowing its clock
    (``timestamps_from``), naming it as a derivation ``source``, computed
    through a synchronization it took part in (``sync``), or storing its
    suffixed files in its directory.

    Removing *channel* leaves these dangling (``verify_config`` would flag them),
    so callers can warn first. Takes the ``channels`` mapping (not a path) so a
    root-aware caller can reuse a single read."""
    own = channels.get(channel)
    own = own if isinstance(own, dict) else {}
    own_dir = own.get("directory") or channel
    out = []
    for name, meta in channels.items():
        if name == channel or not isinstance(meta, dict):
            continue
        # A suffixed sub-channel lives in its base channel's directory: purging
        # the base would take its files too.
        shares = (
            not own.get("suffix")
            and meta.get("suffix")
            and meta.get("directory") == own_dir
        )
        if (
            meta.get("timestamps_from") == channel
            or channel in (meta.get("sources") or [])
            or channel in _synchronized_channels(meta)
            or shares
        ):
            out.append(name)
    return out


def _alias_holders(channels: dict, channel: str, alias: str) -> list[str]:
    """Other channels currently exposing *alias* as their public name."""
    return [
        other
        for other, meta in channels.items()
        if other != channel and meta.get("alias") == alias
    ]


def _alias_conflict(
    channels: dict, channel: str, alias: str, force: bool = False
) -> str | None:
    """Reason aliasing *channel* as *alias* would clash within *channels*, or None.

    A public name must be unique: it cannot shadow another channel's on-disk
    directory name, nor duplicate another channel's alias -- otherwise two
    channels would claim the same loaded key and the dataset fails to build.
    With *force*, an alias-vs-alias clash is allowed (the holder is displaced);
    a clash with a directory *name* is never reassignable."""
    if alias in channels and alias != channel:
        return f"'{alias}' is already a channel directory name (cannot be reassigned)"
    if not force and _alias_holders(channels, channel, alias):
        holder = _alias_holders(channels, channel, alias)[0]
        return f"'{alias}' is already the alias of '{holder}' (pass force to reassign)"
    return None


def alias_conflict(
    root_dir: str | Path, channel: str, alias: str | None, force: bool = False
) -> str | None:
    """Message if aliasing *channel* as *alias* would clash in *root_dir*, else None.

    Read-only counterpart to :func:`set_alias`'s guard -- lets a caller validate
    across several sequences before writing any of them. With *force*, only an
    unreassignable directory-name clash is reported."""
    if not alias:
        return None
    root_dir = Path(root_dir)
    channels = (
        read_config(root_dir).get("channels", {}) if config_exists(root_dir) else {}
    )
    return _alias_conflict(channels, channel, alias, force=force)


def _invert_rigid(T: np.ndarray) -> np.ndarray:
    """Exact inverse of a 4x4 rigid transform (transpose R, re-rotate t)."""
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


@dataclass(frozen=True, eq=False)
class CameraIntrinsics:
    """A camera's intrinsic parameters, mirroring ROS ``CameraInfo``.

    apairo **stores and exposes** intrinsics (static rig config, like the
    extrinsics); *applying* them -- projection, undistortion -- depends on the
    distortion model and stays in ``apairo_transform``, the same split as
    :meth:`Calibration.get_tf` vs ``ApplyMatrix``.

    Attributes:
        K: ``(3, 3)`` float64 camera matrix.
        distortion: ``(N,)`` float64 distortion coefficients (``D``); empty for
            an already-rectified image.
        model: Distortion model (``distortion_model``), e.g. ``"plumb_bob"``.
        width: Image width in pixels, if recorded.
        height: Image height in pixels, if recorded.
        R: ``(3, 3)`` rectification matrix, for stereo-rectified rigs.
        P: ``(3, 4)`` projection matrix, for stereo-rectified rigs.
    """

    K: np.ndarray
    distortion: np.ndarray = field(default_factory=lambda: np.empty(0))
    model: str = "plumb_bob"
    width: int | None = None
    height: int | None = None
    R: np.ndarray | None = None
    P: np.ndarray | None = None


class Calibration(dict):
    """A dataset's static rig configuration: extrinsics, plus camera intrinsics.

    A plain ``dict`` of extrinsics ``{"<parent>_to_<child>": (4,4) float64}``
    (``cal["lidar_to_base"]`` and iteration work) that can also *resolve* the
    transform between any two connected frames -- the one canonical operation a
    static-transform graph supports. It resolves; applying the matrix to data is
    the caller's job (e.g. ``apairo_transform.ApplyMatrix``), since that depends
    on what the data is (points, poses, normals...).

    Each edge ``"<parent>_to_<child>"`` is ``T_parent_from_child`` (ROS ``/tf``):
    it maps a point in *child* coordinates into *parent*.

    Camera intrinsics live on :attr:`cameras` -- ``{frame:
    :class:`CameraIntrinsics`}``, keyed by the camera's coordinate frame (the
    ``frame_id`` of its ``CameraInfo``; channels point to it via their
    ``frame`` field in ``channels.yaml``). Resolve one with
    :meth:`get_intrinsics`.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cameras: dict[str, CameraIntrinsics] = {}

    def get_intrinsics(self, camera: str) -> CameraIntrinsics:
        """The :class:`CameraIntrinsics` recorded for *camera* (a frame name).

        Raises:
            KeyError: if no intrinsics are recorded for *camera* (the message
                lists the cameras that are).
        """
        try:
            return self.cameras[camera]
        except KeyError:
            raise KeyError(
                f"No intrinsics recorded for camera {camera!r}. "
                f"Available: {sorted(self.cameras)}"
            ) from None

    def get_tf(self, source: str, target: str) -> np.ndarray:
        """``T_target_from_source`` -- ``p_target = get_tf(source, target) @ p_source``.

        Walks the undirected transform tree (composing edges and their rigid
        inverses); identity when ``source == target``.

        Raises:
            KeyError: if no path connects them (the message lists the frames
                reachable from *source*).
            ValueError: if a key is not ``"<parent>_to_<child>"``.
        """
        if source == target:
            return np.eye(4)
        adj: dict[str, list[tuple[str, np.ndarray]]] = {}
        for key, matrix in self.items():
            parent, sep, child = key.partition("_to_")
            if not sep:
                raise ValueError(
                    f"Calibration key {key!r} is not '<parent>_to_<child>'."
                )
            T = np.asarray(matrix, dtype=np.float64)
            adj.setdefault(child, []).append((parent, T))
            adj.setdefault(parent, []).append((child, _invert_rigid(T)))
        seen = {source}
        queue: deque[tuple[str, np.ndarray]] = deque([(source, np.eye(4))])
        while queue:
            frame, T_frame_from_source = queue.popleft()
            if frame == target:
                return T_frame_from_source
            for nxt, T_nxt_from_frame in adj.get(frame, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, T_nxt_from_frame @ T_frame_from_source))
        raise KeyError(
            f"No static-transform path from {source!r} to {target!r}. "
            f"Reachable from {source!r}: {sorted(seen)}"
        )


def read_calibration(root_dir: str | Path) -> Calibration:
    """Static extrinsics from ``root_dir/.apairo/calibration.yaml`` as a
    :class:`Calibration` (empty if absent)."""
    path = Path(root_dir) / CONFIG_DIR / CALIBRATION_FILE
    out = Calibration()
    if not path.exists():
        return out
    data = _parse_yaml(path) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must be a mapping, not a {type(data).__name__}.")
    # A malformed entry is skipped, here and below: verify_calibration
    # (`apairo check`) reports it, and the rest of the rig stays usable.
    transforms = data.get("transforms")
    named: dict[str, str] = {}  # edge -> the entry that gave it
    for key, entry in (transforms if isinstance(transforms, dict) else {}).items():
        if isinstance(entry, dict) and "matrix" not in entry:
            continue
        matrix = entry["matrix"] if isinstance(entry, dict) else entry
        if _is_4x4(matrix):
            # The entry's own parent/child fields name the edge; the key only
            # does for a bare matrix or an entry without them.
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("parent"), str)
                and isinstance(entry.get("child"), str)
            ):
                edge = f"{entry['parent']}_to_{entry['child']}"
            else:
                edge = str(key)
            if edge in named:
                warnings.warn(
                    f"{path}: entries '{named[edge]}' and '{key}' both give edge "
                    f"'{edge}'; '{key}' is used. Keep one entry per parent/child.",
                    stacklevel=2,
                )
            named[edge] = str(key)
            out[edge] = np.asarray(matrix, dtype=np.float64)
    cameras = data.get("cameras")
    for name, entry in (cameras if isinstance(cameras, dict) else {}).items():
        if not isinstance(entry, dict) or not _is_shape(entry.get("K"), (3, 3)):
            continue
        if any(
            entry.get(f) is not None and not _is_shape(entry[f], shape)
            for f, shape in (("D", (-1,)), ("R", (3, 3)), ("P", (3, 4)))
        ):
            continue
        out.cameras[name] = CameraIntrinsics(
            K=np.asarray(entry["K"], dtype=np.float64),
            distortion=np.asarray(entry.get("D") or [], dtype=np.float64),
            model=entry.get("distortion_model", "plumb_bob"),
            width=entry.get("width"),
            height=entry.get("height"),
            R=None
            if entry.get("R") is None
            else np.asarray(entry["R"], dtype=np.float64),
            P=None
            if entry.get("P") is None
            else np.asarray(entry["P"], dtype=np.float64),
        )
    return out


@_locked
def register_static_transform(
    root_dir: str | Path,
    parent: str,
    child: str,
    matrix,
) -> None:
    """Record a static transform (extrinsic) in ``.apairo/calibration.yaml``.

    A static transform is time-independent, so it belongs in calibration -- not
    in a per-frame channel. Existing entries are preserved.

    Args:
        root_dir: Dataset root (or sequence) directory.
        parent: Parent frame.
        child: Child frame.
        matrix: 4x4 homogeneous transform (array-like).
    """
    root_dir = Path(root_dir)
    path = root_dir / CONFIG_DIR / CALIBRATION_FILE
    data: dict = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    transforms = data.get("transforms") or {}
    transforms[f"{parent}_to_{child}"] = {
        "parent": parent,
        "child": child,
        "matrix": np.asarray(matrix, dtype=float).tolist(),
    }
    data.update(version=1, transforms=transforms)
    (root_dir / CONFIG_DIR).mkdir(exist_ok=True)
    _write_yaml(path, data)


@_locked
def register_intrinsics(
    root_dir: str | Path,
    camera: str,
    *,
    K,
    distortion=None,
    model: str = "plumb_bob",
    width: int | None = None,
    height: int | None = None,
    R=None,
    P=None,
) -> None:
    """Record a camera's intrinsics in ``.apairo/calibration.yaml``.

    Intrinsics are static rig configuration, like the extrinsics -- one entry
    per physical camera, keyed by its coordinate frame (the ``frame_id`` of its
    ``CameraInfo``; image channels point to it via their ``frame`` field in
    ``channels.yaml``). Field names on disk mirror ``CameraInfo`` (``K``,
    ``D``, ``distortion_model``, ``width``, ``height``, ``R``, ``P``), so an
    extractor can write them near-verbatim. Existing entries are preserved.

    Args:
        root_dir: Dataset root (or sequence) directory.
        camera: The camera's frame name.
        K: 3x3 camera matrix (array-like).
        distortion: Distortion coefficients (``D``); omit for a rectified image.
        model: Distortion model, e.g. ``"plumb_bob"``.
        width: Image width in pixels.
        height: Image height in pixels.
        R: 3x3 rectification matrix (stereo-rectified rigs).
        P: 3x4 projection matrix (stereo-rectified rigs).
    """
    root_dir = Path(root_dir)
    path = root_dir / CONFIG_DIR / CALIBRATION_FILE
    data: dict = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    entry: dict = {
        "K": np.asarray(K, dtype=float).tolist(),
        "distortion_model": model,
    }
    if distortion is not None:
        entry["D"] = np.asarray(distortion, dtype=float).tolist()
    if width is not None:
        entry["width"] = int(width)
    if height is not None:
        entry["height"] = int(height)
    if R is not None:
        entry["R"] = np.asarray(R, dtype=float).tolist()
    if P is not None:
        entry["P"] = np.asarray(P, dtype=float).tolist()
    cameras = data.get("cameras") or {}
    cameras[camera] = entry
    data.update(version=1, cameras=cameras)
    (root_dir / CONFIG_DIR).mkdir(exist_ok=True)
    _write_yaml(path, data)


def verify_config(root_dir: str | Path, declared: Iterable[str] = ()) -> list[str]:
    """Check ``.apairo/channels.yaml`` for inconsistencies.

    Returns a list of human-readable issue strings.  An empty list means the
    config is coherent with what is present on disk.

    Checks performed:

    * ``channels.yaml`` exists and is parseable YAML.
    * ``version`` is ``1``.
    * Every channel directory is present on disk.
    * Every ``loader`` value is a known loader type.
    * Every ``timestamps_from`` reference names an existing channel.
    * Every ``sources`` entry names an existing channel.
    * No directory holds the output of an unfinished ``run_preprocess``.
    * A field the schema dropped (``has_timestamps``) is reported once, as
      deprecated, rather than as an unknown field on every channel.

    Args:
        root_dir: Dataset root (or sequence) directory that contains
            ``.apairo/channels.yaml``.
        declared: Channel names the registry does not list but loading
            provides (declared in a declaration file); with the aliases of
            the registry, they are valid ``sources`` / ``timestamps_from``.

    Returns:
        List of issue strings.  Empty list -> config is consistent.

    Example::

        issues = verify_config("/data/my_dataset/seq_01")
        if issues:
            for issue in issues:
                print("  -", issue)
    """
    root_dir = Path(root_dir)
    issues: list[str] = []

    if not config_exists(root_dir):
        return [".apairo/channels.yaml does not exist"]

    try:
        config = _load_config(root_dir)
    except Exception as exc:
        return [f"Cannot parse channels.yaml: {exc}"]

    version = config.get("version")
    if version != SCHEMA_VERSION:
        issues.append(f"Unknown version: {version!r} (expected {SCHEMA_VERSION})")
    issues += _unknown(config, _CHANNELS_TOP_FIELDS, "channels.yaml")

    channels = config.get("channels", {})
    if not isinstance(channels, dict):
        issues.append("'channels' field is not a mapping")
        return issues

    for name, why in _DEPRECATED_CHANNEL_FIELDS.items():
        holders = [k for k, m in channels.items() if isinstance(m, dict) and name in m]
        if holders:
            issues.append(
                f"channels.yaml: '{name}' on {len(holders)} channel(s) "
                f"({', '.join(holders)}) is deprecated -- {why}; delete those lines"
            )

    known = set(channels) | set(declared)
    known |= {
        m["alias"]
        for m in channels.values()
        if isinstance(m, dict) and isinstance(m.get("alias"), str)
    }
    for key, meta in channels.items():
        if not isinstance(meta, dict):
            issues.append(f"Channel '{key}': entry is not a mapping")
            continue
        wrong = _field_type_issues(key, meta)
        if wrong:
            # The checks below read these fields: report the types and move on.
            issues += [w[0].upper() + w[1:] for w in wrong]
            continue

        storage_dir = root_dir / str(meta.get("directory", key))
        if not storage_dir.is_dir():
            issues.append(
                f"Channel '{key}': directory not found on disk ({storage_dir})"
            )

        issues += _unknown(
            {k: v for k, v in meta.items() if k not in _DEPRECATED_CHANNEL_FIELDS},
            _channel_fields(),
            f"channel '{key}'",
        )

        kind = meta.get("kind")
        if kind is not None and kind not in _CHANNEL_KINDS:
            issues.append(
                f"Channel '{key}': unknown kind '{kind}' (expected one of "
                f"{sorted(_CHANNEL_KINDS)})"
            )

        loader = meta.get("loader")
        if loader and find_format(loader) is None:
            issues.append(
                f"Channel '{key}': unknown loader '{loader}' (known: "
                f"{', '.join(sorted(format_names()))})"
            )
        issues += _verify_format_fields(key, meta, storage_dir)

        array_file = meta.get("array_file")
        if array_file is not None and _reads(loader, "array_file"):
            if not _array_file_found(storage_dir, str(array_file), loader):
                issues.append(
                    f"Channel '{key}': array_file '{array_file}' not found in "
                    f"{storage_dir}"
                )

        fields = meta.get("fields")
        if fields is not None and _reads(loader, "fields"):
            if not (
                isinstance(fields, list)
                and fields
                and all(isinstance(f, str) for f in fields)
            ):
                issues.append(
                    f"Channel '{key}': 'fields' must be a non-empty list of field "
                    f"names, got {fields!r}"
                )
            elif len(set(fields)) != len(fields):
                issues.append(f"Channel '{key}': 'fields' has duplicate names")

        tf = meta.get("transform")
        if tf is not None:
            if not isinstance(tf, dict):
                issues.append(f"Channel '{key}': 'transform' is not a mapping")
            else:
                for field in ("parent", "child"):
                    if field not in tf:
                        issues.append(
                            f"Channel '{key}': transform is missing '{field}'"
                        )
                issues += _unknown(tf, _TRANSFORM_FIELDS, f"channel '{key}' transform")

        issues += _verify_key_order(key, meta, storage_dir)

        ts_from = meta.get("timestamps_from")
        if ts_from and ts_from not in known:
            issues.append(
                f"Channel '{key}': timestamps_from='{ts_from}' "
                f"is not declared in channels"
            )

        for src in meta.get("sources", []):
            if src not in known:
                issues.append(
                    f"Channel '{key}': source '{src}' is not declared in channels"
                )

    for d in sorted(root_dir.iterdir()):  # registered or not
        if is_incomplete(d):
            issues.append(f"Channel '{d.name}': {incomplete_message(d)}")

    # Aliases must be unique and must not shadow a real channel directory.
    seen_alias: dict[str, str] = {}
    for key, meta in channels.items():
        alias = meta.get("alias") if isinstance(meta, dict) else None
        if not alias or not isinstance(alias, str):
            continue
        if alias in channels and alias != key:  # a self-alias is a harmless no-op
            issues.append(
                f"Channel '{key}': alias '{alias}' collides with an existing channel name"
            )
        if alias in seen_alias:
            issues.append(
                f"Channel '{key}': alias '{alias}' is already used by '{seen_alias[alias]}'"
            )
        seen_alias[alias] = key

    return issues


def verify_declaration(
    path: str | Path, root_dir: str | Path | None = None
) -> list[str]:
    """Check a declaration file against the version-1 schema.

    The declaration is **optional**: an absent file is not an issue (returns
    ``[]``).  Validates ``version``, the ownership rules (``kind: preprocess``,
    ``sources``/``recipe``/``sync`` refused), loaders, ``key``/``order`` specs, and warns
    on unknown fields.  When *root_dir* is given, channel directories are also
    checked on disk.
    """
    path = Path(path)
    if not path.is_file():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception as exc:
        return [f"{path.name}: cannot parse: {exc}"]
    if not isinstance(data, dict):
        return [f"{path.name}: top level is not a mapping"]

    issues: list[str] = []
    version = data.get("version")
    if version is not None and version != SCHEMA_VERSION:
        issues.append(
            f"{path.name}: unknown version {version!r} (expected {SCHEMA_VERSION})"
        )
    issues += _unknown(data, _DECLARATION_TOP_FIELDS, path.name)

    channels = data.get("channels")
    if not isinstance(channels, dict):
        issues.append(f"{path.name}: 'channels' is missing or not a mapping")
        return issues

    registered: dict = {}
    if root_dir is not None and config_exists(Path(root_dir)):
        found = read_config(Path(root_dir)).get("channels", {})
        registered = {k: v for k, v in found.items() if isinstance(v, dict)}
    issues += [f"{path.name}: {i}" for i in _name_issues(channels)]
    for key, meta in channels.items():
        if not isinstance(key, str):
            continue
        if not isinstance(meta, dict):
            issues.append(f"{path.name}: channel '{key}': entry is not a mapping")
            continue
        if meta.get("kind") not in (None, "raw"):
            issues.append(
                f"{path.name}: channel '{key}': kind '{meta['kind']}' is refused "
                f"(a declaration never claims preprocess provenance)"
            )
        for refused in sorted(_DECLARATION_REFUSED & set(meta)):
            issues.append(
                f"{path.name}: channel '{key}': '{refused}' is machine provenance "
                f"(written by apairo into .apairo, not declared)"
            )
        issues += _unknown(meta, _channel_fields(), f"{path.name}: channel '{key}'")
        issues += [
            f"{path.name}: {issue}"
            for issue in _verify_format_fields(key, meta, Path(root_dir or "."))
        ]
        loader = meta.get("loader")
        if loader and find_format(loader) is None:
            issues.append(
                f"{path.name}: channel '{key}': unknown loader '{loader}' (known: "
                f"{', '.join(sorted(format_names()))})"
            )
        # A declaration overlays the registry: a channel it does not relocate
        # keeps the directory channels.yaml gives it (a suffixed sub-channel
        # lives in its base channel's).
        directory = meta.get("directory", registered.get(key, {}).get("directory", key))
        storage_dir = Path(root_dir) / str(directory) if root_dir else Path(".")
        if root_dir is not None and not storage_dir.is_dir():
            issues.append(
                f"{path.name}: channel '{key}': directory not found on disk "
                f"({storage_dir})"
            )
        issues += [
            f"{path.name}: {i}" for i in _verify_key_order(key, meta, storage_dir)
        ]
    return issues


def verify_manifest(root_dir: str | Path) -> list[str]:
    """Check ``.apairo/dataset.yaml`` (the root manifest) against the version-1
    schema.  The manifest is **optional**: an absent file is not an issue
    (returns ``[]``).  Validates ``version`` and warns on unknown fields.
    """
    path = _apairo_dir(Path(root_dir)) / DATASET_FILE
    if not path.exists():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            manifest = yaml.safe_load(f) or {}
    except Exception as exc:
        return [f"Cannot parse dataset.yaml: {exc}"]
    if not isinstance(manifest, dict):
        return ["dataset.yaml: top level is not a mapping"]

    issues: list[str] = []
    version = manifest.get("version")
    if version is not None and version != SCHEMA_VERSION:
        issues.append(
            f"dataset.yaml: unknown version {version!r} (expected {SCHEMA_VERSION})"
        )
    issues += _unknown(manifest, _MANIFEST_FIELDS, "dataset.yaml")

    listed = manifest.get("sequences")
    if listed:
        if not isinstance(listed, list) or not all(isinstance(s, str) for s in listed):
            issues.append(
                f"dataset.yaml: 'sequences' must be a list of directory names, "
                f"got {listed!r} (quote names such as '00000': YAML reads 00000 "
                f"as a number)"
            )
        else:
            from apairo.dataset.raw.dataset import sequence_dirs

            base = Path(root_dir)
            for name in listed:
                if not (base / name).is_dir():
                    issues.append(
                        f"dataset.yaml: sequence '{name}' is listed but is not a "
                        f"directory of the root"
                    )
            issues += [
                f"dataset.yaml: sequence '{d.name}' is on disk but not listed in "
                f"'sequences', so not loaded (run `apairo init` to add it)"
                for d in sequence_dirs(base)[0]
                if d.name not in listed
            ]
    return issues


def verify_calibration(root_dir: str | Path) -> list[str]:
    """Check ``.apairo/calibration.yaml`` against the version-1 schema.

    Calibration is **optional** (many datasets ship already-calibrated data or
    have no extrinsics): an absent file is not an issue (returns ``[]``).  When
    present, validates ``version``, the ``transforms`` mapping, each entry's
    ``parent``/``child``/``matrix`` (a 4x4), and warns on unknown fields.
    """
    path = _apairo_dir(Path(root_dir)) / CALIBRATION_FILE
    if not path.exists():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except Exception as exc:
        return [f"Cannot parse calibration.yaml: {exc}"]
    if not isinstance(data, dict):
        return ["calibration.yaml: top level is not a mapping"]

    issues: list[str] = []
    version = data.get("version")
    if version is not None and version != SCHEMA_VERSION:
        issues.append(
            f"calibration.yaml: unknown version {version!r} (expected {SCHEMA_VERSION})"
        )
    issues += _unknown(data, _CALIBRATION_TOP_FIELDS, "calibration.yaml")

    transforms = data.get("transforms") or {}
    if not isinstance(transforms, dict):
        issues.append("calibration.yaml: 'transforms' is not a mapping")
        return issues

    for name, entry in transforms.items():
        # A bare 4x4 (no parent/child wrapper) is accepted by read_calibration.
        if not isinstance(entry, dict):
            if not _is_4x4(entry):
                issues.append(f"transform '{name}': not a 4x4 matrix")
            elif "_to_" not in str(name):
                issues.append(
                    f"transform '{name}': a bare matrix is named "
                    f"'<parent>_to_<child>' (T_parent_from_child) -- rename it or "
                    f"write it with 'parent'/'child' fields."
                )
            continue
        for required in ("parent", "child", "matrix"):
            if required not in entry:
                issues.append(f"transform '{name}': missing '{required}'")
        if "matrix" in entry and not _is_4x4(entry["matrix"]):
            issues.append(f"transform '{name}': 'matrix' is not 4x4")
        if isinstance(entry.get("parent"), str) and isinstance(entry.get("child"), str):
            edge = f"{entry['parent']}_to_{entry['child']}"
            if name != edge:
                issues.append(
                    f"transform '{name}': named differently from its fields "
                    f"(parent '{entry['parent']}', child '{entry['child']}'); the "
                    f"fields are read, as '{edge}' -- rename the entry to '{edge}'."
                )
        issues += _unknown(entry, _CALIBRATION_TRANSFORM_FIELDS, f"transform '{name}'")

    cameras = data.get("cameras") or {}
    if not isinstance(cameras, dict):
        issues.append("calibration.yaml: 'cameras' is not a mapping")
        return issues
    for name, entry in cameras.items():
        if not isinstance(entry, dict):
            issues.append(f"camera '{name}': entry is not a mapping")
            continue
        if "K" not in entry:
            issues.append(f"camera '{name}': missing 'K'")
        elif not _is_shape(entry["K"], (3, 3)):
            issues.append(f"camera '{name}': 'K' is not 3x3")
        # A null D/R/P (a rectified camera) is valid -- read_calibration treats it
        # as absent, so verify must too (skip the shape check when it is None).
        if entry.get("D") is not None and not _is_shape(entry["D"], (-1,)):
            issues.append(f"camera '{name}': 'D' is not a flat list of numbers")
        if entry.get("R") is not None and not _is_shape(entry["R"], (3, 3)):
            issues.append(f"camera '{name}': 'R' is not 3x3")
        if entry.get("P") is not None and not _is_shape(entry["P"], (3, 4)):
            issues.append(f"camera '{name}': 'P' is not 3x4")
        issues += _unknown(entry, _CALIBRATION_CAMERA_FIELDS, f"camera '{name}'")
    return issues


def _is_4x4(matrix) -> bool:
    return _is_shape(matrix, (4, 4))


def _is_shape(value, shape: tuple[int, ...]) -> bool:
    """True when *value* is numeric with this shape (-1 = any length)."""
    try:
        actual = np.asarray(value, dtype=float).shape
    except Exception:
        return False
    return len(actual) == len(shape) and all(
        e == -1 or a == e for a, e in zip(actual, shape, strict=True)
    )
