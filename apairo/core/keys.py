"""Parse a channel's per-frame alignment key (its *clock*) from the filenames it
already has, or from a named sidecar -- the form-agnostic mechanism shared by the
synchronous (:class:`~apairo.core.profiled_dataset.ProfiledDataset`) and
asynchronous (:class:`~apairo.dataset.async_layout.AsyncLayoutDataset`) families.

Pure: the only I/O is reading a named sidecar for the ``{file: ...}`` form;
nothing is ever written into the dataset tree.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from apairo.core.config import KEY_UNITS, safe_config_name


def to_seconds(value, factor: float):
    """*value* (a number or an array, in units of *factor* seconds) in seconds.

    The one conversion of every form of clock -- a filename, a column, a sidecar,
    an array in a container: one instant must be one float, or two channels no
    longer pair exactly, and ``previous`` takes the row before. For a sub-second
    unit it is a division, ``ns / 1e9``, the value numpy and ROS code writes;
    ``ns * 1e-9`` is often an ulp away. A format plugin with a clock of its own
    should call it too."""
    if isinstance(value, np.ndarray):
        value = value.astype(np.float64)
    if 0 < factor < 1:
        inverse = float(round(1 / factor))
        if 1 / inverse == factor:
            return value / inverse
    return value * factor


def _key_scale(spec: dict, label: str) -> list | None:
    """The ``scale`` of a key spec, with ``units`` (sugar for it) compiled in."""
    scale = spec.get("scale")
    units = spec.get("units")
    if units is None:
        return scale
    # `units` is self-documenting sugar for `scale`: each capture group is a
    # time field (s / ms / us / ns) folded to seconds.
    if scale is not None:
        raise ValueError(
            f"{label}: key has both 'units' and 'scale' -- 'units' is sugar "
            f"for 'scale', give one."
        )
    try:
        return [KEY_UNITS[u] for u in units]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"{label}: unknown key unit in {units!r}; known: {sorted(KEY_UNITS)}."
        ) from exc


def parse_filename_key(
    files: list,
    spec: dict,
    *,
    directory: Path | str | None = None,
    label: str = "channel",
) -> np.ndarray:
    """One key per file, as a float array.

    ``spec`` is the channel's ``key`` mapping, in one of two forms:

    - ``{file: <name>}`` -- read the keys from a named sidecar in *directory*
      (one number per line, a differently-named ``timestamps.txt``; seconds, or
      with a one-entry ``units`` / ``scale`` the sidecar's own unit);
    - ``{name: <regex>}`` (+ optional ``scale`` / ``units``) -- parse the key from
      each filename stem. Capture groups combine as ``sum(int(g_i) * scale_i)``
      with a ``scale``/``units``, else ``float('.'.join(groups))`` (one group is an
      index, two are ``<int>.<frac>``).

    *label* prefixes error messages (e.g. ``"Channel 'camera'"``).
    """
    if "file" in spec:
        from apairo.loader import load_timestamps

        if directory is None:
            raise ValueError(f"{label}: key {{file}} needs a directory to read from.")
        path = Path(directory) / safe_config_name(
            spec["file"], label=f"{label} key file"
        )
        if not path.exists():
            raise FileNotFoundError(
                f"{label}: key file '{spec['file']}' not found in '{directory}'."
            )
        if spec.get("units") is None and spec.get("scale") is None:
            return load_timestamps(path)
        # A sidecar in another unit (nanosecond epochs): read its cells as a
        # column key's, folded to seconds.
        lines = path.read_text(encoding="utf-8").splitlines()
        tokens = [t for t in (ln.split("#")[0].strip() for ln in lines) if t]
        return parse_column_key(tokens, spec, label=label)

    pattern = spec.get("name")
    if pattern is None:
        raise ValueError(
            f"{label}: 'key' spec needs a 'name' regex or a 'file'; got {spec!r}."
        )
    regex = re.compile(pattern)
    scale = _key_scale(spec, label)
    if regex.groups == 0:
        raise ValueError(f"{label}: key regex {pattern!r} has no capture group.")
    if scale is not None and len(scale) != regex.groups:
        raise ValueError(
            f"{label}: key 'scale'/'units' has {len(scale)} entr(ies) but the regex "
            f"has {regex.groups} capture group(s)."
        )
    if scale is None and regex.groups > 2:
        raise ValueError(
            f"{label}: key regex has {regex.groups} capture groups; give a 'scale' "
            f"or 'units' to combine more than two."
        )
    out = np.empty(len(files), dtype=float)
    for i, name in enumerate(files):
        match = regex.search(Path(name).stem)
        if match is None:
            raise ValueError(f"{label}: key regex {pattern!r} did not match '{name}'.")
        groups = match.groups()
        if any(g is None for g in groups):
            raise ValueError(
                f"{label}: key regex {pattern!r} left an optional group unmatched "
                f"in '{name}'."
            )
        try:
            if scale is None:
                out[i] = float(".".join(groups))
            else:
                out[i] = sum(
                    to_seconds(int(g), float(s))
                    for g, s in zip(groups, scale, strict=True)
                )
        except ValueError as exc:
            raise ValueError(
                f"{label}: non-numeric key field in '{name}' (regex {pattern!r}): {exc}"
            ) from exc
    return out


def parse_column_key(
    tokens: list[str], spec: dict, *, label: str = "channel"
) -> np.ndarray:
    """One key per table row, from the channel's ``key: {column: ...}`` spec.

    *tokens* are the key column's cells, as read (a :class:`CSVLoader`'s
    ``key_tokens``). With ``units: [<u>]`` or ``scale: [<s>]`` each cell is
    converted by :func:`to_seconds`.
    """
    scale = _key_scale(spec, label)
    if scale is not None and len(scale) != 1:
        raise ValueError(
            f"{label}: a column key takes one 'units'/'scale' entry, got {len(scale)}."
        )
    factor = float(scale[0]) if scale is not None else None
    out = np.empty(len(tokens), dtype=float)
    values: list = []
    for i, token in enumerate(tokens):
        try:
            value = int(token) if token.lstrip("+-").isdigit() else float(token)
        except ValueError as exc:
            raise ValueError(
                f"{label}: non-numeric key cell {token!r} in row {i}."
            ) from exc
        values.append(value)
        if factor is None:
            out[i] = value
        else:
            out[i] = to_seconds(value, factor)
    if factor is not None:
        collapsed = sum(
            1
            for a, b, x, y in zip(values, values[1:], out, out[1:], strict=False)
            if b > a and y <= x
        )
        if collapsed:
            warnings.warn(
                f"{label}: {collapsed} consecutive instants of the key column are "
                f"equal or out of order once converted to float64 seconds (the "
                f"step near {out[0]:.6g} s is about {np.spacing(out[0]):.3g} s). "
                f"Frames sharing an instant cannot be told apart by their clock.",
                UserWarning,
                stacklevel=2,
            )
    return out


def epoch_unit(value: float | str) -> tuple[int, str | None]:
    """Digits in the integer part of *value* (a number, or a digit run read
    off a filename), and the epoch unit that width implies -- 19 digits are
    nanoseconds, 16 microseconds, 13 milliseconds, 10 seconds -- or ``None``
    below a seconds epoch (an index, a relative time)."""
    n = len(value) if isinstance(value, str) else len(str(int(abs(value))))
    if n >= 19:
        return n, "ns"
    if n >= 16:
        return n, "us"
    if n >= 13:
        return n, "ms"
    if n >= 10:
        return n, "s"
    return n, None
