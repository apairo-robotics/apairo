"""Frame-naming policy for per-frame channels.

One source of truth, shared by the per-frame loader (which files it *reads*) and
the channel writer (which names it is allowed to *emit*).  A per-frame channel
stores one data file per frame; the stem (filename without extension) identifies
the frame.  ``_`` is reserved for suffixed sub-channel variants
(``000000_intensity.npy`` belongs to a separate ``intensity`` channel), so a
frame file's stem must not contain it -- the loader skips such files, and the
writer refuses to create them.

**Frame order.** Row ``i`` of a channel is its ``i``-th file, and clocks, stacked
outputs and colocated arrays are matched to it by row: the order is a contract.
One rule, in every case -- *numbers compare as numbers, whatever their padding;
names that are equal so compare as text*:

1. **no regex** (:func:`frame_order`): stems that are all plain integers in
   numeric order, else by name;
2. **a** ``key: {name: ...}`` **regex** (no ``order``): by the key itself, the
   number the groups make -- ``<int>.<frac>`` without a ``scale``/``units``, so
   ``100.2`` comes after ``100.175``; the scaled sum with one;
3. **an** ``order: {name: ...}`` **regex**: by each captured group in turn, an
   integer, or a decimal fraction when a ``.`` precedes it in the stem;
4. **a suffixed variant** (``000000_intensity``): its base channel's order,
   applied to the stem without the suffix, so both hold the same frame at row
   ``i``;
5. sequences, and the files of a profiled dataset (:func:`natural_key`): every
   run of digits as an integer.

Which files are the base channel's under a regex is said in
:func:`variant_suffixes`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from apairo.core.formats import Format


# The version of the order rule above, recorded with the outputs run_preprocess
# writes: their rows follow the order their input was read in. 1 (never
# recorded) is that of apairo <= 0.11, see :func:`order_changed`.
FRAME_ORDER = 2

_DIGITS_RE = re.compile(r"(\d+)")


def natural_key(path: Path) -> tuple[list, str]:
    """Natural sort key: within each path component, compare digit runs
    numerically so names sort ``0, 1, 2, 10`` rather than lexicographic
    ``0, 1, 10, 2``. A frame's *position* in this order is used as its row index
    into stacked per-sequence files and sidecar clocks, so a plain lexicographic
    sort silently misaligns them when filenames are not zero-padded. Names equal
    as numbers (``demo_1``, ``demo_01``) follow their text, never the order the
    disk lists them in. Identical to a plain sort for zero-padded names."""
    return [
        tuple(int(c) if c.isdigit() else c for c in _DIGITS_RE.split(part))
        for part in path.parts
    ], str(path)


def frame_order(
    names: Iterable[str], stem: Callable[[str], str] | None = None
) -> list[str]:
    """Frame filenames in frame order.

    By name -- except when every stem is a plain integer, where the order is
    numeric: ``2.npy`` comes before ``10.npy``. For zero-padded names both
    orders agree; for unpadded ones the order by name (``1, 10, 11, 2``) would
    pair each frame with the timestamp of another, silently.

    *stem* gives a name's frame stem when it is not simply the name without
    its extension (a suffixed variant's ``000000_intensity.npy``).
    """
    ordered = sorted(names)
    stems = [stem(n) if stem else os.path.splitext(n)[0] for n in ordered]
    if ordered and all(s.isascii() and s.isdigit() for s in stems):
        rank = sorted(range(len(ordered)), key=lambda i: (int(stems[i]), ordered[i]))
        ordered = [ordered[i] for i in rank]
    return ordered


def frame_stem_is_valid(stem: str) -> bool:
    """A per-frame file's stem must not contain ``_`` (reserved for suffixed
    sub-channel variants like ``000000_intensity``)."""
    return "_" not in stem


def is_frame_file(name: str, ext: str = ".npy") -> bool:
    """True if *name* is a per-frame data file the loader reads for this channel:
    the right extension and no sub-channel suffix."""
    return name.endswith(ext) and frame_stem_is_valid(Path(name).stem)


def suffixed_frame_files(directory, suffix: str, ext: str = ".npy") -> list[str]:
    """Frame-ordered files whose stem is ``<frame_stem>_<suffix>`` in *directory*.

    The counterpart of :func:`is_frame_file` for a suffixed sub-channel: instead
    of skipping ``000000_intensity.npy``, this lists exactly those files (for a
    given *suffix*), sorted the same way the legacy default sorts unsuffixed
    frames."""
    tail = f"_{suffix}{ext}"
    return frame_order(
        (
            f
            for f in os.listdir(directory)
            if f.endswith(tail) and frame_stem_is_valid(f[: -len(tail)])
        ),
        stem=lambda f: f[: -len(tail)],
    )


def require_frame_stem(stem: str) -> str:
    """Validate a frame stem the writer is about to emit; return it unchanged.

    Raises ``ValueError`` if the stem is empty, holds a path separator, or
    contains ``_`` (which the per-frame loader would skip -- the silent failure
    this policy exists to prevent)."""
    if not stem:
        raise ValueError("frame stem must be non-empty")
    if "/" in stem or os.sep in stem:
        raise ValueError(f"frame stem {stem!r} must not contain a path separator")
    if not frame_stem_is_valid(stem):
        raise ValueError(
            f"frame stem {stem!r} must not contain '_': the per-frame loader "
            f"reserves '_' for suffixed sub-channel variants (e.g. "
            f"000000_intensity.npy) and would skip this file."
        )
    return stem


def _order_spec(meta: dict) -> dict | None:
    """The regex spec that enumerates a channel: its ``order``, else its
    ``key: {name: ...}``, else ``None``."""
    order, key = meta.get("order"), meta.get("key")
    if order is not None:
        return order
    return key if isinstance(key, dict) and "name" in key else None


def _regex_order(
    names: Iterable[str], meta: dict, regex: re.Pattern, stem: Callable[[str], str]
) -> list[str]:
    """*names* (which *regex* matches) in the order of rules 2 and 3 of the
    module docstring."""
    from apairo.core.config import KEY_UNITS

    names = list(names)
    key = meta.get("key") if meta.get("order") is None else None
    scale: list | None = None
    if key is not None:
        units = key.get("units")
        try:
            scale = [KEY_UNITS[u] for u in units] if units else key.get("scale")
        except (KeyError, TypeError):
            pass  # an unknown unit: computing the key reports it

    def value(name: str) -> Decimal:
        match = regex.search(stem(name))
        groups = match.groups() if match else ()
        if scale:
            number = sum(
                (
                    int(g) * Decimal(repr(float(s)))
                    for g, s in zip(groups, scale, strict=True)
                ),
                Decimal(0),
            )
        else:
            number = Decimal(".".join(groups))
        if not number.is_finite():
            raise ValueError(name)
        return number

    def fields(name: str) -> tuple[Decimal, ...]:
        text = stem(name)
        match = regex.search(text)
        found = []
        for i in range(1, regex.groups + 1):
            group = match.group(i) if match else None
            if match and group and group.isdigit():
                start = match.start(i)
                fraction = i > 1 and start > 0 and text[start - 1] == "."
                found.append(Decimal(f"0.{group}" if fraction else group))
        return tuple(found)

    if key is not None:
        try:
            return sorted(names, key=lambda n: (value(n), n))
        except (ValueError, TypeError, InvalidOperation):
            pass  # not numbers: computing the key says so, naming the file
    return sorted(names, key=lambda n: (fields(n), n))


def variant_suffixes(
    files: Iterable[Path], regex: re.Pattern, suffixes: Iterable[str]
) -> list[str]:
    """Those of *suffixes* that mark variants of the frames *regex* reads.

    A scan that ran before the regex was declared takes the last ``_`` field of
    a stem for a suffix: ``<sec>_<ms>`` frames register a ``cam_137`` channel.
    A suffix is a variant's when at least one file carrying it lies beside its
    own base frame -- ``000000_intensity`` beside ``000000`` -- and is part of
    the frame name otherwise."""
    stems = {p.stem for p in files if regex.search(p.stem)}
    beside_base = {
        stem[cut.end() :]
        for stem in stems
        for cut in re.finditer("_", stem)
        if stem[: cut.start()] in stems
    }
    return [s for s in suffixes if s in beside_base]


def order_changed(
    fmt: Format, directory: str | Path, meta: dict, files: list[str] | None
) -> bool:
    """Did apairo <= 0.11 read *files* (as :func:`channel_frame_files` returns
    them now) in another order? It sorted a base channel with variants beside it
    by name, and a regex's files by its first group, then by name."""
    if files is None or meta.get("suffix"):
        return False
    spec = _order_spec(meta)
    if spec is not None:
        regex = re.compile(spec["name"])

        def rank(name: str) -> tuple[int, str]:
            match = regex.search(Path(name).stem)
            first = match.group(1) if match and regex.groups else None
            return (int(first) if first and first.isdigit() else 0, name)

        return sorted(files, key=rank) != files
    if len(files) == len(fmt.data_files(Path(directory))):
        return False  # no variant beside them
    return sorted(files) != files


def channel_frame_files(
    fmt: Format,
    directory: str | Path,
    meta: dict,
    *,
    label: str = "channel",
    suffixes: Iterable[str] = (),
    base: dict | None = None,
) -> list[str] | None:
    """The frame filenames the core resolves for a channel, before its format's
    own listing -- shared by loading and ``apairo status``, so both read the
    same frames:

    - an ``order`` (else a ``key: {name: ...}``) regex: the format's data files
      whose stem matches. It lets a channel whose names carry a '_' (a Rellis
      ``<epoch>_<ms>``, which the default convention reserves for suffixes)
      enumerate anyway, and filters out strays;
    - a ``suffix``: the variant's own files (``000000_intensity.npy``);
    - the base channel of a format with suffixed variants: the files whose
      stem holds no ``_``, which marks a variant;
    - otherwise ``None``: the format lists its own frames.

    Their order is the module docstring's.

    *suffixes* are those of the sub-channels registered on this directory: an
    ``order``/``key`` regex does not take the files of a real variant (see
    :func:`variant_suffixes`) as frames of the base channel. *base* is the entry
    of the channel a ``suffix`` is a variant of, whose regex orders it.
    """
    spec = _order_spec(meta)
    if spec is None:
        suffix = meta.get("suffix")
        if not suffix:
            if fmt.suffixes:
                # Ordered again once the variants are out: the format ordered
                # every file, and `0_intensity` made the stems non-integer.
                return frame_order(
                    p.name
                    for p in fmt.data_files(Path(directory))
                    if frame_stem_is_valid(p.stem)
                )
            return None
        # Every extension the format reads: an image's variants may be .png
        # or .jpg alike.
        variants: set[str] = set()
        for ext in fmt.extensions or {""}:
            variants.update(suffixed_frame_files(directory, str(suffix), ext=ext))

        def base_stem(name: str) -> str:
            return name[: name.rindex(f"_{suffix}")]

        base_spec = _order_spec(base) if base else None
        if base is None or not isinstance(base_spec, dict) or "name" not in base_spec:
            return frame_order(variants, stem=base_stem)
        regex = re.compile(base_spec["name"])
        return _regex_order(
            (v for v in variants if regex.search(base_stem(v))),
            base,
            regex,
            base_stem,
        )
    if not fmt.per_frame:
        from apairo.core.formats import formats

        per_frame = ", ".join(f.name for f in formats() if f.per_frame)
        raise ValueError(
            f"{label} declares a filename key/order but its loader '{fmt.name}' has "
            f"no per-frame files -- filename keys/order need a per-frame loader "
            f"({per_frame})."
        )
    pattern = spec.get("name") if isinstance(spec, dict) else None
    if pattern is None:
        raise ValueError(
            f"{label} needs an 'order' or 'key' regex ('name') to enumerate by; "
            f"got {spec!r}."
        )
    regex = re.compile(pattern)

    files = [p for p in fmt.data_files(Path(directory)) if regex.search(p.stem)]
    tails = tuple(f"_{s}" for s in variant_suffixes(files, regex, suffixes))
    names = _regex_order(
        (p.name for p in files if not p.stem.endswith(tails)),
        meta,
        regex,
        lambda name: Path(name).stem,
    )
    if not names:
        raise FileNotFoundError(
            f"{label}: no files in '{directory}' match the enumeration regex "
            f"{pattern!r}."
        )
    return names
