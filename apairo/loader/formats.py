"""The built-in formats, registered on import through the same contract a
plugin uses (:mod:`apairo.core.formats`). Nothing here is special-cased in the
core: every format-specific decision lives in one of these classes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from apairo.core.config import KEY_UNITS
from apairo.core.formats import Facts, Format
from apairo.core.keys import epoch_unit, parse_column_key, to_seconds
from apairo.core.naming import is_frame_file
from apairo.core.utils.exceptions import FileExtensionError
from apairo.loader.bin_loader import BINLoader
from apairo.loader.csv_loader import (
    CSVLoader,
    looks_like_table,
    scan_table,
    subnormal_lines,
    subnormal_report,
)
from apairo.loader.hdf5_loader import EXTENSIONS as HDF5_EXTENSIONS
from apairo.loader.hdf5_loader import Hdf5ArrayLoader, locate
from apairo.loader.img_loader import IMGLoader
from apairo.loader.npy_loader import NPYLoader
from apairo.loader.npys_loader import NPYSLoader
from apairo.loader.pcd_loader import PCDLoader, _parse_header
from apairo.loader.video_loader import EXTENSIONS as VIDEO_EXTENSIONS
from apairo.loader.video_loader import VideoLoader
from apairo.loader.zarr_loader import ZarrLoader


class NpysFormat(Format):
    """One ``.npy`` per frame (``000000.npy``), with optional suffixed variants
    (``000000_intensity.npy``) that fan out into sibling channels."""

    name = "npys"
    loader = NPYSLoader
    extensions = frozenset({".npy"})
    suffixes = True
    priority = 50
    write_suffix = ".npy"

    def detect(self, directory: Path) -> bool:
        # Several .npy files are frames; a single one is a stacked array (npy).
        return len(self.data_files(directory)) > 1

    def can_write(self, array: np.ndarray) -> bool:
        return array.dtype != object

    def write_frame(self, path: Path, frame: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, frame)

    def facts(
        self, directory: Path, meta: dict, files: list[str] | None = None
    ) -> Facts:
        if files is None:  # the loader's own listing: no suffixed variant
            files = [
                f.name for f in self.data_files(directory) if is_frame_file(f.name)
            ]
        if not files:
            return Facts(frames=0)
        arr = np.load(directory / files[0], mmap_mode="r")  # header only
        return Facts(frames=len(files), shape=list(arr.shape), dtype=str(arr.dtype))


class NpyFormat(Format):
    """One stacked ``.npy`` array, row ``i`` being frame ``i``. ``array_file``
    names it when the directory colocates several."""

    name = "npy"
    loader = NPYLoader
    extensions = frozenset({".npy"})
    per_frame = False
    fields = frozenset({"array_file"})
    priority = 51

    def detect(self, directory: Path) -> bool:
        return len(self.data_files(directory)) == 1

    def can_write(self, array: np.ndarray) -> bool:
        return array.ndim >= 1 and array.dtype != object

    def write_channel(self, directory: Path, name: str, array: np.ndarray) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / f"{name}.npy", array)

    def open(self, directory: Path, meta: dict, files: list[str] | None = None):
        return NPYLoader(directory, file=meta.get("array_file"))

    def facts(
        self, directory: Path, meta: dict, files: list[str] | None = None
    ) -> Facts:
        if meta.get("array_file"):
            target: Path | None = directory / str(meta["array_file"])
        else:
            target = next(iter(self.data_files(directory)), None)
        if target is None or not target.is_file():
            return Facts()
        arr = np.load(target, mmap_mode="r")  # header only
        return Facts(frames=len(arr), shape=list(arr.shape[1:]), dtype=str(arr.dtype))


class BinFormat(Format):
    """One headerless float32 ``.bin`` per frame, ``(x, y, z, intensity)``."""

    name = "bin"
    loader = BINLoader
    extensions = frozenset({".bin"})
    priority = 20
    write_suffix = ".bin"

    def can_write(self, array: np.ndarray) -> bool:
        # The format is float32 points by definition, as KITTI stores them.
        return array.ndim == 2 and array.shape[1] == 4 and array.dtype == np.float32

    def write_frame(self, path: Path, frame: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.ascontiguousarray(frame, dtype=np.float32).tofile(path)

    def facts(
        self, directory: Path, meta: dict, files: list[str] | None = None
    ) -> Facts:
        if files is None:
            files = [f.name for f in self.data_files(directory)]
        if not files:
            return Facts(frames=0)
        size = (directory / files[0]).stat().st_size  # sized, not read
        return Facts(frames=len(files), shape=[size // 16, 4], dtype="float32")

    def sample_issues(self, key: str, directory: Path, files: list[str]) -> list[str]:
        # Frames of another width (6 with a ring and a time) read without error
        # whenever the size happens to divide; one that does not gives it away.
        step = max(1, len(files) // 8)
        for name in [*files[::step], *files[-1:]]:
            if (directory / name).stat().st_size % 16:
                return [
                    f"channel '{key}': {name} is not a whole number of (x, y, z, "
                    f"intensity) float32 points (its size is not a multiple of 16 "
                    f"bytes); the `bin` format reads 4 values per point, so frames "
                    f"with more columns would be misread -- read them with another "
                    f"format (npy, or a plugin)"
                ]
        return []


class PcdFormat(Format):
    """One PCL ``.pcd`` point cloud per frame; ``fields`` pins the columns kept,
    in order, since a PCD header is self-describing per file."""

    name = "pcd"
    loader = PCDLoader
    extensions = frozenset({".pcd"})
    fields = frozenset({"fields"})
    priority = 30

    def open(self, directory: Path, meta: dict, files: list[str] | None = None):
        fields = list(meta["fields"]) if meta.get("fields") else None
        return PCDLoader(str(directory), files=files, fields=fields)

    def declare_hints(self, directory: Path, meta: dict) -> list[str]:
        first = next(iter(self.data_files(directory)), None)
        if first is None:
            return []
        try:
            names = ", ".join(_parse_header(str(first)).names)
        except (OSError, ValueError):
            return []
        return [f"    # fields: [{names}]   # keep the columns you need, in this order"]


class ImgFormat(Format):
    """One image per frame (PNG, JPEG, BMP), decoded with Pillow."""

    name = "img"
    loader = IMGLoader
    extensions = frozenset({".png", ".jpg", ".jpeg", ".bmp"})
    priority = 40
    write_suffix = ".png"  # lossless: what is written reads back unchanged

    def can_write(self, array: np.ndarray) -> bool:
        if array.size == 0:  # no image has a zero side
            return False
        if array.dtype == np.uint8:
            return array.ndim == 2 or (array.ndim == 3 and array.shape[2] in (3, 4))
        return array.dtype == np.uint16 and array.ndim == 2  # a depth map

    def write_frame(self, path: Path, frame: np.ndarray) -> None:
        from PIL import Image

        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(path)


class ZarrFormat(Format):
    """A Zarr array store as the channel directory itself, row ``i`` being frame
    ``i``, with its ``timestamps.txt`` beside the chunks."""

    name = "zarr"
    loader = ZarrLoader
    per_frame = False
    priority = 10

    def detect(self, directory: Path) -> bool:
        if (directory / ".zarray").exists():
            return True
        try:  # zarr 3 gives a group the same file as an array
            meta = json.loads((directory / "zarr.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(meta, dict) and meta.get("node_type") == "array"

    def open(self, directory: Path, meta: dict, files: list[str] | None = None):
        return ZarrLoader(directory)

    def owned_names(self, directory: Path, key: str) -> set[str] | None:
        # Metadata, then chunks: `c/` in zarr 3, `0`, `0.0` or `0/` in zarr 2.
        return {
            p.name
            for p in directory.iterdir()
            if re.fullmatch(
                r"zarr\.json|\.z(array|attrs|group|metadata)|c|\d+(\.\d+)*"
                r"|.*\.partial",
                p.name,
            )
        }

    def can_write(self, array: np.ndarray) -> bool:
        # Zarr has no type for a long double wider than a double.
        limit = {"f": 8, "c": 16}.get(array.dtype.kind)
        if limit is not None and array.dtype.itemsize > limit:
            return False
        return array.ndim >= 1 and array.dtype != object

    def write_channel(self, directory: Path, name: str, array: np.ndarray) -> None:
        # The channel directory is the store, its timestamps.txt beside it.
        from apairo.writer.zarr_writer import ZarrWriter

        ZarrWriter().write(array, directory)


# Header names (after the csv loader drops '#' and '[unit]') that name a clock.
_CLOCK_COLUMNS = frozenset(
    {"t", "time", "times", "timestamp", "timestamps", "stamp", "stamps", "ts"}
)


class CsvFormat(Format):
    """A delimited text table, one row per frame, its clock in a column
    (``key: {column: ...}``). Each table is a channel of its own."""

    name = "csv"
    loader = CSVLoader
    extensions = frozenset({".csv", ".txt"})
    per_frame = False
    one_channel_per_file = True
    fields = frozenset({"array_file", "fields"})
    key_forms = frozenset({"column"})
    priority = 90

    def matches(self, path: Path) -> bool:
        # A .txt or .csv is a table only when its first rows read as one: an
        # index pairing stamps with filenames (EuRoC's cam0/data.csv, TUM's
        # rgb.txt) or a note is not data.
        return path.suffix.lower() in self.extensions and looks_like_table(path)

    def detect(self, directory: Path) -> bool:
        # A channel directory is a table only through a .csv: a stray .txt beside
        # other files is more often a note than the channel's data. Several
        # tables are a folder of channels, each its own (one_channel_per_file),
        # not one channel.
        return sum(p.suffix.lower() == ".csv" for p in self.data_files(directory)) == 1

    def open(self, directory: Path, meta: dict, files: list[str] | None = None):
        key = meta.get("key")
        spec: dict = key if isinstance(key, dict) else {}
        fields = list(meta["fields"]) if meta.get("fields") else None
        return CSVLoader(
            directory,
            file=meta.get("array_file"),
            key_column=spec.get("column"),
            fields=fields,
        )

    def can_write(self, array: np.ndarray) -> bool:
        # A table reads back as float64 rows: only that comes back unchanged.
        # A table with no row or no column has nothing to read back.
        return array.ndim == 2 and array.dtype == np.float64 and array.size > 0

    def write_channel(self, directory: Path, name: str, array: np.ndarray) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        # %.17g round-trips a float64 exactly; the clock goes in timestamps.txt.
        np.savetxt(directory / f"{name}.csv", array, delimiter=",", fmt="%.17g")

    def clock(self, loader, spec: dict, label: str) -> np.ndarray:
        tokens = getattr(loader, "key_tokens", None)
        if tokens is None:
            raise ValueError(f"{label}: the table was opened without its key column.")
        try:
            return parse_column_key(tokens, spec, label=label)
        except ValueError as exc:
            for row, token in enumerate(tokens):
                try:
                    float(token)
                except ValueError:
                    raise ValueError(
                        f"{loader.path}:{loader.line_of(row)}: non-numeric key cell "
                        f"{token!r}."
                    ) from exc
            raise

    def sample_warnings(self, directory: Path, files: list[str]) -> list[str]:
        # The whole table is searched, not a sample: a few bad lines are anywhere.
        try:
            path = CSVLoader._locate(directory, files[0] if files else None)
            found = subnormal_lines(path)
        except (OSError, FileExtensionError):
            return []  # loading says why
        if found is None:
            return []
        return [subnormal_report(path, *found)]

    def facts(
        self, directory: Path, meta: dict, files: list[str] | None = None
    ) -> Facts:
        # Counted and spanned off the lines, not parsed: a long log (a 1 kHz
        # F/T sensor) would otherwise be converted cell by cell, every status.
        key = meta.get("key")
        spec: dict = key if isinstance(key, dict) else {}
        table = scan_table(
            directory,
            file=meta.get("array_file"),
            key_column=spec.get("column"),
            fields=list(meta["fields"]) if meta.get("fields") else None,
        )
        span = None
        if table.first_key is not None and table.last_key is not None:
            ends = parse_column_key([table.first_key, table.last_key], spec)
            span = (float(ends[0]), float(ends[-1]))
        return Facts(frames=table.rows, shape=[table.width], dtype="float64", span=span)

    def declare_hints(self, directory: Path, meta: dict) -> list[str]:
        """A ``key: {column: ...}`` line when the table has no clock on disk: the
        column whose header names a clock and never decreases, its unit guessed
        from the width of an epoch -- uncommented when both hold, so the
        scaffold loads as generated."""
        if "array_file" in meta:
            table: Path | None = directory / str(meta["array_file"])
        else:
            if (directory / "timestamps.txt").exists():
                return []
            table = next(
                iter(p for p in self.data_files(directory) if p.suffix == ".csv"), None
            )
        if table is None:
            return []
        homework = (
            "    # key: {column: <index or name>, units: [s]}"
            "   # no timestamps.txt -- name the clock column"
        )
        try:
            data = CSVLoader(table.parent, file=table.name)
        except Exception:
            return [homework]
        note = (
            [
                f"    # text column(s) not read: {', '.join(map(repr, data.ignored_columns))}"
            ]
            if data.ignored_columns
            else []
        )
        names = data.columns or []
        # `rostopic echo -p` heads its clock `%time`; a ROS field is dotted.
        candidates = [
            i
            for i, n in enumerate(names)
            if n.lstrip("%# ").lower().rsplit(".", 1)[-1] in _CLOCK_COLUMNS
        ]
        if not candidates:
            return [*note, homework]
        i = candidates[0]
        values = data.array[:1000, i]
        if values.size == 0 or (values.size > 1 and np.any(np.diff(values) < 0)):
            return [*note, homework]
        digits, unit = epoch_unit(float(values[0]))
        column = (
            names[i]
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", names[i])
            else f"'{names[i]}'"
        )
        if unit is None:
            return [
                *note,
                f"    key: {{column: {column}}}"
                f"   # clock column '{names[i]}', seconds assumed -- verify",
            ]
        return [
            *note,
            f"    key: {{column: {column}, units: [{unit}]}}"
            f"   # {digits}-digit epoch in column '{names[i]}' -- verify",
        ]

    def validate(self, key: str, meta: dict, storage_dir: Path) -> list[str]:
        spec = meta.get("key")
        if not isinstance(spec, dict) or "column" not in spec:
            return []
        from apairo.core.config import KEY_UNITS

        out: list[str] = []
        column = spec["column"]
        if isinstance(column, bool) or not (
            (isinstance(column, int) and column >= 0)
            or (isinstance(column, str) and column)
        ):
            out.append(
                f"channel '{key}': 'key.column' must be a column index "
                f"(>= 0) or a column name, got {column!r}"
            )
        units = spec.get("units", spec.get("scale"))
        if spec.get("units") is not None and spec.get("scale") is not None:
            out.append(
                f"channel '{key}': 'key' has both 'units' and 'scale' -- "
                f"'units' is sugar for 'scale', give one"
            )
        elif units is not None and not (isinstance(units, list) and len(units) == 1):
            out.append(
                f"channel '{key}': a column key takes a one-entry "
                f"'units'/'scale' list, got {units!r}"
            )
        elif spec.get("units") is not None and spec["units"][0] not in KEY_UNITS:
            out.append(
                f"channel '{key}': 'key.units' has unknown unit(s) "
                f"{spec['units']}; known: {sorted(KEY_UNITS)}"
            )
        return out


def _array_clock_scale(spec: dict, label: str) -> float:
    units, scale = spec.get("units"), spec.get("scale")
    if units is not None and scale is not None:
        raise ValueError(f"{label}: key has both 'units' and 'scale'; give one.")
    if units is not None:
        if len(units) != 1 or units[0] not in KEY_UNITS:
            raise ValueError(
                f"{label}: an array clock takes one unit of {sorted(KEY_UNITS)}, got {units!r}"
            )
        return float(KEY_UNITS[units[0]])
    if scale is not None:
        if len(scale) != 1:
            raise ValueError(
                f"{label}: an array clock takes one scale factor, got {scale!r}"
            )
        return float(scale[0])
    return 1.0


class Hdf5Format(Format):
    """One array of an HDF5 container per channel, named by its path inside the
    file (``array:``); its clock is a sibling array (``key: {array: ...}``).
    Declared, never detected: a container is a whole recording, which only a
    declaration splits into channels."""

    name = "hdf5"
    _globs_array_file = True
    loader = Hdf5ArrayLoader
    extensions = HDF5_EXTENSIONS
    per_frame = False
    fields = frozenset({"array_file", "array", "decode"})
    key_forms = frozenset({"array"})
    priority = 80
    detectable = False

    def detect(self, directory: Path) -> bool:
        # Declared, never detected. A container is not a channel directory: it
        # holds a whole recording, split into channels only by a declaration
        # (`array:`). Claiming a directory with an .h5 in it would make every
        # recording of a root look like a channel, and the root a sequence.
        return False

    def open(self, directory: Path, meta: dict, files: list[str] | None = None):
        array = meta.get("array")
        if not array:
            raise ValueError(
                f"an hdf5 channel names its array inside the file: 'array: /path/to/array' "
                f"(in {directory})"
            )
        return Hdf5ArrayLoader(
            str(directory),
            array=array,
            array_file=meta.get("array_file"),
            decode=meta.get("decode"),
        )

    def clock(self, loader, spec: dict, label: str) -> np.ndarray:
        clock = to_seconds(
            np.asarray(loader.read(spec["array"])).ravel(),
            _array_clock_scale(spec, label),
        )
        if len(clock) != len(loader):
            raise ValueError(
                f"{label}: clock '{spec['array']}' has {len(clock)} values for "
                f"{len(loader)} frames of '{loader.array}'"
            )
        return clock

    def facts(
        self, directory: Path, meta: dict, files: list[str] | None = None
    ) -> Facts:
        loader = self.open(directory, meta, files)
        decoded = meta.get("decode") == "video"
        facts = Facts(
            frames=len(loader),
            shape=list(loader.shape),
            dtype="uint8" if decoded else str(loader.dtype),
        )
        spec = meta.get("key")
        if isinstance(spec, dict) and "array" in spec and len(loader):
            clock = self.clock(loader, spec, "status")
            facts.span = (float(clock[0]), float(clock[-1]))
        return facts

    def declare_hints(self, directory: Path, meta: dict) -> list[str]:
        try:
            import h5py

            path = locate(directory, meta.get("array_file"))
            names: list[str] = []
            with h5py.File(path, "r") as f:
                f.visititems(
                    lambda n, o: (
                        names.append(f"/{n} {o.shape}")
                        if isinstance(o, h5py.Dataset) and o.ndim >= 1
                        else None
                    )
                )
        except (OSError, FileNotFoundError, ImportError):
            return []
        hints = ["    # array: <one of the arrays below>   # path inside the file"]
        hints += [f"    #   {n}" for n in names[:40]]
        if len(names) > 40:
            hints.append(f"    #   ... {len(names) - 40} more")
        return hints

    def validate(self, key: str, meta: dict, storage_dir) -> list[str]:
        issues = []
        array = meta.get("array")
        if array is not None and not (isinstance(array, str) and array.strip("/")):
            issues.append(
                f"{key}: 'array' must be a path inside the file, got {array!r}"
            )
        decode = meta.get("decode")
        if decode is not None and decode != "video":
            issues.append(f"{key}: decode: only 'video' is known, got {decode!r}")
        spec = meta.get("key")
        if (
            isinstance(spec, dict)
            and "array" in spec
            and not isinstance(spec["array"], str)
        ):
            issues.append(
                f"{key}: key.array must be a path inside the file, got {spec['array']!r}"
            )
        return issues


class VideoFormat(Format):
    """One video file per channel (MP4, MKV, ...): frame ``i`` is its ``i``-th
    frame, decoded with random access. ``key: {pts: true}`` takes the clock
    from the frames' presentation timestamps, in seconds from the stream's
    origin; otherwise the channel needs a ``timestamps.txt`` or a borrowed
    clock. Read-only: a re-encoded video would not read back unchanged."""

    name = "video"
    _globs_array_file = True
    loader = VideoLoader
    extensions = VIDEO_EXTENSIONS
    per_frame = False
    fields = frozenset({"array_file"})
    key_forms = frozenset({"pts"})
    priority = 45

    def detect(self, directory: Path) -> bool:
        return len(self.data_files(directory)) == 1

    def open(self, directory: Path, meta: dict, files: list[str] | None = None):
        return VideoLoader(str(directory), array_file=meta.get("array_file"))

    def clock(self, loader, spec: dict, label: str) -> np.ndarray:
        if spec.get("pts") is not True:
            raise ValueError(f"{label}: the video clock is 'key: {{pts: true}}'.")
        return loader.reader.seconds()

    def facts(
        self, directory: Path, meta: dict, files: list[str] | None = None
    ) -> Facts:
        loader = self.open(directory, meta, files)
        facts = Facts(frames=len(loader), shape=list(loader.shape), dtype="uint8")
        spec = meta.get("key")
        if isinstance(spec, dict) and spec.get("pts") is True:
            clock = loader.reader.seconds()
            facts.span = (float(clock[0]), float(clock[-1]))
        return facts


# Registered by the registry, which keeps their names as the built-in ones.
BUILTIN_FORMATS = (
    NpysFormat(),
    NpyFormat(),
    BinFormat(),
    PcdFormat(),
    ImgFormat(),
    ZarrFormat(),
    CsvFormat(),
    Hdf5Format(),
    VideoFormat(),
)
