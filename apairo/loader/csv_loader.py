"""Loader for a sequence-level table: one text file, one row per frame.

The shape of IMU logs, ground-truth trajectories and odometry exports in most
SLAM datasets -- EuRoC's ``imu0/data.csv``, TUM's ``groundtruth.txt`` -- where the
frame's clock is one of the columns rather than a filename or a sidecar.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np

from apairo.core import AbstractLoader
from apairo.core.utils.exceptions import FileExtensionError

# A header cell's trailing unit annotation, as in EuRoC's "w_RS_S_x [rad s^-1]".
_UNIT_SUFFIX = re.compile(r"\s*\[[^\]]*\]\s*$")


def _column_name(cell: str) -> str:
    """A header cell as a column name: a leading ``#`` and a trailing ``[unit]``
    annotation dropped, surrounding blanks stripped."""
    return _UNIT_SUFFIX.sub("", cell.strip().lstrip("#").strip())


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _is_text(cell: str) -> bool:
    """A cell that is a word (``"rov1"``), as opposed to a number (quoted or
    not), an empty cell or binary junk."""
    return bool(cell) and cell.isprintable() and not _is_number(cell.strip("\"'"))


def _comma_ends_rows(cells: list[str], names: list[str] | None) -> bool:
    """For a first data row that ends with a comma: does the comma close the row
    (AMEDS' camera poses), or is the last cell a named column left empty?"""
    if names is None or len(names) == len(cells) - 1:
        return True
    return len(names) == len(cells) and not names[-1]


# A number written with an exponent below float64's smallest normal (2.2e-308).
# The pattern opens on the literal "-3", which the search jumps between.
_TINY_EXPONENT = re.compile(rb"-3(?<=[eE]-3)(?:0[89]|[1-9]\d)")


def _is_subnormal(token: str) -> bool:
    try:
        return bool(0 < abs(float(token)) < np.finfo(np.float64).tiny)
    except ValueError:
        return False


def subnormal_report(path: Path, count: int, first_line: int) -> str:
    return (
        f"{path}:{first_line}: {count} line(s), the first one here, hold subnormal "
        f"values (below 2.2e-308): what uninitialised memory prints, not a "
        f"measurement. They are read as written."
    )


def subnormal_lines(path: Path) -> tuple[int, int] | None:
    """``(how many, first line number)`` of the data lines of *path* holding a
    subnormal number, ``None`` when there is none. The bytes are searched for
    such an exponent first, so a sound table costs no parsing."""
    data = path.read_bytes()
    if not _TINY_EXPONENT.search(data):
        return None
    count = first = 0
    for lineno, raw in enumerate(data.splitlines(), start=1):
        if not _TINY_EXPONENT.search(raw) or raw.lstrip().startswith(b"#"):
            continue
        tokens = re.split(r"[,\s]+", raw.decode("utf-8", errors="replace"))
        if any(map(_is_subnormal, tokens)):
            count += 1
            first = first or lineno
    return (count, first) if count else None


# "utf-8-sig" reads UTF-8 and drops the byte-order mark Excel's "CSV UTF-8"
# writes, which would otherwise glue itself to the first column's name.
_ENCODING = "utf-8-sig"

# A .txt file is only taken for a table when its first rows read as one: many are
# notes, index files (TUM's rgb.txt pairs a stamp with a filename) or sidecars.
_TABLE_SNIFF_ROWS = 20


def looks_like_table(path: Path) -> bool:
    """True when *path* starts like a table the ``csv`` loader reads: ``#``
    comments, at most one header row, then rows of numbers of one width. Text
    columns are accepted under a header row of names, when numeric columns are
    at least two and outnumber them: a list of stamps and filenames is not a
    table. Only the first rows are read."""
    width: int | None = None
    header: list[str] | None = None
    text: set[int] = set()
    trailing = False
    rows = 0
    try:
        with open(path, encoding=_ENCODING) as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                sep = "," if "," in line else ("\t" if "\t" in line else None)
                cells = _split(line, sep)
                closed = sep == "," and len(cells) > 1 and not cells[-1]
                if width is None:
                    values = cells[:-1] if closed else cells
                    if header is None and not all(map(_is_number, values)):
                        header = [_column_name(c) for c in cells]
                        continue
                    trailing = closed and _comma_ends_rows(cells, header)
                if trailing and closed:
                    cells = cells[:-1]
                if width is None:
                    width = len(cells)
                    text = {i for i, c in enumerate(cells) if _is_text(c)}
                if len(cells) != width:
                    return False
                if not all(
                    _is_text(c) if i in text else _is_number(c)
                    for i, c in enumerate(cells)
                ):
                    return False
                rows += 1
                if rows >= _TABLE_SNIFF_ROWS:
                    break
    except (OSError, UnicodeDecodeError):
        return False
    if width is None:
        return False
    if not text:
        return True
    numeric = width - len(text)
    return (
        rows > 1
        and header is not None
        and len([n for n in header if n]) == width
        and not any(map(_is_number, header))
        and numeric >= 2
        and numeric > len(text)
    )


class _Head(NamedTuple):
    names: list[str] | None
    rows: list[list[str]]
    sep: str | None
    header_row: bool
    comma_ends_rows: bool


class TableScan(NamedTuple):
    """What :func:`scan_table` reads off a table without parsing its cells."""

    rows: int
    columns: list[str] | None
    width: int
    first_key: str | None
    last_key: str | None


def scan_table(
    directory: str | Path,
    *,
    file: str | None = None,
    key_column: int | str | None = None,
    fields: list[str] | None = None,
) -> TableScan:
    """The size and clock span of the table :class:`CSVLoader` would read, for
    ``apairo status``: names and the first row from the head, then one pass
    over the lines -- counting the rows, checking their width, keeping the
    last -- with no cell converted to a number. The loader's rules apply
    (comments, header row or header comment, ``key_column``, ``fields``, text
    columns read off the first row); a non-numeric cell is left to loading to
    report."""
    path = CSVLoader._locate(Path(directory), file)
    head = CSVLoader._read(path, limit=1)
    width = len(head.rows[0])
    sep = head.sep
    data_lines = 0
    last = ""
    # Lines are read and stripped exactly as the loader reads them, so both
    # agree on what is a comment, a blank line, and a row's width.
    with open(path, encoding=_ENCODING) as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            data_lines += 1
            if data_lines == 1 and head.header_row:
                continue
            if head.comma_ends_rows and line.endswith(","):
                line = line[:-1]
            cells = line.count(sep) + 1 if sep is not None else len(line.split())
            if cells != width:
                raise ValueError(
                    f"{path}:{lineno}: {cells} column(s), expected {width}."
                )
            last = line
    rows = data_lines - head.header_row
    key_idx = (
        _column_index(path, key_column, head.names, width, "key column")
        if key_column is not None
        else None
    )
    keep, _ = _data_columns(path, head, key_idx, fields, rows)
    last_cells = _split(last, head.sep)
    return TableScan(
        rows=rows,
        columns=[head.names[i] for i in keep] if head.names is not None else None,
        width=len(keep),
        first_key=head.rows[0][key_idx] if key_idx is not None else None,
        last_key=last_cells[key_idx] if key_idx is not None else None,
    )


def _split(line: str, sep: str | None) -> list[str]:
    cells = line.split(sep) if sep is not None else line.split()
    return [c.strip() for c in cells]


def _column_index(
    path: Path, column: int | str, names: list[str] | None, width: int, what: str
) -> int:
    if isinstance(column, bool) or not isinstance(column, (int, str)):
        raise ValueError(f"{path}: {what} {column!r} is not an index or a name.")
    if isinstance(column, int):
        if not 0 <= column < width:
            raise ValueError(
                f"{path}: {what} {column} is out of range for {width} column(s)."
            )
        return column
    if names is None or column not in names:
        known = f"; columns: {names}" if names is not None else " (no header)"
        raise ValueError(f"{path}: no column named {column!r}{known}.")
    return names.index(column)


def _data_columns(
    path: Path,
    head: _Head,
    key_idx: int | None,
    fields: list[str] | None,
    total: int,
) -> tuple[list[int], list[int]]:
    """The columns read as data and the text columns set aside. With *fields*,
    the named ones; else every column but the key and those that hold text in
    every one of the rows given -- in a table of *total* two rows or more: a
    single word in a single row is as likely a broken cell."""
    names, rows = head.names, head.rows
    width = len(rows[0])
    if fields is not None:
        if names is None:
            raise ValueError(
                f"{path}: 'fields' selects columns by name, but the table has no "
                f"header row or header comment to name them."
            )
        return [_column_index(path, f, names, width, "field") for f in fields], []
    text = [
        i
        for i in range(width)
        if total > 1
        and i != key_idx
        and _is_text(rows[0][i])
        and all(_is_text(row[i]) for row in rows)
    ]
    keep = [i for i in range(width) if i != key_idx and i not in text]
    if text:
        # A headerless first row with a word in it was taken for the header.
        if names is None or any(map(_is_number, names)):
            raise ValueError(
                f"{path}: a table with a text column needs a header row of names; "
                f"the first row holds numbers."
            )
        if not keep:
            raise ValueError(f"{path}: non-numeric data cells, no numeric column.")
    return keep, text


class CSVLoader(AbstractLoader):
    r"""Loader for a delimited text table in a channel directory, one row per frame.

    The file is the directory's single ``.csv`` (or the one named by ``file`` --
    the channel's ``array_file``, needed when the directory colocates several, or
    for a ``.txt`` table). Rows are comma-, tab- or whitespace-separated, the
    separator being read off the first data row. Lines starting with ``#`` are
    comments; column names come from a non-numeric first row, else from the last
    comment line when it splits into exactly one name per column (EuRoC's
    ``#timestamp [ns],w_RS_S_x [rad s^-1],...``, TUM's ``# timestamp tx ty ...``).
    Names drop the leading ``#`` and a trailing ``[unit]``.

    A column holding text in every row (a quoted identifier; two rows or more)
    is not read: it is
    named in a warning and in :attr:`ignored_columns`. A comma ending every row
    adds no column. Any other cell that is not a number raises, naming the file
    and line. Subnormal values (uninitialised memory) are read as written and
    warned about.

    Args:
        directory: The channel directory.
        file: The table's filename inside *directory*.
        key_column: The column holding each row's clock (an index, or a column
            name). It is kept out of the frame data and exposed, untouched, as
            :attr:`key_tokens` for the channel's ``key: {column: ...}`` spec.
        fields: Data columns to keep, by name and in this order -- the channel's
            declared width. Without it, every numeric column but the key column.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        file: str | None = None,
        key_column: int | str | None = None,
        fields: list[str] | None = None,
    ) -> None:
        self.path = self._locate(Path(directory), file)
        head = self._read(self.path)
        names, rows = head.names, head.rows
        self._header_row = head.header_row

        self.key_tokens: list[str] | None = None
        key_idx: int | None = None
        if key_column is not None:
            key_idx = _column_index(
                self.path, key_column, names, len(rows[0]), "key column"
            )
            self.key_tokens = [row[key_idx] for row in rows]

        keep, text = _data_columns(self.path, head, key_idx, fields, len(rows))
        self.columns: list[str] | None = (
            [names[i] for i in keep] if names is not None else None
        )
        self.ignored_columns: list[str] = [names[i] for i in text] if names else []

        try:
            self.array: np.ndarray = np.array(
                [[float(row[i]) for i in keep] for row in rows], dtype=np.float64
            ).reshape(len(rows), len(keep))
        except ValueError as exc:
            raise self._bad_cell(rows, keep, names, fields) from exc

        if text:
            warnings.warn(
                f"{self.path}: text column(s) not read: "
                f"{', '.join(map(repr, self.ignored_columns))}.",
                UserWarning,
                stacklevel=2,
            )
        magnitude = np.abs(self.array)
        tiny = (magnitude != 0) & (magnitude < np.finfo(np.float64).tiny)
        if tiny.any():
            bad = np.flatnonzero(tiny.any(axis=1))
            warnings.warn(
                subnormal_report(self.path, len(bad), self.line_of(int(bad[0]))),
                UserWarning,
                stacklevel=2,
            )

    def line_of(self, row: int) -> int:
        """The line of the file that holds data row *row* (the file is re-read:
        for error messages)."""
        seen = -1 - self._header_row
        with open(self.path, encoding=_ENCODING) as f:
            for lineno, raw in enumerate(f, start=1):
                line = raw.strip()
                if line and not line.startswith("#"):
                    seen += 1
                    if seen == row:
                        return lineno
        raise IndexError(f"{self.path}: no data row {row}.")

    def _bad_cell(
        self,
        rows: list[list[str]],
        keep: list[int],
        names: list[str] | None,
        fields: list[str] | None,
    ) -> ValueError:
        for r, row in enumerate(rows):
            for i in keep:
                if _is_number(row[i]):
                    continue
                column = repr(names[i]) if names is not None else str(i)
                if fields is not None and all(_is_text(other[i]) for other in rows):
                    return ValueError(
                        f"{self.path}: column {column} holds text, non-numeric data "
                        f"cannot be read; leave it out of 'fields'."
                    )
                return ValueError(
                    f"{self.path}:{self.line_of(r)}: non-numeric data cell "
                    f"{row[i]!r} in column {column}."
                )
        raise AssertionError("no bad cell")

    # ----------------------------------------------------------------- parsing

    @staticmethod
    def _locate(directory: Path, file: str | None) -> Path:
        if file is not None:
            target = directory / file
            if not target.is_file():
                raise FileExtensionError(f"No such table file: {target}")
            return target
        tables = sorted(directory.glob("*.csv"))
        if not tables:
            raise FileExtensionError(
                f"No .csv file found in {directory}; name a .txt table with "
                f"'array_file'."
            )
        if len(tables) > 1:
            raise FileExtensionError(
                f"Several .csv files in {directory} "
                f"({', '.join(t.name for t in tables)}); name one with 'array_file'."
            )
        return tables[0]

    @staticmethod
    def _read(path: Path, limit: int | None = None) -> _Head:
        """Names, data rows (the first *limit* only, when given), separator,
        whether the names came from a header row rather than a comment, and
        whether a comma ends the rows."""
        try:
            return CSVLoader._parse(path, limit)
        except UnicodeDecodeError as exc:
            with open(path, "rb") as f:
                for lineno, raw in enumerate(f, start=1):
                    try:
                        raw.decode("utf-8")
                    except UnicodeDecodeError:
                        raise ValueError(f"{path}:{lineno}: not UTF-8 text.") from exc
            raise

    @staticmethod
    def _parse(path: Path, limit: int | None) -> _Head:
        last_comment: str | None = None
        header: list[str] | None = None
        header_row = False
        rows: list[list[str]] = []
        sep: str | None = None
        trailing = False

        def split(line: str) -> list[str]:
            return _split(line, sep)

        def comment_names(width: int) -> list[str] | None:
            """The last comment as column names, when it fits rows of *width*."""
            if last_comment is None:
                return None
            names = [_column_name(c) for c in split(last_comment.lstrip("#"))]
            if len(names) == width + 1 and not names[-1]:
                names.pop()
            return names if len(names) == width and all(names) else None

        with open(path, encoding=_ENCODING) as f:
            for lineno, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    if not rows and header is None:
                        last_comment = line
                    continue
                if sep is None and not rows and header is None:
                    sep = "," if "," in line else ("\t" if "\t" in line else None)
                if trailing and line[-1] == ",":
                    line = line[:-1]
                cells = split(line)
                if not rows:
                    closed = sep == "," and len(cells) > 1 and not cells[-1]
                    values = cells[:-1] if closed else cells
                    if header is None and not all(map(_is_number, values)):
                        header = [_column_name(c) for c in cells]
                        header_row = True
                        continue
                    if closed:
                        named = header
                        if named is None:
                            named = comment_names(len(cells)) or comment_names(
                                len(cells) - 1
                            )
                        trailing = _comma_ends_rows(cells, named)
                        if trailing:
                            cells.pop()
                    if header is not None and sep == ",":
                        if len(header) == len(cells) + 1 and not header[-1]:
                            header.pop()
                elif len(cells) != len(rows[0]):
                    raise ValueError(
                        f"{path}:{lineno}: {len(cells)} column(s), expected "
                        f"{len(rows[0])}."
                    )
                rows.append(cells)
                if limit is not None and len(rows) >= limit:
                    break

        if not rows:
            raise ValueError(f"{path}: no data rows.")
        if header is None:
            header = comment_names(len(rows[0]))
        if header is not None and len(header) != len(rows[0]):
            raise ValueError(
                f"{path}: header has {len(header)} name(s) for {len(rows[0])} "
                f"column(s)."
            )
        return _Head(header, rows, sep, header_row, trailing)

    # ------------------------------------------------------------------ access

    def __len__(self) -> int:
        return len(self.array)

    def __getitem__(self, idx: int) -> np.ndarray:
        # Copy, like NPYLoader: the table is a persistent whole-array cache.
        return self.array[idx].copy()

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.array.shape[1:])
