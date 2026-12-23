import os
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import numpy as np
import yaml

from .bin_loader import BINLoader
from .csv_loader import CSVLoader
from .img_loader import IMGLoader
from .npy_loader import NPYLoader
from .npys_loader import NPYSLoader
from .pcd_loader import PCDLoader, read_pcd
from .tar_loader import TarImageLoader
from .txt_loader import TXTLoader
from .zarr_loader import ZarrLoader


class _LoaderView(Mapping):
    """``{loader name: loader class}`` for every registered format, built-in and
    plugin -- a read-only view of :mod:`apairo.core.formats`, kept for code
    that looked loaders up here before formats were pluggable."""

    def __getitem__(self, name: str) -> type:
        from apairo.core.formats import find_format

        fmt = find_format(name)
        if fmt is None:
            raise KeyError(name)
        return fmt.loader

    def __iter__(self) -> Iterator[str]:
        from apairo.core.formats import format_names

        return iter(sorted(format_names()))

    def __len__(self) -> int:
        from apairo.core.formats import format_names

        return len(format_names())


str_to_loader: Mapping[str, type] = _LoaderView()


def _load_img(path: Path) -> np.ndarray:
    try:
        from PIL import Image

        return np.array(Image.open(path))
    except ImportError as exc:
        raise ImportError(
            "Loading image files requires Pillow. Install it with: pip install 'apairo[vision]'"
        ) from exc


DERIVED_LOADERS: dict[str, Callable[[Path], np.ndarray]] = {
    "npy": lambda path: np.load(path),
    "bin": lambda path: np.fromfile(path, dtype=np.float32),
    "img": _load_img,
    # No `fields` here: a derived channel is read back whole, in header order.
    "pcd": lambda path: read_pcd(str(path)),
}

__all__ = [
    "IMGLoader",
    "NPYLoader",
    "NPYSLoader",
    "BINLoader",
    "CSVLoader",
    "TXTLoader",
    "ZarrLoader",
    "TarImageLoader",
    "PCDLoader",
    "read_pcd",
    "str_to_loader",
    "DERIVED_LOADERS",
    "loads_timestamps",
    "load_profile",
]


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return not text.strip()
    return True


def load_timestamps(file):
    # atleast_1d: a single-frame channel's timestamps.txt is one line, which
    # np.loadtxt returns as a 0-d scalar -- callers index/iterate it as a 1-d array.
    try:
        clock = np.atleast_1d(np.loadtxt(file))
    except ValueError as exc:
        lines = Path(file).read_text(encoding="utf-8").splitlines()
        bad = next((i for i, ln in enumerate(lines, 1) if not _is_number(ln)), 1)
        shown = lines[bad - 1].strip() if bad <= len(lines) else ""
        raise ValueError(
            f"{file}: line {bad} ('{shown}') is not a number. A clock file lists one "
            f"number per line, in seconds -- not a date-time. Convert it, or "
            f"declare the clock with a `key`."
        ) from exc
    if clock.ndim != 1:
        raise ValueError(
            f"{file} holds {clock.shape[1]} columns: a clock file lists one time "
            f"per line, in seconds. For a table whose clock is one of its "
            f"columns, declare the channel as csv with `key: {{column: ...}}`."
        )
    return clock


def loads_timestamps(keys: list, files: dict) -> dict:
    r"""Load each key's clock from its subdirectory's ``timestamps.txt``.

    The last-resort fallback for a channel with no declared ``key`` /
    ``timestamps_from``: it must have a physical ``timestamps.txt``, else it is an
    error. A channel's clock origin belongs in ``channels.yaml`` (a ``key`` or
    ``timestamps_from``), never hardcoded in this loader."""
    timestamps = {}
    for key in keys:
        if "timestamps.txt" not in os.listdir(files[key]):
            raise ValueError(
                f"No timestamps.txt for '{key}' and no clock declared. Declare its "
                f"clock in channels.yaml (a `key` or `timestamps_from`), or via "
                f"register_channel(..., timestamps_from=...) for a preprocessed channel."
            )
        timestamps[key] = load_timestamps(os.path.join(files[key], "timestamps.txt"))
    return timestamps


def load_profile(profile_path: str | Path) -> dict:
    """Load a YAML loader-profile file (an empty file reads as ``{}``)."""
    with open(profile_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
