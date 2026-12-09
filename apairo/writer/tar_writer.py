from __future__ import annotations

import tarfile
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import numpy as np


class TarImageWriter:
    """Write image frames to a tar archive.

    Accepts a single image ``(H, W[, C])`` or a batch ``(N, H, W[, C])``.
    The writer only handles tar mechanics; member naming is a dataset
    concern, imposed via ``member_name`` (frame index -> member name).
    When the writer is instantiated generically (e.g. through the
    ``WRITERS`` registry), the integer policy ``<i>.jpg`` is used.

    The full archive is written in one call (sequence-level).
    """

    def __init__(
        self,
        member_name: Callable[[int], str] | None = None,
        quality: int | None = None,
    ) -> None:
        self._member_name = member_name or (lambda i: f"{i}.jpg")
        self._quality = quality

    def write(self, data: np.ndarray, path: Path) -> None:
        """Save *data* as a tar archive of JPEG images at *path*.

        Args:
            data: ``uint8`` array of shape ``(H, W, C)``, ``(H, W)``, or
                ``(N, H, W, C)`` / ``(N, H, W)``. A 3-D array
                whose last axis is 1, 3 or 4 is read as one ``(H, W, C)``
                image: pass a mono stack of width 1, 3 or 4 as
                ``(N, H, W, 1)``.
            path: Destination tar file path (e.g. ``images.tar``).
        """
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Pillow is required for TarImageWriter. "
                "Install with: pip install 'apairo[vision]'"
            ) from exc
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = np.asarray(data)
        if data.dtype != np.uint8:
            # Casting would wrap a 16-bit depth modulo 256 and zero a [0, 1]
            # float image; and JPEG is lossy, so it holds pictures, not values.
            raise TypeError(
                f"TarImageWriter stores uint8 images as JPEG; got {data.dtype}. "
                f"Convert the image yourself, or store values (depth, labels) "
                f"in a lossless format (npys, img as PNG)."
            )
        # (H, W) and (H, W, C) are one image; a 3-D array whose last axis is not
        # a channel count (1, 3, 4) is a stack of mono frames (N, H, W).
        single = data.ndim == 2 or (data.ndim == 3 and data.shape[-1] in (1, 3, 4))
        frames = data[None] if single else data  # → (N, H, W[, C])

        with tarfile.open(str(path), "w") as tf:
            for i, frame in enumerate(frames):
                if frame.ndim == 3 and frame.shape[-1] == 1:
                    frame = frame[..., 0]  # PIL refuses (H, W, 1)
                img = Image.fromarray(frame.astype(np.uint8))
                buf = BytesIO()
                if self._quality is not None:
                    img.save(buf, format="JPEG", quality=self._quality)
                else:
                    img.save(buf, format="JPEG")
                raw = buf.getvalue()
                info = tarfile.TarInfo(name=self._member_name(i))
                info.size = len(raw)
                tf.addfile(info, BytesIO(raw))
