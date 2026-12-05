"""Still images (one encoded image per blob): decoded with Pillow to RGB HWC uint8."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np

from ..core import DataError

if TYPE_CHECKING:
    import numpy.typing as npt


def decode_rgb(data: bytes) -> npt.NDArray[np.uint8]:
    """PNG, JPEG or another Pillow format -> RGB HWC uint8; an image in another mode is an error, not converted."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        if image.mode != "RGB":
            raise DataError(f"a {image.mode} image is not RGB")
        return np.asarray(image).copy()
