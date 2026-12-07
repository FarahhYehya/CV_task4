"""Uploaded file bytes <-> numpy images. The only place the API touches OpenCV (B4)."""

import base64

import cv2
import numpy as np


def decode_image(data: bytes) -> np.ndarray:
    """Uploaded bytes -> BGR uint8 image (H, W, 3).

    Raises ValueError (-> 400) when the bytes are not an image.
    """
    if not data:
        raise ValueError("The uploaded file is empty.")

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("The uploaded file is not a valid image.")
    return img


def encode_png_base64(img: np.ndarray) -> str:
    """Image -> PNG bytes -> base64 text, so it can be put inside a JSON response."""
    ok, png = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed.")  # not the user's fault -> 500
    return base64.b64encode(png.tobytes()).decode("ascii")
