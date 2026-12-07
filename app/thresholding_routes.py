"""Point a endpoints: optimal, otsu, spectral and local thresholding (plan 8.2).

Every endpoint: upload an image (field "file") + the settings as form fields
(same names and defaults as the C++/Python function) -> JSON with base64 PNG images and numbers in gray levels.
Every response also has "histogram": the pixel count of every gray level 0..255 of the whole image (D33).

Optimal, otsu and spectral run the C++ or the Python code (app/implementation.py); local is C++ only.
"""

import numpy as np
import project4
from fastapi import APIRouter, File, Form, UploadFile

from app import implementation
from app.image_codec import decode_image, encode_png_base64

router = APIRouter(prefix="/api/threshold", tags=["thresholding (point a)"])


def histogram_of(img: np.ndarray) -> list[int]:
    """The gray histogram of the whole image: 256 pixel counts (index = gray level).

    int() for every count: Python's compute_histogram returns float64 counts, C++ returns ints (G2).
    """
    histogram = implementation.compute_histogram(implementation.to_grayscale(img))
    return [int(count) for count in histogram]


@router.post("/optimal")
def optimal(file: UploadFile = File(...), eps: float = Form(0.5), max_iter: int = Form(100)) -> dict:
    """Optimal (iterative) thresholding -> the binary image + T."""
    img = decode_image(file.file.read())
    binary, T = implementation.optimal_threshold(img, eps, max_iter)
    return {"binary": encode_png_base64(binary), "T": T, "histogram": histogram_of(img)}


@router.post("/otsu")
def otsu(file: UploadFile = File(...)) -> dict:
    """Otsu thresholding -> the binary image + T."""
    img = decode_image(file.file.read())
    binary, T = implementation.otsu_threshold(img)
    return {"binary": encode_png_base64(binary), "T": T, "histogram": histogram_of(img)}


@router.post("/spectral")
def spectral(file: UploadFile = File(...), n_classes: int = Form(3)) -> dict:
    """Spectral (multi-level) thresholding -> the image with n_classes gray levels + the thresholds."""
    img = decode_image(file.file.read())
    segmented, thresholds = implementation.spectral_threshold(img, n_classes)
    return {"segmented": encode_png_base64(segmented), "thresholds": thresholds, "histogram": histogram_of(img)}


@router.post("/local")
def local(
    file: UploadFile = File(...),
    block_size: int = Form(64),
    method: str = Form("otsu"),
    n_classes: int = Form(3),
    min_std: float = Form(0.0, ge=0),
) -> dict:
    """Local (block) thresholding -> the image + every block's threshold(s).

    thresholds[block_row][block_col] = the list of that block's threshold(s).
    min_std (gray levels): a block whose std <= min_std uses the whole image's threshold(s) (D31).
    """
    img = decode_image(file.file.read())
    segmented, thresholds = project4.thresholding.local_threshold(img, block_size, method, n_classes, min_std)
    return {
        "segmented": encode_png_base64(segmented),
        "thresholds": thresholds.tolist(),
        "histogram": histogram_of(img),
    }
