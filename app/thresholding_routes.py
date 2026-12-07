"""Point a endpoints: optimal, otsu, spectral and local thresholding (plan 8.2).

Every endpoint: upload an image (field "file") + the settings as form fields
(same names and defaults as the C++/Python function) -> JSON with base64 PNG images and numbers in gray levels.
"""

import project4
from fastapi import APIRouter, File, Form, UploadFile

from app.image_codec import decode_image, encode_png_base64

router = APIRouter(prefix="/api/threshold", tags=["thresholding (point a)"])


@router.post("/optimal")
def optimal(file: UploadFile = File(...), eps: float = Form(0.5), max_iter: int = Form(100)) -> dict:
    """Optimal (iterative) thresholding -> the binary image + T."""
    img = decode_image(file.file.read())
    binary, T = project4.thresholding.optimal_threshold(img, eps, max_iter)
    return {"binary": encode_png_base64(binary), "T": T}


@router.post("/otsu")
def otsu(file: UploadFile = File(...)) -> dict:
    """Otsu thresholding -> the binary image + T."""
    img = decode_image(file.file.read())
    binary, T = project4.thresholding.otsu_threshold(img)
    return {"binary": encode_png_base64(binary), "T": T}


@router.post("/spectral")
def spectral(file: UploadFile = File(...), n_classes: int = Form(3)) -> dict:
    """Spectral (multi-level) thresholding -> the image with n_classes gray levels + the thresholds."""
    img = decode_image(file.file.read())
    segmented, thresholds = project4.thresholding.spectral_threshold(img, n_classes)
    return {"segmented": encode_png_base64(segmented), "thresholds": thresholds}


@router.post("/local")
def local(
    file: UploadFile = File(...),
    block_size: int = Form(64),
    method: str = Form("otsu"),
    n_classes: int = Form(3),
) -> dict:
    """Local (block) thresholding -> the image + every block's threshold(s).

    thresholds[block_row][block_col] = the list of that block's threshold(s).
    """
    img = decode_image(file.file.read())
    segmented, thresholds = project4.thresholding.local_threshold(img, block_size, method, n_classes)
    return {"segmented": encode_png_base64(segmented), "thresholds": thresholds.tolist()}
