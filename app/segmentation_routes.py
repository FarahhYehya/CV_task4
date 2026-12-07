"""Point b endpoints: k-means, region growing, agglomerative and mean shift segmentation (plan 8.2).

Every endpoint: upload an image (field "file") + the settings as form fields
(same names and defaults as the C++/Python function) -> JSON with two base64 PNG images:
  segmented: every pixel painted with its cluster's color
  labels   : every cluster in a random color (random_color_labels), unassigned pixels black (decision 8.4)
plus the cluster swatches (cluster_colors):
  clusters  : [{color, label_color, fraction}, ...], biggest cluster first
  unassigned: share of pixels in no cluster (only region growing has any)

K-means and agglomerative run the C++ or the Python code (app/implementation.py);
region growing, mean shift and random_color_labels are C++ only.
"""

import json

import numpy as np
import project4
from fastapi import APIRouter, File, Form, UploadFile

from app import implementation
from app.image_codec import decode_image, encode_png_base64

# The C++ functions take 32-bit int settings (and a 64-bit unsigned seed). A bigger number would make
# pybind11 raise TypeError (-> 500), so every number field is limited to what C++ accepts (outside -> 422).
MAX_INT = 2**31 - 1
MAX_SEED = 2**64 - 1

router = APIRouter(prefix="/api/segment", tags=["segmentation (point b)"])


def bgr_to_hex(color) -> str:
    """One BGR (or gray) pixel -> "#rrggbb", the format the browser uses."""
    values = [int(v) for v in np.atleast_1d(color)]
    b, g, r = values if len(values) == 3 else values * 3  # gray -> the same value 3 times
    return f"#{r:02x}{g:02x}{b:02x}"


def cluster_colors(segmented: np.ndarray, labels: np.ndarray, label_image: np.ndarray) -> dict:
    """The swatches under the images: every cluster's color and share of the pixels, biggest cluster first.

    color      : the cluster's color in the segmented image (the mean color of its pixels)
    label_color: its random color in the labels image, so a swatch can be matched to that image
    fraction   : its share of all pixels (0..1)
    unassigned : share of pixels in no cluster (region growing leaves unreached pixels at -1)
    """
    flat_labels = labels.ravel()
    flat_segmented = segmented.reshape(flat_labels.size, -1)
    flat_label_image = label_image.reshape(flat_labels.size, -1)

    ids, first_pixel, counts = np.unique(flat_labels, return_index=True, return_counts=True)
    clusters = [
        {
            "color": bgr_to_hex(flat_segmented[pixel]),
            "label_color": bgr_to_hex(flat_label_image[pixel]),
            "fraction": count / flat_labels.size,
        }
        for cluster_id, pixel, count in zip(ids, first_pixel, counts)
        if cluster_id >= 0
    ]
    clusters.sort(key=lambda cluster: cluster["fraction"], reverse=True)
    unassigned = int(np.count_nonzero(flat_labels < 0)) / flat_labels.size
    return {"clusters": clusters, "unassigned": unassigned}


def segmentation_response(segmented, labels) -> dict:
    """The same JSON for every segmentation method."""
    segmented = np.asarray(segmented)
    labels = np.asarray(labels)
    label_image = np.asarray(project4.segmentation.random_color_labels(labels))
    return {
        "segmented": encode_png_base64(segmented),
        "labels": encode_png_base64(label_image),
        **cluster_colors(segmented, labels, label_image),
    }


def parse_seeds(seeds: str | None) -> list[tuple[int, int]] | None:
    """The seeds form field: a JSON list of [x, y] points, e.g. "[[10, 20], [100, 50]]".
    Empty or "[]" = automatic seeds.

    Raises ValueError (-> 400) when the text is not such a list.
    """
    if not seeds:
        return None
    points = json.loads(seeds)  # bad JSON -> json.JSONDecodeError, which is a ValueError
    if not isinstance(points, list) or not all(
        isinstance(point, list) and len(point) == 2 and all(type(value) is int for value in point)  # not bool
        for point in points
    ):
        raise ValueError('seeds must be a JSON list of [x, y] integer points, e.g. "[[10, 20], [100, 50]]"')
    if not all(0 <= value <= MAX_INT for point in points for value in point):
        raise ValueError("every seed (x, y) must be inside the image")  # too big for C++ int: outside anyway
    return [(x, y) for x, y in points]


@router.post("/kmeans")
def kmeans(
    file: UploadFile = File(...),
    k: int = Form(4, ge=1, le=MAX_INT),
    n_init: int = Form(5, ge=1, le=MAX_INT),
    max_iter: int = Form(100, ge=0, le=MAX_INT),
    tol: float = Form(0.01),
    seed: int = Form(0, ge=0, le=MAX_SEED),
) -> dict:
    """K-means on the pixel colors. labels: 0 = the darkest cluster."""
    img = decode_image(file.file.read())
    segmented, labels = implementation.kmeans_segmentation(img, k, n_init, max_iter, tol, seed)
    return segmentation_response(segmented, labels)


@router.post("/region-growing")
def region_growing(
    file: UploadFile = File(...),
    T: float = Form(20.0),
    connectivity: int = Form(4, ge=4, le=8),
    n_peaks: int = Form(3, ge=1, le=MAX_INT),
    seeds: str | None = Form(None),
) -> dict:
    """Region growing from seed pixels. T in gray levels; connectivity 4 or 8; seeds = JSON [[x, y], ...] or empty."""
    img = decode_image(file.file.read())
    segmented, labels = project4.segmentation.region_growing_segmentation(
        img, T, connectivity, n_peaks, parse_seeds(seeds)
    )
    return segmentation_response(segmented, labels)


@router.post("/agglomerative")
def agglomerative(
    file: UploadFile = File(...),
    n_clusters: int = Form(5, ge=1, le=MAX_INT),
    linkage: str = Form("ward"),
    bins_per_channel: int = Form(8, ge=1, le=256),
) -> dict:
    """Agglomerative clustering. linkage: single, complete, average, centroid or ward."""
    img = decode_image(file.file.read())
    segmented, labels = implementation.agglomerative_segmentation(img, n_clusters, linkage, bins_per_channel)
    return segmentation_response(segmented, labels)


@router.post("/mean-shift")
def mean_shift(
    file: UploadFile = File(...),
    bandwidth: float = Form(30.0),
    bins_per_channel: int = Form(16, ge=1, le=256),
    eps: float = Form(0.5),
) -> dict:
    """Mean shift (flat window on the colors). bandwidth and eps in gray levels."""
    img = decode_image(file.file.read())
    segmented, labels = project4.segmentation.mean_shift_segmentation(img, bandwidth, bins_per_channel, eps)
    return segmentation_response(segmented, labels)
