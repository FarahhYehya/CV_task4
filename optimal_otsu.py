"""
Project 4 - Person 1
====================
  a) Optimal (iterative) thresholding
  a) Otsu thresholding

Everything is implemented from scratch with NumPy. OpenCV is used only for
loading images, through Person 2's `load_image` helper.

Main functions (what teammates should call)
-------------------------------------------
    optimal_threshold(img)   -> (binary, T)
    otsu_threshold(img)      -> (binary, T)

`img` can be gray (H x W) or color (H x W x 3 BGR, or H x W x 4 with alpha).
Color images are converted to grayscale automatically.
`binary` is a uint8 H x W image: 255 where gray > T, 0 elsewhere.
"""

import numpy as np

from spectral_agglomerative import load_image, to_grayscale, compute_histogram  # noqa: F401

L = 256  # number of gray levels in a uint8 image


# ---------------------------------------------------------------------------
# Input preparation + small helpers
# ---------------------------------------------------------------------------
def _to_uint8_range(img):
    """
    Bring any numeric image into uint8 0..255 without wrapping values around.
      * uint8                     -> unchanged
      * bool                      -> 0 / 255
      * float in [0, 1]           -> multiplied by 255
      * anything in [0, 255]      -> cast
      * anything else (uint16 medical scans, negative values, ...)
                                  -> min-max stretched to 0..255
    The same scaling is used for all channels so colors keep their balance.
    """
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.bool_:
        return img.astype(np.uint8) * 255

    is_float = np.issubdtype(img.dtype, np.floating)
    img = img.astype(np.float64)
    if not np.all(np.isfinite(img)):
        raise ValueError("Image contains NaN or infinite values")

    lo, hi = img.min(), img.max()
    if is_float and lo >= 0 and hi <= 1.0:
        img = img * 255.0                                   # float image in [0, 1]
    elif lo < 0 or hi > 255:
        img = (img - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(img)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def prepare_gray(img):
    """
    Validate the input and return a uint8 H x W grayscale image.
    3-channel (BGR) and 4-channel (BGRA) images are converted automatically.
    """
    img = np.asarray(img)
    if img.size == 0:
        raise ValueError("Image is empty")
    if img.ndim == 3 and img.shape[2] == 1:     # H x W x 1 -> H x W
        img = img[..., 0]
    if img.ndim == 3 and img.shape[2] == 4:     # drop alpha channel
        img = img[..., :3]
    if not (img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 3)):
        raise ValueError(f"Expected a gray (H x W) or color (H x W x 3) image, got shape {img.shape}")

    img = _to_uint8_range(img)
    return to_grayscale(img)                    # no-op for gray, luminance for BGR


def binarize(gray, T):
    """255 where gray > T (object), 0 elsewhere (background)."""
    return ((gray > T) * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Optimal (iterative) thresholding
# ---------------------------------------------------------------------------
def optimal_threshold_value(img, eps=0.5, max_iter=100):
    """
    Iterative optimal thresholding.

      1. Initial guess: the 4 corner pixels are background, every other pixel
         is object. T = midpoint of the two means.
      2. Split the pixels: background = gray <= T, object = gray > T.
      3. T_new = (mean_background + mean_object) / 2
      4. Repeat 2-3 until |T_new - T| < eps (or max_iter iterations).

    Everything is computed from the 256-bin histogram, never pixel by pixel:
    cumulative pixel counts and cumulative gray-level sums give the size and
    mean of "all levels <= k" in O(1) for any k.

    Returns T as a float.
    """
    gray = prepare_gray(img)
    hist = compute_histogram(gray, L).astype(np.int64)
    levels = np.arange(L, dtype=np.int64)
    present = np.flatnonzero(hist)

    # Flat image: only one gray level, nothing to separate.
    if len(present) == 1:
        return float(present[0])

    counts = np.cumsum(hist)            # counts[k] = number of pixels <= k   (exact integers)
    sums = np.cumsum(levels * hist)     # sums[k]   = sum of gray values <= k (exact integers)
    n_total, s_total = counts[-1], sums[-1]

    # 1. Initial guess from the corners.
    corners = gray[[0, 0, -1, -1], [0, -1, 0, -1]].astype(np.float64)
    mu_b = corners.mean()
    n_rest = n_total - 4
    mu_o = (s_total - corners.sum()) / n_rest if n_rest > 0 else gray.mean()
    T = (mu_b + mu_o) / 2.0

    for _ in range(max_iter):
        # 2. Split: background = levels 0..k, object = levels k+1..255
        k = int(np.floor(T))
        n0 = counts[k] if k >= 0 else 0
        n1 = n_total - n0

        # Guard against an empty class (mean would be 0/0). After the first
        # iteration this cannot happen mathematically, but a bad initial
        # guess could cause it, so fall back to the image mean.
        if n0 == 0 or n1 == 0:
            return float(s_total / n_total)

        # 3. Class means and new threshold
        s0 = sums[k]
        mu_b = s0 / n0
        mu_o = (s_total - s0) / n1
        T_new = (mu_b + mu_o) / 2.0

        # 4. Converged?
        if abs(T_new - T) < eps:
            return float(T_new)
        T = T_new

    return float(T)  # max_iter reached (e.g. T oscillating between two values)


def optimal_threshold(img, eps=0.5, max_iter=100):
    """Optimal thresholding. Returns (binary uint8 image, T)."""
    gray = prepare_gray(img)
    T = optimal_threshold_value(gray, eps, max_iter)
    return binarize(gray, T), T


# ---------------------------------------------------------------------------
# Otsu thresholding (fast, vectorized)
# ---------------------------------------------------------------------------
def otsu_threshold_value(img):
    """
    Otsu's method: pick the T that maximises the between-class variance

        sigma_B^2(t) = w0 * w1 * (mu0 - mu1)^2

    Using cumulative sums this simplifies (exactly) to

        sigma_B^2(t) = (mu_T * omega(t) - mu(t))^2 / (omega(t) * (1 - omega(t)))

    with omega(t) = sum_{i<=t} p(i), mu(t) = sum_{i<=t} i*p(i), mu_T = mu(255).
    All 256 candidates are scored at once, no Python loop.

    Thresholds where one class is empty are invalid (0/0). They are detected
    with exact integer pixel counts and given a score of 0, so no NaN / inf
    can ever be produced or win the argmax.

    Returns T as an int. Pixels > T are object.
    """
    gray = prepare_gray(img)
    hist = compute_histogram(gray, L).astype(np.int64)
    present = np.flatnonzero(hist)

    # Flat image: no valid split -> T = that level (everything becomes 0).
    if len(present) == 1:
        return int(present[0])

    counts = np.cumsum(hist)                         # exact integer counts
    valid = (counts > 0) & (counts < counts[-1])     # both classes non-empty

    p = hist / counts[-1]                            # probability of each level
    omega = np.cumsum(p)                             # class-0 weight for every t
    mu = np.cumsum(np.arange(L) * p)                 # cumulative first moment
    mu_T = mu[-1]                                    # mean of the whole image

    sigma_b2 = np.zeros(L)
    w = omega[valid]
    sigma_b2[valid] = (mu_T * w - mu[valid]) ** 2 / (w * (1.0 - w))

    return int(np.argmax(sigma_b2))


def otsu_threshold(img):
    """Otsu thresholding. Returns (binary uint8 image, T)."""
    gray = prepare_gray(img)
    T = otsu_threshold_value(gray)
    return binarize(gray, T), T
