"""
Project 4 - Person 2
====================
  a) Spectral (multi-level) thresholding  -> more than 2 modes / classes
  b) Agglomerative clustering segmentation -> gray or color images

Everything is implemented from scratch with NumPy.
OpenCV is used ONLY to load images (see `load_image`).

Main functions (what teammates should call)
-------------------------------------------
    load_image(path, gray=False)
    spectral_threshold(gray, n_classes=3)                -> (segmented, thresholds)
    local_spectral_threshold(gray, n_classes=3, ...)     -> segmented
    agglomerative_segmentation(img, n_clusters=5, ...)   -> (segmented, labels)

All functions take/return uint8 NumPy arrays (H x W for gray, H x W x 3 BGR for color).
"""

import numpy as np
import cv2  # used only inside load_image()


# ---------------------------------------------------------------------------
# I/O + small helpers
# ---------------------------------------------------------------------------
def load_image(path, gray=False):
    """Load an image with OpenCV (the only OpenCV call in this file)."""
    flag = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    img = cv2.imread(path, flag)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def to_grayscale(img):
    """BGR -> gray using the standard luminance weights (from scratch)."""
    if img.ndim == 2:
        return img.astype(np.uint8)
    b = img[..., 0].astype(np.float64)
    g = img[..., 1].astype(np.float64)
    r = img[..., 2].astype(np.float64)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def compute_histogram(gray, levels=256):
    """Histogram of a uint8 image (count of every gray level)."""
    return np.bincount(gray.ravel(), minlength=levels).astype(np.float64)


# ---------------------------------------------------------------------------
# a) Spectral / multi-level thresholding
# ---------------------------------------------------------------------------
def spectral_thresholds(gray, n_classes=3):
    """
    Find (n_classes - 1) thresholds that split the histogram into n_classes
    modes by MAXIMISING the between-class variance (multi-level Otsu).

        sigma_B^2 = sum_k  w_k * mu_k^2  -  mu_T^2

    mu_T is constant, so we maximise  sum_k  S_k^2 / w_k  where for class k
    w_k = sum p(i)  and  S_k = sum i*p(i).  The terms are additive over
    classes, so the exact optimum is found with dynamic programming in
    O(n_classes * 256^2) instead of brute force O(256^(n_classes-1)).

    Returns a sorted list of thresholds. Pixel value v belongs to class
    c = number of thresholds t with v > t.
    """
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2")
    gray = to_grayscale(gray)
    L = 256
    p = compute_histogram(gray, L)
    p /= p.sum()
    levels = np.arange(L, dtype=np.float64)

    # cumulative sums with a leading 0 so that segment [a, b] is P[b+1]-P[a]
    P = np.concatenate(([0.0], np.cumsum(p)))
    S = np.concatenate(([0.0], np.cumsum(levels * p)))

    # cost[a, b] = S_ab^2 / w_ab for the segment of gray levels a..b
    a_idx = np.arange(L)[:, None]
    b_idx = np.arange(L)[None, :]
    w = P[b_idx + 1] - P[a_idx]
    s = S[b_idx + 1] - S[a_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = np.where(w > 1e-12, s * s / w, 0.0)
    cost[a_idx > b_idx] = -np.inf  # invalid segments

    # dp[m][b] = best score for splitting levels 0..b into (m+1) classes
    dp = np.full((n_classes, L), -np.inf)
    back = np.zeros((n_classes, L), dtype=np.int64)
    dp[0] = cost[0]

    for m in range(1, n_classes):
        # candidate[j, b] = dp[m-1][j] + cost[j+1, b]   (last class = j+1..b)
        cand = np.full((L, L), -np.inf)
        cand[:-1, :] = dp[m - 1][:-1, None] + cost[1:, :]
        back[m] = np.argmax(cand, axis=0)
        dp[m] = cand[back[m], np.arange(L)]

    # backtrack the thresholds from the last level
    thresholds = []
    b = L - 1
    for m in range(n_classes - 1, 0, -1):
        j = int(back[m, b])
        thresholds.append(j)
        b = j
    return sorted(thresholds)


def apply_thresholds(gray, thresholds):
    """Label image: class index (0..len(thresholds)) of every pixel."""
    gray = to_grayscale(gray)
    labels = np.zeros(gray.shape, dtype=np.int32)
    for t in thresholds:
        labels += (gray > t)
    return labels


def labels_to_gray(labels, n_classes):
    """Map class labels 0..n-1 to evenly spaced gray levels 0..255."""
    if n_classes <= 1:
        return np.zeros(labels.shape, dtype=np.uint8)
    lut = np.round(np.linspace(0, 255, n_classes)).astype(np.uint8)
    return lut[labels]


def spectral_threshold(gray, n_classes=3):
    """
    Global spectral thresholding.
    Returns (segmented uint8 image with n_classes gray levels, thresholds).
    """
    gray = to_grayscale(gray)
    thresholds = spectral_thresholds(gray, n_classes)
    labels = apply_thresholds(gray, thresholds)
    return labels_to_gray(labels, n_classes), thresholds


def local_spectral_threshold(gray, n_classes=3, block_size=64, min_std=10.0,
                             max_shift=30):
    """
    Local (block-wise) spectral thresholding.
    The image is split into block_size x block_size tiles; each tile gets its
    own thresholds.
      * Flat tiles (std < min_std) don't contain n_classes modes, so they use
        the global thresholds instead of splitting noise.
      * A tile that only contains some of the modes would otherwise be forced
        into n_classes anyway, which gives blocky artifacts. To prevent that,
        each local threshold may move at most `max_shift` gray levels away
        from the matching global threshold (max_shift=None -> no limit).
    """
    gray = to_grayscale(gray)
    h, w = gray.shape
    global_t = spectral_thresholds(gray, n_classes)
    labels = np.zeros((h, w), dtype=np.int32)

    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            block = gray[y:y + block_size, x:x + block_size]
            if block.std() < min_std or len(np.unique(block)) < n_classes:
                t = global_t
            else:
                t = spectral_thresholds(block, n_classes)
                if max_shift is not None:
                    t = sorted(int(np.clip(tl, tg - max_shift, tg + max_shift))
                               for tl, tg in zip(t, global_t))
            labels[y:y + block_size, x:x + block_size] = apply_thresholds(block, t)

    return labels_to_gray(labels, n_classes)


# ---------------------------------------------------------------------------
# b) Agglomerative clustering segmentation
# ---------------------------------------------------------------------------
def _initial_clusters(img, bins_per_channel):
    """
    Pixel-level agglomerative clustering is O(N^2) memory (impossible for
    ~100k pixels), so we start from small initial clusters:
      * gray  : every distinct gray level is one cluster (exact, <= 256)
      * color : quantise each channel into `bins_per_channel` bins and treat
                every occupied color cube as one cluster (<= bins^3)
    Every initial cluster keeps its pixel count and mean feature vector,
    so the merging below is weighted exactly as if done on the pixels.
    """
    feats = img.reshape(-1, 1 if img.ndim == 2 else img.shape[2]).astype(np.float64)
    if img.ndim == 2:
        codes = img.ravel().astype(np.int64)
    else:
        q = (img.reshape(-1, img.shape[2]).astype(np.int64) * bins_per_channel) // 256
        codes = np.zeros(q.shape[0], dtype=np.int64)
        for c in range(q.shape[1]):
            codes = codes * bins_per_channel + q[:, c]

    uniq, inverse, counts = np.unique(codes, return_inverse=True, return_counts=True)
    n0 = len(uniq)
    means = np.zeros((n0, feats.shape[1]))
    for c in range(feats.shape[1]):
        means[:, c] = np.bincount(inverse, weights=feats[:, c], minlength=n0) / counts
    return feats, inverse.ravel(), counts.astype(np.float64), means


def _pairwise_distances(means, counts, linkage):
    diff = means[:, None, :] - means[None, :, :]
    sq = np.sum(diff * diff, axis=2)
    if linkage == "ward":
        n = counts
        return (n[:, None] * n[None, :] / (n[:, None] + n[None, :])) * sq
    if linkage == "centroid":
        return sq
    return np.sqrt(sq)  # single / complete / average use Euclidean distance


def agglomerative_clustering(means, counts, n_clusters, linkage="ward"):
    """
    Bottom-up hierarchical clustering of weighted points.
    Start with every point as a cluster and repeatedly merge the two closest
    clusters until n_clusters remain.

    linkage:
        'single'   -> min distance between members
        'complete' -> max distance between members
        'average'  -> size-weighted mean distance between members
        'centroid' -> distance between cluster means
        'ward'     -> increase in within-cluster sum of squares (default)

    Distances are updated after each merge with the Lance-Williams formulas
    (single/complete/average) or recomputed from the merged mean (centroid/
    ward), so nothing is ever recomputed from scratch.

    Returns an array mapping every input point -> cluster id (0..n_clusters-1).
    """
    linkage = linkage.lower()
    if linkage not in ("single", "complete", "average", "centroid", "ward"):
        raise ValueError(f"Unknown linkage '{linkage}'")

    n0 = len(counts)
    means = means.astype(np.float64).copy()
    counts = counts.astype(np.float64).copy()
    D = _pairwise_distances(means, counts, linkage)
    np.fill_diagonal(D, np.inf)

    assign = np.arange(n0)          # point -> current cluster representative
    alive = np.ones(n0, dtype=bool)
    n_alive = n0

    while n_alive > n_clusters:
        flat = np.argmin(D)
        i, j = divmod(int(flat), n0)
        if i > j:
            i, j = j, i
        ni, nj = counts[i], counts[j]

        # --- update distances from the new cluster (stored in i) to all k
        if linkage == "single":
            new = np.minimum(D[i], D[j])
        elif linkage == "complete":
            new = np.maximum(D[i], D[j])
        elif linkage == "average":
            new = (ni * D[i] + nj * D[j]) / (ni + nj)
        else:  # centroid / ward: recompute from the merged mean
            means[i] = (ni * means[i] + nj * means[j]) / (ni + nj)
            diff = means - means[i]
            sq = np.sum(diff * diff, axis=1)
            if linkage == "ward":
                new = (counts * (ni + nj) / (counts + ni + nj)) * sq
            else:
                new = sq

        counts[i] = ni + nj
        new[~alive] = np.inf
        new[i] = np.inf
        new[j] = np.inf
        D[i, :] = new
        D[:, i] = new
        D[j, :] = np.inf            # kill cluster j
        D[:, j] = np.inf
        alive[j] = False
        assign[assign == j] = i
        n_alive -= 1

    # relabel representatives to 0..n_clusters-1
    _, labels = np.unique(assign, return_inverse=True)
    return labels.ravel()


def agglomerative_segmentation(img, n_clusters=5, linkage="ward", bins_per_channel=8):
    """
    Unsupervised segmentation with agglomerative clustering on pixel
    intensity (gray) or color (BGR).

    Returns
    -------
    segmented : uint8 image, same shape as input, every pixel replaced by the
                mean intensity/color of its cluster
    labels    : int32 H x W map of cluster ids (0..n_clusters-1)
    """
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]

    # a gray image stored as 3 identical channels -> cluster it as gray
    # (256 exact levels instead of coarse color bins), then restack
    if img.ndim == 3 and img.shape[2] == 3 and \
            np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 1], img[..., 2]):
        seg, labels = agglomerative_segmentation(img[..., 0], n_clusters, linkage, bins_per_channel)
        return np.repeat(seg[..., None], 3, axis=2), labels
    if img.ndim == 3 and img.shape[2] == 4:  # drop alpha channel
        img = img[..., :3]

    feats, inverse, counts, means = _initial_clusters(img, bins_per_channel)
    k = min(n_clusters, len(counts))
    cluster_of_initial = agglomerative_clustering(means, counts, k, linkage)
    labels = cluster_of_initial[inverse]

    # color every cluster with the true mean of its pixels
    seg = np.zeros_like(feats)
    for c in range(feats.shape[1]):
        sums = np.bincount(labels, weights=feats[:, c], minlength=k)
        cnt = np.bincount(labels, minlength=k)
        seg[:, c] = (sums / np.maximum(cnt, 1))[labels]

    segmented = np.clip(np.round(seg), 0, 255).astype(np.uint8).reshape(img.shape)
    return segmented, labels.reshape(h, w).astype(np.int32)


def random_color_labels(labels, seed=0):
    """Helper for display: give every cluster a distinct random color (BGR)."""
    rng = np.random.default_rng(seed)
    palette = rng.integers(40, 256, size=(labels.max() + 1, 3)).astype(np.uint8)
    return palette[labels]
