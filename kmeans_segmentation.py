"""
Project 4 - Person 1
====================
  b) Unsupervised segmentation with k-means clustering (gray or color images)

Everything is implemented from scratch with NumPy. OpenCV is used only for
loading images, through Person 2's `load_image` helper.

Main functions (what teammates should call)
-------------------------------------------
    kmeans_segmentation(img, k=4)   -> (segmented, labels)
    kmeans(features, k, weights)    -> (labels, centers, inertia, n_iter)

`img` can be gray (H x W) or color (H x W x 3 BGR, or H x W x 4 with alpha).
`segmented` has the same shape as the input with every pixel replaced by the
mean color of its cluster; `labels` is an H x W map of cluster ids, ordered
from the darkest cluster (0) to the brightest (k - 1).
"""

import numpy as np

from spectral_agglomerative import load_image, random_color_labels  # noqa: F401
from optimal_otsu import _to_uint8_range


# ---------------------------------------------------------------------------
# Core k-means on weighted points
# ---------------------------------------------------------------------------
def _sq_distances(points, centers, points_sq=None):
    """
    (N, k) squared Euclidean distances, using |x - c|^2 = |x|^2 - 2 x.c + |c|^2
    so the heavy part is one matrix multiply (fast BLAS) and memory is O(N * k).
    `points_sq` (= |x|^2 per point) can be passed in to avoid recomputing it.
    """
    if points_sq is None:
        points_sq = np.einsum("ij,ij->i", points, points)
    d = points @ centers.T            # all in place: no extra N x k temporaries
    d *= -2.0
    d += points_sq[:, None]
    d += np.einsum("ij,ij->i", centers, centers)[None, :]
    np.maximum(d, 0.0, out=d)         # remove tiny negative values from rounding
    return d


def _kmeans_pp_init(points, weights, k, rng, points_sq):
    """
    Greedy k-means++ initialisation.
    The first center is a random point (chosen with probability ~ weight).
    For every next center, a few candidates are sampled with probability
    proportional to weight * D^2 (D = distance to the closest center chosen so
    far), and the candidate that lowers the total weighted D^2 the most is
    kept. Far-away points are likely picks, so the starting centers are spread
    over the data, and the greedy choice avoids unlucky picks.
    """
    n = points.shape[0]
    n_trials = 2 + int(np.log(k))
    centers = np.empty((k, points.shape[1]))
    centers[0] = points[rng.choice(n, p=weights / weights.sum())]
    closest = _sq_distances(points, centers[:1], points_sq)[:, 0]
    for j in range(1, k):
        prob = weights * closest
        total = prob.sum()
        if total <= 0:                        # all points already sit on a center
            centers[j] = points[rng.integers(n)]
            continue
        cand = rng.choice(n, size=n_trials, p=prob / total)
        d_cand = np.minimum(closest[:, None], _sq_distances(points, points[cand], points_sq))
        best = int(np.argmin(weights @ d_cand))
        centers[j] = points[cand[best]]
        closest = d_cand[:, best]
    return centers


def _weighted_means(points, weights, labels, k):
    """Weighted mean of every cluster. Returns (means, cluster weights)."""
    cw = np.bincount(labels, weights=weights, minlength=k)
    means = np.zeros((k, points.shape[1]))
    for c in range(points.shape[1]):
        means[:, c] = np.bincount(labels, weights=weights * points[:, c], minlength=k)
    nonzero = cw > 0
    means[nonzero] /= cw[nonzero, None]
    return means, cw


def kmeans(features, k, weights=None, n_init=5, max_iter=100, tol=1e-2, seed=0,
           sample_size=20000):
    """
    Lloyd's k-means on (optionally weighted) points.

        1. Initialise k centers with (greedy) k-means++.
        2. Assign every point to its nearest center.
        3. Move every center to the (weighted) mean of its points.
        4. Repeat 2-3 until no label changes, or no center moves more than
           `tol` (in gray levels), or `max_iter` iterations.

    k-means only finds a local minimum that depends on the start, so it is run
    `n_init` times from different starts and the run with the lowest inertia
    is kept (the same idea as OpenCV's `attempts`).
    For large inputs (more than `sample_size` points) the `n_init` runs are
    done on a random weighted sample of `sample_size` points, which is enough
    to tell a good start from a bad one; only the best one is then refined on
    all the points. This keeps the cost close to a single full run.

    A point with weight w counts exactly like w identical points, which lets
    `kmeans_segmentation` cluster each distinct color once instead of every
    pixel. If a cluster becomes empty, its center is moved to the point that
    is currently worst fitted (largest weighted distance to its center).

    Parameters
    ----------
    features : (N, d) array
    k        : number of clusters (1 <= k <= number of distinct points)
    weights  : (N,) array of positive weights, default all ones
    n_init   : number of runs from different starts (best one is returned)
    sample_size : above this many points, the restarts run on a sample

    Returns
    -------
    labels  : (N,) int array, cluster id of every point
    centers : (k, d) float array, the cluster means
    inertia : float, sum of weighted squared distances to the centers
    n_iter  : int, iterations used by the returned run
    """
    X = np.asarray(features, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    n = X.shape[0]
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and the number of points ({n}), got {k}")
    if n_init < 1:
        raise ValueError(f"n_init must be >= 1, got {n_init}")

    rng = np.random.default_rng(seed)
    X_sq = np.einsum("ij,ij->i", X, X)

    def best_of(P, Pw, P_sq):
        best = None
        for _ in range(n_init):
            result = _lloyd(P, Pw, k, P_sq, rng, max_iter, tol)
            if best is None or result[2] < best[2]:
                best = result
        return best

    if n_init == 1 or n <= sample_size:
        return best_of(X, w, X_sq)

    # Large input: choose the best start on a sample, then refine it on all points.
    # Sampling points with probability ~ weight is the same as sampling pixels.
    idx, cnt = np.unique(rng.choice(n, size=sample_size, p=w / w.sum()), return_counts=True)
    if len(idx) < k:                                   # sample too poor: do it the slow way
        return best_of(X, w, X_sq)
    S = X[idx]
    start = best_of(S, cnt.astype(np.float64), X_sq[idx])[1]
    return _lloyd(X, w, k, X_sq, rng, max_iter, tol, init=start)


def _lloyd(X, w, k, X_sq, rng, max_iter, tol, init=None):
    """
    One k-means run (steps 1-4 of `kmeans`), from k-means++ or from the given
    `init` centers. Returns (labels, centers, inertia, n_iter).
    """
    n = X.shape[0]
    centers = _kmeans_pp_init(X, w, k, rng, X_sq) if init is None else np.array(init, dtype=np.float64)
    labels = np.full(n, -1)

    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        dist = _sq_distances(X, centers, X_sq)
        new_labels = np.argmin(dist, axis=1)
        new_centers, cw = _weighted_means(X, w, new_labels, k)

        # Empty clusters: re-seed each at the currently worst-fitted point.
        empty = np.flatnonzero(cw == 0)
        if len(empty):
            cost = w * dist[np.arange(n), new_labels]
            for c in empty:
                far = int(np.argmax(cost))
                new_centers[c] = X[far]
                new_labels[far] = c
                cost[far] = -1.0
            new_centers, _ = _weighted_means(X, w, new_labels, k)

        shift = np.max(np.linalg.norm(new_centers - centers, axis=1))
        unchanged = np.array_equal(new_labels, labels)
        centers, labels = new_centers, new_labels
        if unchanged or shift < tol:
            break

    # Final assignment to the final centers, and centers = exact means of it.
    labels = np.argmin(_sq_distances(X, centers, X_sq), axis=1)
    centers, _ = _weighted_means(X, w, labels, k)
    inertia = float(np.sum(w * np.sum((X - centers[labels]) ** 2, axis=1)))
    return labels, centers, inertia, n_iter


# ---------------------------------------------------------------------------
# Image segmentation
# ---------------------------------------------------------------------------
def _prepare_image(img):
    """
    Validate and normalise the input. Returns (uint8 image, is_gray, restack)
    where restack=True means the input was gray stored as 3 equal channels:
    it is clustered as gray (exact and faster) and restacked to 3 channels.
    """
    img = np.asarray(img)
    if img.size == 0:
        raise ValueError("Image is empty")
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    if not (img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 3)):
        raise ValueError(f"Expected a gray (H x W) or color (H x W x 3) image, got shape {img.shape}")

    img = _to_uint8_range(img)
    if img.ndim == 3 and np.array_equal(img[..., 0], img[..., 1]) \
            and np.array_equal(img[..., 1], img[..., 2]):
        return img[..., 0], True, True
    return img, img.ndim == 2, False


def kmeans_segmentation(img, k=4, n_init=5, max_iter=100, tol=1e-2, seed=0):
    """
    Unsupervised segmentation: cluster the pixels by intensity (gray) or by
    BGR color with k-means.

    Pixels with exactly the same color always end up in the same cluster, so
    the distinct colors are clustered once, weighted by how many pixels have
    them. This gives exactly the same result as clustering every pixel, but
    is much faster (a gray image has at most 256 distinct values).

    If the image has fewer than k distinct colors, k is reduced to that number
    (more clusters than colors is impossible).

    Parameters
    ----------
    img      : gray or color image (see module docstring)
    k        : number of clusters (segments)
    n_init   : k-means runs from different starts; the best is kept
    max_iter : maximum iterations per run
    tol      : stop when no center moves more than this many gray levels
    seed     : random seed, so the same call always gives the same result

    Returns
    -------
    segmented : uint8 image, same shape as the input (3 channels for color),
                every pixel replaced by the mean color of its cluster
    labels    : int32 H x W map of cluster ids, 0 = darkest cluster
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")

    img, is_gray, restack = _prepare_image(img)
    h, w = img.shape[:2]

    # One code per pixel: the gray value, or B*65536 + G*256 + R.
    if is_gray:
        codes = img.ravel().astype(np.int64)
    else:
        px = img.reshape(-1, 3).astype(np.int64)
        codes = (px[:, 0] << 16) | (px[:, 1] << 8) | px[:, 2]
    uniq, inverse, counts = np.unique(codes, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()

    if is_gray:
        points = uniq[:, None].astype(np.float64)
    else:
        points = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], axis=1).astype(np.float64)

    k_eff = min(int(k), len(uniq))
    labels_u, centers, _, _ = kmeans(points, k_eff, counts, n_init, max_iter, tol, seed)

    # Order clusters from darkest to brightest so labels are easy to read.
    brightness = centers[:, 0] if is_gray else centers @ np.array([0.114, 0.587, 0.299])
    order = np.argsort(brightness, kind="stable")
    rank = np.empty(k_eff, dtype=np.int64)
    rank[order] = np.arange(k_eff)
    labels_u = rank[labels_u]
    centers = centers[order]

    labels = labels_u[inverse].reshape(h, w).astype(np.int32)
    colors = np.clip(np.round(centers), 0, 255).astype(np.uint8)
    segmented = colors[labels] if not is_gray else colors[labels, 0]
    if restack:
        segmented = np.repeat(segmented[..., None], 3, axis=2)
    return segmented, labels
