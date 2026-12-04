"""
Tests for Person 1: optimal + Otsu thresholding (optimal_otsu.py).

Run:  python test_optimal_otsu.py

OpenCV's Otsu is used here ONLY as a reference to compare against; the
implementation itself does not use it.
"""

import sys
import time
import warnings
from pathlib import Path

warnings.simplefilter("error")  # any RuntimeWarning (0/0, overflow, NaN) fails the run

import numpy as np
import cv2

from optimal_otsu import (load_image, to_grayscale, prepare_gray, binarize,
                          optimal_threshold, optimal_threshold_value,
                          otsu_threshold, otsu_threshold_value)
from spectral_agglomerative import spectral_thresholds

ROOT = Path(__file__).resolve().parent
SAMPLES = ["brain_mri", "chest_ct", "girl", "sphinx"]
rng = np.random.default_rng(42)
results = {"pass": 0, "fail": 0}


def check(name, cond, extra=""):
    results["pass" if cond else "fail"] += 1
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")


def sample(name):
    return load_image(str(ROOT / "sample_images" / f"{name}.png"))


# ---------------------------------------------------------------------------
# Slow, straightforward reference implementations
# ---------------------------------------------------------------------------
def otsu_bruteforce(gray):
    """The 'normal' Otsu: loop over every t and re-sum each class."""
    hist = np.bincount(gray.ravel(), minlength=256)
    p = hist / hist.sum()
    levels = np.arange(256)
    best, best_T = -1.0, 0
    for t in range(256):
        if hist[:t + 1].sum() == 0 or hist[t + 1:].sum() == 0:
            continue
        w0 = p[:t + 1].sum()
        w1 = 1 - w0
        mu0 = (levels[:t + 1] * p[:t + 1]).sum() / w0
        mu1 = (levels[t + 1:] * p[t + 1:]).sum() / w1
        s = w0 * w1 * (mu0 - mu1) ** 2
        if s > best:
            best, best_T = s, t
    return best_T


def optimal_pixelwise(gray, eps=0.5):
    """Iterative optimal thresholding computed on the pixels directly."""
    g = gray.astype(np.float64)
    corner_mask = np.zeros(g.shape, bool)
    corner_mask[[0, 0, -1, -1], [0, -1, 0, -1]] = True
    T = (g[corner_mask].mean() + g[~corner_mask].mean()) / 2
    for _ in range(100):
        T_new = (g[g <= T].mean() + g[g > T].mean()) / 2
        if abs(T_new - T) < eps:
            return T_new
        T = T_new
    return T


def bimodal(h=200, w=200, m0=60, m1=180, s=15, frac=0.5):
    """Synthetic two-class image + ground-truth mask (object = right part)."""
    gt = np.zeros((h, w), bool)
    gt[:, :int(w * frac)] = True
    img = np.where(gt, rng.normal(m1, s, (h, w)), rng.normal(m0, s, (h, w)))
    return np.clip(np.round(img), 0, 255).astype(np.uint8), gt


def main():
    imgs = {f"random_{i}": rng.integers(0, 256, (64, 64), dtype=np.uint8) for i in range(3)}
    imgs.update({f"bimodal_{int(f * 100)}%": bimodal(frac=f)[0] for f in (0.5, 0.2, 0.05)})
    imgs.update({n: prepare_gray(sample(n)) for n in SAMPLES})

    # Two thresholds are "the same" if they produce the same binary image
    # (when no pixel lies between them, any T in that gap is equivalent).
    def same_split(g, a, b):
        return np.array_equal(binarize(g, a), binarize(g, b))

    print("=== 1. Fast Otsu == brute-force Otsu == Person 2 (2 classes) == OpenCV ===")
    for n, g in imgs.items():
        T = otsu_threshold_value(g)
        Tb = otsu_bruteforce(g)
        Tp2 = spectral_thresholds(g, 2)[0]
        Tcv, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ok = same_split(g, T, Tb) and same_split(g, T, Tp2) and same_split(g, T, Tcv)
        check(f"Otsu    {n:12s}", ok, f"fast={T} brute={Tb} person2={Tp2} opencv={int(Tcv)}")

    print("\n=== 2. Histogram-based optimal == pixel-by-pixel optimal ===")
    for n, g in imgs.items():
        T = optimal_threshold_value(g)
        Tr = optimal_pixelwise(g)
        check(f"Optimal {n:12s}", same_split(g, T, Tr), f"histogram={T:.3f} pixelwise={Tr:.3f}")

    print("\n=== 3. Synthetic two-class images (peaks at 60 and 180) ===")
    for frac in (0.5, 0.2, 0.05):
        g, gt = bimodal(frac=frac)
        for name, f in (("optimal", optimal_threshold), ("otsu", otsu_threshold)):
            b, T = f(g)
            acc = ((b > 0) == gt).mean()
            check(f"{name:8s} object={int(frac * 100):2d}%", acc > 0.99,
                  f"T={T:.2f} accuracy={acc * 100:.2f}%")

    print("\n=== 4. Input handling and edge cases ===")
    g = imgs["brain_mri"]
    bgr = sample("girl")
    gg = to_grayscale(bgr)
    check("3-channel BGR -> gray", otsu_threshold(bgr)[1] == otsu_threshold(gg)[1]
          and otsu_threshold(bgr)[0].shape == gg.shape)
    bgra = np.dstack([bgr, np.full(bgr.shape[:2], 255, np.uint8)])
    check("4-channel BGRA -> gray", otsu_threshold(bgra)[1] == otsu_threshold(gg)[1])
    check("H x W x 1 -> gray", otsu_threshold(g[..., None])[1] == otsu_threshold(g)[1])
    check("gray saved as 3 equal channels -> same T", otsu_threshold(np.dstack([g] * 3))[1]
          == otsu_threshold(g)[1])

    for name, f in (("optimal", optimal_threshold), ("otsu", otsu_threshold)):
        flat = np.full((50, 50), 77, np.uint8)
        b, T = f(flat)
        check(f"{name}: flat image (no crash/NaN)", np.isfinite(T) and b.max() == 0, f"T={T}")

        two = np.zeros((50, 50), np.uint8)
        two[:, 25:] = 200
        b, T = f(two)
        check(f"{name}: only 2 gray levels", ((b > 0) == (two > 0)).all(), f"T={T}")

        check(f"{name}: float image in [0, 1]", f(g / 255.0)[1] == f(g)[1])
        check(f"{name}: uint16 image", np.array_equal(f(g.astype(np.uint16) * 257)[0], f(g)[0]))
        check(f"{name}: bool image", ((f(two > 0)[0] > 0) == (two > 0)).all())

        for bad, desc in ((np.zeros((0, 0)), "empty"), (np.array([[1.0, np.nan]]), "NaN"),
                          (np.zeros((4, 4, 2)), "2-channel"), (np.zeros(10), "1-D")):
            try:
                f(bad)
                raised = False
            except ValueError:
                raised = True
            check(f"{name}: {desc} input -> ValueError", raised)

        corner = np.full((60, 60), 30, np.uint8)
        corner[:10, :10] = 220  # object touching a corner (bad initial guess for optimal)
        b, T = f(corner)
        check(f"{name}: object on a corner", ((b > 0) == (corner > 100)).all(), f"T={T:.2f}")
        check(f"{name}: output is uint8 0/255", b.dtype == np.uint8 and set(np.unique(b)) <= {0, 255})

    print("\n=== 5. Speed ===")
    big = rng.integers(0, 256, (2000, 2000), dtype=np.uint8)
    for name, f in (("optimal", optimal_threshold), ("otsu", otsu_threshold)):
        t0 = time.perf_counter()
        f(big)
        ms = (time.perf_counter() - t0) * 1000
        check(f"{name}: 2000x2000 image under 1 s", ms < 1000, f"({ms:.0f} ms)")

    print(f"\nTOTAL: {results['pass']} passed, {results['fail']} failed")
    return results["fail"] == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
