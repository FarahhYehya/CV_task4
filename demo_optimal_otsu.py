"""
Demo for Person 1: runs optimal + Otsu thresholding on every image in
sample_images/ and saves the results to results/person1/.

Run:  python demo_optimal_otsu.py

For each image <name> it writes:
    <name>_optimal.png      binary result of optimal thresholding
    <name>_otsu.png         binary result of Otsu thresholding
    <name>_comparison.png   original | optimal | Otsu, side by side
    <name>_histogram.png    gray-level histogram with both thresholds marked
and one summary table: thresholds.csv

OpenCV is used here only to read/write images and draw labels.
"""

from pathlib import Path

import numpy as np
import cv2

from optimal_otsu import load_image, prepare_gray, optimal_threshold, otsu_threshold
from spectral_agglomerative import compute_histogram

ROOT = Path(__file__).resolve().parent
IN_DIR = ROOT / "sample_images"
OUT_DIR = ROOT / "results" / "person1"

OPTIMAL_COLOR = (40, 40, 230)   # red   (BGR)
OTSU_COLOR = (230, 120, 30)     # blue  (BGR)


def comparison_image(gray, b_opt, T_opt, b_otsu, T_otsu, header=30):
    """original | optimal | Otsu, with the labels in a white strip on top."""
    sep = np.full((gray.shape[0], 6), 128, np.uint8)
    row = cv2.cvtColor(np.hstack([gray, sep, b_opt, sep, b_otsu]), cv2.COLOR_GRAY2BGR)
    top = np.full((header, row.shape[1], 3), 255, np.uint8)
    w = gray.shape[1] + 6
    for i, (text, color) in enumerate((("original", (0, 0, 0)),
                                       (f"optimal  T={T_opt:.2f}", OPTIMAL_COLOR),
                                       (f"otsu  T={T_otsu}", OTSU_COLOR))):
        cv2.putText(top, text, (i * w + 6, header - 9), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)
    return np.vstack([top, row])


def histogram_image(gray, T_opt, T_otsu, width=512, height=240, margin=30):
    """
    Draw the 256-bin histogram (2 px per level) and mark both thresholds.
    Log scale, so a huge background spike (e.g. all-black pixels) does not
    flatten every other bar.
    """
    hist = np.log1p(compute_histogram(gray))
    img = np.full((height + margin, width, 3), 255, np.uint8)
    bar_h = (hist / hist.max() * (height - 50)).astype(int)
    scale = width / 256
    for i, h in enumerate(bar_h):
        x0 = int(i * scale)
        cv2.rectangle(img, (x0, height - h), (int((i + 1) * scale) - 1, height), (110, 110, 110), -1)
    # optimal drawn wide underneath, Otsu thin on top: both stay visible when they coincide
    for T, color, thick in ((T_opt, OPTIMAL_COLOR, 6), (T_otsu, OTSU_COLOR, 2)):
        x = int(round((T + 0.5) * scale))
        cv2.line(img, (x, 45), (x, height), color, thick)
    cv2.line(img, (0, height), (width, height), (0, 0, 0), 1)
    for v in (0, 64, 128, 192, 255):
        cv2.putText(img, str(v), (min(int(v * scale), width - 28), height + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"optimal T={T_opt:.2f}", (width - 175, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, OPTIMAL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(img, f"otsu T={T_otsu}", (width - 175, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, OTSU_COLOR, 1, cv2.LINE_AA)
    cv2.putText(img, "histogram (log scale)", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = ["image,height,width,optimal_T,otsu_T,optimal_white_percent,otsu_white_percent"]
    print(f"{'image':12s} {'optimal T':>10s} {'otsu T':>7s} {'white % (opt / otsu)':>22s}")

    for path in sorted(IN_DIR.glob("*.png")):
        name = path.stem
        img = load_image(str(path))           # loaded as BGR; converted to gray automatically
        gray = prepare_gray(img)
        b_opt, T_opt = optimal_threshold(img)
        b_otsu, T_otsu = otsu_threshold(img)

        cv2.imwrite(str(OUT_DIR / f"{name}_optimal.png"), b_opt)
        cv2.imwrite(str(OUT_DIR / f"{name}_otsu.png"), b_otsu)
        cv2.imwrite(str(OUT_DIR / f"{name}_comparison.png"),
                    comparison_image(gray, b_opt, T_opt, b_otsu, T_otsu))
        cv2.imwrite(str(OUT_DIR / f"{name}_histogram.png"), histogram_image(gray, T_opt, T_otsu))

        w_opt, w_otsu = (b_opt > 0).mean() * 100, (b_otsu > 0).mean() * 100
        rows.append(f"{name},{gray.shape[0]},{gray.shape[1]},{T_opt:.2f},{T_otsu},{w_opt:.1f},{w_otsu:.1f}")
        print(f"{name:12s} {T_opt:10.2f} {T_otsu:7d} {w_opt:12.1f} / {w_otsu:.1f}")

    (OUT_DIR / "thresholds.csv").write_text("\n".join(rows) + "\n")
    print(f"\nSaved results to {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
