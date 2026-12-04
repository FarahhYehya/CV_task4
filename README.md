# Project 4: Thresholding and Unsupervised Segmentation

## Setup

Requirements (in a virtual environment):

```
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

---

# Person 1: Optimal + Otsu Thresholding, K-Means Segmentation

Files: `optimal_otsu.py` (thresholding) and `kmeans_segmentation.py` (segmentation). Everything is written from scratch with NumPy. OpenCV is used only to load images (through Person 2's `load_image()`).
Result images for every sample image are in `results/person1/`.

## a) Thresholding

### Usage

```python
from optimal_otsu import *

img = load_image("sample_images/chest_ct.png")   # gray or color, any shape below

binary, T = optimal_threshold(img)               # iterative optimal thresholding
binary, T = otsu_threshold(img)                  # Otsu thresholding
```

| Function | Returns |
|---|---|
| `optimal_threshold(img, eps=0.5, max_iter=100)` | `binary`: uint8 H×W image, 255 where gray > T and 0 elsewhere. `T`: threshold (float) |
| `otsu_threshold(img)` | `binary`: same as above. `T`: threshold (int) |
| `optimal_threshold_value(img)` / `otsu_threshold_value(img)` | Only the threshold `T` |
| `prepare_gray(img)` | The uint8 H×W grayscale image the methods actually threshold |

Accepted input: gray (H×W, H×W×1), color (H×W×3 BGR) and BGRA (alpha is ignored). Color images are converted to grayscale automatically.
Float images in [0, 1], 16-bit images and bool masks are rescaled to 0..255. Empty, NaN, 1-D and 2-channel inputs raise `ValueError`.

### How it works

- **Optimal (iterative) thresholding**: start with the 4 corner pixels as background and the rest as object, and set T to the midpoint of their means. Then repeat: split the pixels at T, compute the background mean `mu_b` and object mean `mu_o`, set `T = (mu_b + mu_o) / 2`. Stop when T changes by less than `eps` (0.5 gray levels), or after `max_iter` steps. Everything is computed from the 256-bin histogram with cumulative sums, so each step costs O(256) instead of a pass over all pixels.
- **Otsu thresholding**: choose the T that maximizes the between-class variance `w0 * w1 * (mu0 - mu1)^2`. With cumulative sums this simplifies (exactly) to `(mu_T * omega - mu)^2 / (omega * (1 - omega))`, so all 256 candidates are scored in one vectorized step with no loop. Thresholds where one class is empty are found with exact integer pixel counts and skipped, so no NaN or inf can appear.
- **Edge cases**: a single-color image returns T = that gray level (the output is all black). If one class becomes empty during the optimal iteration, it falls back to the image mean. `max_iter` stops T if it oscillates.

### Results

In `results/person1/`, for every sample image: the two binary images (`<name>_optimal.png`, `<name>_otsu.png`), a side-by-side comparison (`<name>_comparison.png`), a histogram with both thresholds marked (`<name>_histogram.png`), and a summary in `thresholds.csv`.

| Image | Optimal T | Otsu T | White pixels (optimal / Otsu) |
|---|---|---|---|
| brain_mri | 71.97 | 72 | 35.2% / 34.9% |
| chest_ct | 78.53 | 78 | 37.1% / 37.1% |
| girl | 108.72 | 109 | 21.3% / 20.9% |
| sphinx | 148.00 | 148 | 39.8% / 39.0% |

The two methods agree to within 1 gray level on every sample, because all four histograms have a clear valley between two peaks.
Limitations: one global T cannot handle uneven lighting (that is what local thresholding is for), and only 2 classes are possible (that is what spectral thresholding is for). Both methods are also pulled toward the larger class when the object is very small.

### Checked (54 checks, all pass)

- Fast Otsu gives the same split as a brute-force loop over all 256 thresholds, as Person 2's `spectral_thresholds(img, 2)`, and as OpenCV's Otsu, on 10 images.
- Histogram-based optimal thresholding gives the same T (to 3 decimals) as a pixel-by-pixel version.
- Synthetic two-class images: 100% of pixels correct, even when the object is only 5% of the image.
- All input types and edge cases above, with NumPy warnings turned into errors (no NaN or divide-by-zero anywhere).
- A 2000×2000 image takes about 30 ms per method.

## b) K-Means Segmentation

### Usage

```python
from kmeans_segmentation import *

img = load_image("sample_images/girl.png")       # gray or color

segmented, labels = kmeans_segmentation(img, k=4)
colored = random_color_labels(labels)            # optional: random color per cluster, for display
```

| Function | Returns |
|---|---|
| `kmeans_segmentation(img, k=4, n_init=5, max_iter=100, tol=0.01, seed=0)` | `segmented`: same shape as the input, every pixel replaced by the mean color of its cluster. `labels`: int32 H×W map of cluster ids, ordered from the darkest cluster (0) to the brightest (k-1) |
| `kmeans(features, k, weights=None, n_init=5, ...)` | General k-means on any (N, d) points: `labels`, `centers`, `inertia`, `n_iter` |

Gray images are clustered by intensity, color images by BGR color. A gray image saved as 3 equal channels is clustered as gray and returned with 3 channels.
The same inputs as thresholding are accepted (BGRA, H×W×1, float, 16-bit). If the image has fewer distinct colors than `k`, `k` is reduced to that number. `k` must be a positive integer, otherwise `ValueError`.
The same `seed` always gives the same result.

### How it works

- **K-means (Lloyd's algorithm)**: pick k starting centers, assign every pixel to its nearest center, move every center to the mean of its pixels, and repeat until no label changes or no center moves more than `tol` gray levels.
- **Distinct colors instead of pixels**: pixels with exactly the same color always get the same label, so each distinct color is clustered once, weighted by how many pixels have it. To find them, each color is packed into one integer, `B*65536 + G*256 + R` (unique for every color), and `np.unique` returns the distinct colors, their counts, and which color every pixel has. Centers become weighted means, which are equal to the means over all pixels, so the result is identical to clustering every pixel, but much faster: a gray image has at most 256 distinct values.
- **Starting centers**: greedy k-means++. Every next center is drawn with probability proportional to weight × (distance to the nearest chosen center)², from a few candidates the one that lowers the error most is kept. This spreads the centers over the data.
- **Restarts**: k-means only finds a local minimum, so it runs `n_init` times from different starts and keeps the run with the lowest error. On large images the restarts run on a 20,000-pixel sample and only the best one is refined on all pixels.
- **Speed**: distances use `|x|² - 2x·c + |c|²` (one matrix multiply), done in place. An empty cluster is moved to the worst-fitted color.

### Results

In `results/person1/`, for every sample image: the segmentation for k = 2, 3, 4 and 6 (`<name>_kmeans_k<k>.png`), all of them side by side (`<name>_kmeans_comparison.png`), and a summary in `kmeans.csv`.

| Image | Distinct colors | Time (k=4) | Mean abs. error per channel, k = 2 / 3 / 4 / 6 |
|---|---|---|---|
| brain_mri | 256 | 10 ms | 24.8 / 16.9 / 11.1 / 7.2 |
| chest_ct | 256 | 8 ms | 11.7 / 9.9 / 7.7 / 5.4 |
| girl | 42,965 | 91 ms | 30.0 / 22.5 / 17.1 / 13.7 |
| sphinx | 16,331 | 75 ms | 22.1 / 15.7 / 11.9 / 8.4 |

On `girl.png` with k=4 the red hat, dark hair, skin and highlights each become one flat color. On `sphinx.png`, k=3 already separates the sky, the lit stone and the shadowed stone.
Limitations: k must be chosen by hand, and clustering uses color only (not position), so separate regions with the same color get the same label and noisy pixels can form speckles.

### Checked (49 checks, all pass)

- Every result is a true k-means solution: on all pixels of the 4 sample images (k = 2, 3, 5), every pixel's own center is its nearest one, and every output color is its cluster's mean.
- Quality: the error is within 0.1% of OpenCV's `cv2.kmeans` (k-means++, 5 attempts) on all 8 image / k pairs.
- Clustering distinct colors gives the same result as clustering every pixel (same error within 0.03%, labels stable when every pixel is reassigned).
- Synthetic images with known regions: 99.97–100% of pixels correct (3 gray regions, 5 colored squares, two similar reds that grayscale could not separate).
- All input types and edge cases above, with NumPy warnings turned into errors.
- Speed: about 1 s for a 2000×2000 photo, under 2 s for a worst-case image with 1 million distinct colors.

---

# Person 2: Spectral Thresholding + Agglomerative Clustering

File: `spectral_agglomerative.py`. Everything is written from scratch with NumPy. OpenCV is used only in `load_image()`.

## Usage

```python
from spectral_agglomerative import *

img = load_image("brain.png")              # BGR, or load_image(path, gray=True)

# a) Spectral (multi-level) thresholding: more than 2 classes
seg, thresholds = spectral_threshold(img, n_classes=3)
seg_local = local_spectral_threshold(img, n_classes=3, block_size=64)

# b) Agglomerative segmentation (gray or color)
seg, labels = agglomerative_segmentation(img, n_clusters=5, linkage="ward")
```

| Function | Returns |
|---|---|
| `spectral_threshold(img, n_classes)` | `seg`: image with `n_classes` gray levels. `thresholds`: list of `n_classes - 1` cut points |
| `local_spectral_threshold(img, n_classes, block_size=64, max_shift=30)` | `seg`: the same, but with thresholds calculated per tile |
| `agglomerative_segmentation(img, n_clusters, linkage="ward", bins_per_channel=8)` | `seg`: each pixel replaced by the mean color of its cluster. `labels`: H×W map of cluster ids |
| `random_color_labels(labels)` | Gives each cluster a random color, for display |

Color images are converted to grayscale for thresholding.
Linkage options: `ward` (default), `average`, `complete`, `centroid`, `single`.

## How it works

- **Spectral thresholding**: chooses the thresholds that make the classes as different as possible (the between-class variance, i.e. multi-level Otsu). Dynamic programming finds the exact best thresholds in milliseconds, even for many classes.
- **Local spectral**: each tile gets its own thresholds. A tile's threshold can move at most `max_shift` gray levels from the global one, which avoids blocky artifacts. Flat tiles use the global thresholds.
- **Agglomerative**: clustering every pixel separately would need too much memory, so pixels are first put into small starting groups. For gray images that is one group per gray level (exact). For color images it is one group per color box (bins³). The two closest groups are merged repeatedly until `n_clusters` remain.

## Checked

- Thresholds match a brute-force search, and the clustering matches SciPy for all 5 linkages.
- Synthetic test images: 11 out of 11 checks pass. Clean images are segmented with more than 99% of pixels correct.
- A 2000×2000 color image takes under 1 second.
