# Person 2: Spectral Thresholding + Agglomerative Clustering

File: `spectral_agglomerative.py`. Everything is written from scratch with NumPy. OpenCV is used only in `load_image()`.

Requirements: `pip install numpy opencv-python`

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
