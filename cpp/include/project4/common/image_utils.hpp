#pragma once
// Shared helpers used by every method.
// Python reference: spectral_agglomerative.py (to_grayscale, compute_histogram, _initial_clusters,
// random_color_labels), optimal_otsu.py (prepare_gray, binarize), kmeans_segmentation.py (_prepare_image).

#include <array>
#include <cstdint>
#include <vector>

#include "project4/common/image.hpp"
#include "project4/common/points.hpp"

namespace project4 {

// Python: np.clip(np.round(value), 0, 255).astype(np.uint8). Rounds half to even (G1).
std::uint8_t round_to_uint8(double value);

// BGR -> gray with the luminance weights: 0.299*R + 0.587*G + 0.114*B,
// rounded like np.round (half to even) and kept in 0..255.
// A 1-channel image is returned as a copy (Python: img.ndim == 2).
// 4 channels (BGRA): alpha is ignored, like the Python.
// Throws std::invalid_argument (Python ValueError) for 0 or 2 channels: there is no B, G, R.
Image to_grayscale(const ImageView& img);

// hist[i] = how many values in the image equal gray level i (i = 0..255).
// Counts every value, like np.bincount(gray.ravel()).
// Note: Python returns float64 counts, we return exact int64 counts (G2). Methods that do
// float math on the histogram (Otsu, ...) convert to double where the Python does.
std::array<std::int64_t, 256> compute_histogram(const ImageView& gray);

// A "flat" image has only one gray level. Returns that level, or -1 when 2 or more levels are present.
// Python: present = np.flatnonzero(hist); if len(present) == 1: ... present[0]
int flat_level(const std::array<std::int64_t, 256>& hist);

// The result of prepare_image (Python _prepare_image returns (img, is_gray, restack)).
// is_gray is not stored: it is simply image.channels == 1.
struct PreparedImage
{
    Image image;           // 1 channel (gray) or 3 channels (BGR). Alpha is already dropped.
    bool restack = false;  // true = the input was gray stored as 3 equal channels (now 1 channel)
};

// D8: the ONE input check shared by every method (Python: _prepare_image / prepare_gray).
// Accepts 1 channel (H x W or H x W x 1), 3 channels (BGR) or 4 channels (BGRA, alpha dropped).
// Throws std::invalid_argument for an empty image or any other channel count.
// D12: uint8 only, so Python's _to_uint8_range has nothing to do here.
PreparedImage prepare_image(const ImageView& img);

// prepare_image + to_grayscale: the H x W gray image every thresholding method works on.
Image prepare_gray(const ImageView& img);

// 255 where gray > T (object), 0 elsewhere (background).
Image binarize(const ImageView& gray, double T);

// b0: the pixels grouped into small "initial clusters" (Python _initial_clusters returns
// (feats, inverse, counts, means); feats is not stored: it is the image itself).
struct InitialClusters
{
    Points means;                 // one point per group: the mean pixel value(s) of its pixels
    std::vector<double> counts;   // pixels per group (float64 like Python: used as weights)
    std::vector<int> inverse;     // the group of every pixel, row by row (H * W values)
};

// b0: ONE grouping shared by k-means, agglomerative and mean shift (plan 0.7).
//  * gray (1 channel): every distinct gray level is one group (exact, <= 256 groups)
//  * color (3 channels): each channel is cut into bins_per_channel boxes, q = value * bins / 256,
//    and every occupied color box is one group (<= bins^3 groups). With 256 bins q = value,
//    so every distinct color is its own group (k-means' exact colors).
// Groups are ordered by their code (gray value, or (qB * bins + qG) * bins + qR), like np.unique.
// Expects a prepared image (1 or 3 channels). Throws std::invalid_argument if bins_per_channel
// is not in 1..256.
InitialClusters initial_clusters(const ImageView& img, int bins_per_channel);

// Display helper (Python random_color_labels): every cluster gets a random BGR color with each
// channel in 40..255 (so no cluster is almost black). Label -1 (region growing: unassigned) -> black.
// labels holds height * width values, row by row. The colors differ from numpy's (G4).
Image random_color_labels(const std::vector<int>& labels, int height, int width, std::uint64_t seed = 0);

}  // namespace project4
