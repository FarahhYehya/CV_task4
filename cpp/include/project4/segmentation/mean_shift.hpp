#pragma once
// b4: Mean shift segmentation (new, from the lecture: Comaniciu & Meer). Theory: plan 1.9.

#include "project4/common/image.hpp"
#include "project4/segmentation/segmentation_result.hpp"

namespace project4 {

// Mean shift on the pixel colors (D25: color / intensity only, flat window):
//  1. b0 groups the pixels (gray: every gray level, color: boxes of bins_per_channel^3).
//     Each group = one point at its mean color, weighted by its pixel count.
//  2. From every point that no window has covered yet (D26: "unvisited"): put a window of radius
//     `bandwidth` on it, move it to the weighted mean of the points inside, repeat until it moves
//     less than eps. The final position is a mode (a "hill top"). Every point a window covered is visited.
//  3. Modes closer than bandwidth / 2 to an earlier mode are merged into it (the first one found is kept).
//  4. Every group joins its NEAREST mode (a mode no group joins is dropped).
//     Every pixel is painted with its mode's color (rounded).
// labels: 0, 1, ... (no gap) in the order the modes were found. bandwidth and eps are in gray levels.
// Throws std::invalid_argument if bandwidth <= 0, eps <= 0, or bins_per_channel is not in 1..256.
SegmentationResult mean_shift_segmentation(const ImageView& img, double bandwidth = 30.0, int bins_per_channel = 16,
                                           double eps = 0.5);

}  // namespace project4
