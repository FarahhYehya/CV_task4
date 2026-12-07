#pragma once
// b2: Region growing (new, from the lecture). Theory: plan 1.7.

#include <vector>

#include "project4/common/image.hpp"
#include "project4/segmentation/segmentation_result.hpp"

namespace project4 {

// Which pixels count as neighbours.
enum class Connectivity
{
    four = 4,   // up, left, right, down
    eight = 8,  // the 4 above + the 4 diagonals
};

// A manual seed: one pixel position. Python passes it as (x, y) = (column, row).
struct Seed
{
    int row = 0;
    int col = 0;
};

// Region growing (BFS from seed pixels):
//  1. Seeds: the given seeds, or (none given) every pixel whose gray level is a peak, visited row by row.
//     Peaks (no smoothing): the most frequent gray level, then the next most frequent level that is
//     at least T gray levels from every chosen peak, ... until n_peaks.
//  2. Each seed that has no region yet starts a new region: its mean = the seed's value.
//     A queue (BFS) adds every 4 / 8 neighbour that has no region yet and is closer than T to the
//     region's CURRENT mean (gray: |value - mean|, color: Euclidean distance over B, G, R).
//     The mean is updated after every added pixel.
//  3. labels: the region id of every pixel (0, 1, ... in the order the regions were grown),
//     -1 = no region reached it. segmented: every region painted with its mean, -1 pixels black.
// Color images: the peaks come from the gray (luminance) histogram; the growing uses B, G, R.
// Throws std::invalid_argument if T <= 0, n_peaks < 1 (automatic seeds), or a seed is outside the image.
SegmentationResult region_growing_segmentation(const ImageView& img, double T = 20.0,
                                               Connectivity connectivity = Connectivity::four, int n_peaks = 3,
                                               const std::vector<Seed>& seeds = {});

}  // namespace project4
