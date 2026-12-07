#pragma once
// a5: Local thresholding (new, from the lecture: sub-image / block partitioning). Theory: plan 1.5.

#include <vector>

#include "project4/common/image.hpp"

namespace project4 {

// D16: the inner global method. Python passes it as a string: "optimal", "otsu" or "spectral".
enum class ThresholdMethod
{
    optimal,   // optimal_threshold_value (eps = 0.5, max_iter = 100) -> 1 threshold, binary output
    otsu,      // otsu_threshold_value                                -> 1 threshold, binary output
    spectral,  // spectral_thresholds(n_classes)                      -> n_classes - 1 thresholds, n_classes gray levels
};

// Python returns the tuple (segmented, thresholds).
struct LocalResult
{
    Image segmented;                 // binary (optimal / otsu) or n_classes gray levels (spectral)
    std::vector<double> thresholds;  // every block's threshold(s), in gray levels. Stored row by row:
                                     // [block_row][block_col][i] -> (block_row * blocks_across + block_col) * n_thresholds + i
    int blocks_down = 0;             // number of block rows
    int blocks_across = 0;           // number of block columns
    int n_thresholds = 0;            // thresholds per block: 1, or n_classes - 1 for spectral
};

// 1. Cut the gray image into non-overlapping blocks of block_size x block_size px
//    (the last block of a row / column is smaller when the size is not a multiple of block_size).
// 2. Each block gets its own threshold(s) from the chosen global method, run on that block ONLY.
//    A plain block (D31: its gray-level std <= min_std) has nothing real to split: it uses the
//    threshold(s) of the WHOLE image. min_std = 0 -> only flat blocks (one gray level), as before.
// 3. Each block is thresholded with its own value(s) and written back at the same place.
// min_std is in gray levels.
// Throws std::invalid_argument if block_size < 1, min_std < 0, or (spectral) n_classes < 2.
LocalResult local_threshold(const ImageView& img, int block_size = 64,
                            ThresholdMethod method = ThresholdMethod::otsu, int n_classes = 3,
                            double min_std = 0.0);

}  // namespace project4
