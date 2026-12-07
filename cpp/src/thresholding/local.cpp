#include "project4/thresholding/local.hpp"

#include <algorithm>  // std::min
#include <array>
#include <cmath>      // std::sqrt
#include <cstdint>
#include <stdexcept>  // std::invalid_argument

#include "project4/common/image_utils.hpp"
#include "project4/thresholding/optimal.hpp"
#include "project4/thresholding/otsu.hpp"
#include "project4/thresholding/spectral.hpp"

namespace project4 {

namespace {  // private to this file

// A block (sub-rectangle) of the image WITHOUT copying a pixel (plan L2.3):
// it points into the same memory and keeps the big image's row_stride, so "next row" still jumps
// over the whole row of the big image.
// (The global methods then make their own small gray copy of the block through prepare_gray,
//  exactly like the Python methods do. Only the cutting itself is free.)
ImageView block_view(const ImageView& image, int top, int left, int height, int width)
{
    return ImageView{image.data + top * image.row_stride + left * image.channels,
                     height, width, image.channels, image.row_stride};
}

// The standard deviation of the gray levels, in gray levels, from the histogram.
// Two passes (mean first, then the squared distances to it), so the variance can never be
// slightly negative from rounding (the one-pass E[x^2] - mean^2 can, and sqrt of it is NaN).
// A flat histogram (one gray level) gives exactly 0.
double histogram_std(const std::array<std::int64_t, 256>& hist)
{
    double n_pixels = 0.0;
    double level_sum = 0.0;
    for (int level = 0; level < 256; ++level) {
        n_pixels += static_cast<double>(hist[level]);
        level_sum += static_cast<double>(level) * static_cast<double>(hist[level]);
    }
    const double mean = level_sum / n_pixels;  // a block always has at least 1 pixel

    double squared_distance_sum = 0.0;
    for (int level = 0; level < 256; ++level) {
        const double distance = level - mean;
        squared_distance_sum += distance * distance * static_cast<double>(hist[level]);
    }
    return std::sqrt(squared_distance_sum / n_pixels);
}

// The threshold(s) of the chosen global method (a2-a4, reused as they are), as doubles
// because Optimal's T is a float.
std::vector<double> method_thresholds(const ImageView& gray, ThresholdMethod method, int n_classes)
{
    switch (method) {
    case ThresholdMethod::optimal:
        return {optimal_threshold_value(gray)};
    case ThresholdMethod::otsu:
        return {static_cast<double>(otsu_threshold_value(gray))};
    case ThresholdMethod::spectral: {
        const std::vector<int> thresholds = spectral_thresholds(gray, n_classes);
        return std::vector<double>(thresholds.begin(), thresholds.end());
    }
    }
    throw std::invalid_argument("unknown threshold method");  // not reachable: every enum value returns above
}

}  // namespace

LocalResult local_threshold(const ImageView& img, int block_size, ThresholdMethod method, int n_classes,
                            double min_std)
{
    if (block_size < 1) {
        throw std::invalid_argument("block_size must be >= 1");
    }
    if (!(min_std >= 0.0)) {  // written this way so NaN is refused too
        throw std::invalid_argument("min_std must be >= 0");
    }
    const Image gray = prepare_gray(img);  // checks the input (D8), H x W gray
    const ImageView gray_view = gray.view();

    // The threshold(s) of the WHOLE image: only used by plain blocks (the special rule, D31).
    // Computed first, so a bad n_classes is reported once, before any block is processed.
    const std::vector<double> global_thresholds = method_thresholds(gray_view, method, n_classes);

    LocalResult result{Image(gray.height, gray.width, 1), {}, 0, 0, 0};
    result.n_thresholds = static_cast<int>(global_thresholds.size());
    // Number of blocks, rounded up (a smaller last block). Written as 1 + (n - 1) / size so it can't overflow.
    result.blocks_down = 1 + (gray.height - 1) / block_size;
    result.blocks_across = 1 + (gray.width - 1) / block_size;
    result.thresholds.reserve(static_cast<std::size_t>(result.blocks_down) * result.blocks_across
                              * result.n_thresholds);

    // Output gray levels: 2 (0, 255) for optimal / otsu = exactly binarize's output; n_classes for spectral.
    const int n_levels = result.n_thresholds + 1;

    // 1. Visit the blocks row by row (the same order the thresholds are stored in).
    for (int block_row = 0; block_row < result.blocks_down; ++block_row) {
        for (int block_col = 0; block_col < result.blocks_across; ++block_col) {
            const int top = block_row * block_size;
            const int left = block_col * block_size;
            const int height = std::min(block_size, gray.height - top);  // smaller at the bottom edge
            const int width = std::min(block_size, gray.width - left);   // smaller at the right edge
            const ImageView block = block_view(gray_view, top, left, height, width);

            // 2. This block's threshold(s): the global method on this block only.
            //    A plain block (std <= min_std) has nothing real to split, so it uses the whole
            //    image's threshold(s) instead. "<=" so that min_std = 0 still catches flat blocks (std 0).
            const bool is_plain = histogram_std(compute_histogram(block)) <= min_std;
            const std::vector<double> thresholds = is_plain ? global_thresholds
                                                            : method_thresholds(block, method, n_classes);

            // 3. Threshold the block with its own value(s) and write it back at the same place.
            const Image block_segmented =
                labels_to_gray(apply_thresholds(block, thresholds), height, width, n_levels);
            for (int row = 0; row < height; ++row) {
                for (int col = 0; col < width; ++col) {
                    result.segmented.at(top + row, left + col, 0) = block_segmented.at(row, col, 0);
                }
            }
            result.thresholds.insert(result.thresholds.end(), thresholds.begin(), thresholds.end());
        }
    }
    return result;
}

}  // namespace project4
