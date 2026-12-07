#include "project4/thresholding/local.hpp"

#include <algorithm>  // std::min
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

LocalResult local_threshold(const ImageView& img, int block_size, ThresholdMethod method, int n_classes)
{
    if (block_size < 1) {
        throw std::invalid_argument("block_size must be >= 1");
    }
    const Image gray = prepare_gray(img);  // checks the input (D8), H x W gray
    const ImageView gray_view = gray.view();

    // The threshold(s) of the WHOLE image: only used by flat blocks (the special rule).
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
            //    A flat block has nothing to split, so it uses the whole image's threshold(s) instead.
            const bool is_flat = flat_level(compute_histogram(block)) >= 0;
            const std::vector<double> thresholds = is_flat ? global_thresholds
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
