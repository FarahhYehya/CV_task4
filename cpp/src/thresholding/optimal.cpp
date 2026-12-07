#include "project4/thresholding/optimal.hpp"

#include <array>
#include <cmath>    // std::floor, std::abs
#include <cstdint>

#include "project4/common/image_utils.hpp"

namespace project4 {

double optimal_threshold_value(const ImageView& img, double eps, int max_iter)
{
    const Image gray = prepare_gray(img);
    const std::array<std::int64_t, 256> hist = compute_histogram(gray.view());

    // Flat image: only one gray level, nothing to separate.
    const int level = flat_level(hist);
    if (level >= 0) {
        return level;
    }

    // Cumulative sums over the histogram (exact integers, G2):
    //   counts[k] = number of pixels with gray <= k
    //   sums[k]   = sum of the gray values <= k
    // With them, the size and mean of "all levels <= k" cost O(1) for any k.
    std::array<std::int64_t, 256> counts{};
    std::array<std::int64_t, 256> sums{};
    std::int64_t running_count = 0;
    std::int64_t running_sum = 0;
    for (int k = 0; k < 256; ++k) {
        running_count += hist[k];
        running_sum += k * hist[k];
        counts[k] = running_count;
        sums[k] = running_sum;
    }
    const std::int64_t n_total = counts[255];
    const std::int64_t s_total = sums[255];
    const double image_mean = static_cast<double>(s_total) / static_cast<double>(n_total);

    // 1. Initial guess: the 4 corners are background, every other pixel is object.
    //    Python: gray[[0, 0, -1, -1], [0, -1, 0, -1]]  (no -1 index in C++, G8)
    const int last_row = gray.height - 1;
    const int last_col = gray.width - 1;
    const double corners_sum = static_cast<double>(gray.at(0, 0, 0)) + gray.at(0, last_col, 0)
                               + gray.at(last_row, 0, 0) + gray.at(last_row, last_col, 0);
    double mu_b = corners_sum / 4.0;
    const std::int64_t n_rest = n_total - 4;
    double mu_o = (n_rest > 0) ? (static_cast<double>(s_total) - corners_sum) / static_cast<double>(n_rest)
                               : image_mean;
    double T = (mu_b + mu_o) / 2.0;

    for (int iteration = 0; iteration < max_iter; ++iteration) {
        // 2. Split: background = levels 0..k, object = levels k+1..255
        const int k = static_cast<int>(std::floor(T));
        // k < 0: nobody is <= k. k > 255: everybody is <= k.
        // (Python would raise IndexError for k > 255; it can only happen on 1-pixel-wide/high
        //  images, where the 4 "corners" repeat the same pixels. Here it becomes an empty class.)
        const std::int64_t n0 = (k < 0) ? 0 : (k > 255) ? n_total : counts[k];
        const std::int64_t n1 = n_total - n0;

        // An empty class would give a mean of 0/0: fall back to the image mean.
        if (n0 == 0 || n1 == 0) {
            return image_mean;
        }

        // 3. Class means and the new threshold
        const std::int64_t s0 = sums[k];
        mu_b = static_cast<double>(s0) / static_cast<double>(n0);
        mu_o = static_cast<double>(s_total - s0) / static_cast<double>(n1);
        const double T_new = (mu_b + mu_o) / 2.0;

        // 4. Converged?
        if (std::abs(T_new - T) < eps) {
            return T_new;
        }
        T = T_new;
    }
    return T;  // max_iter reached (e.g. T bouncing between two values)
}

OptimalResult optimal_threshold(const ImageView& img, double eps, int max_iter)
{
    const Image gray = prepare_gray(img);
    const double T = optimal_threshold_value(gray.view(), eps, max_iter);
    return OptimalResult{binarize(gray.view(), T), T};
}

}  // namespace project4
