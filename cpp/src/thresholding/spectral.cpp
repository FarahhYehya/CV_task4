#include "project4/thresholding/spectral.hpp"

#include <algorithm>  // std::sort
#include <array>
#include <cmath>      // std::nearbyint
#include <cstdint>
#include <limits>     // infinity
#include <stdexcept>  // std::invalid_argument

#include "project4/common/image_utils.hpp"

namespace project4 {

namespace {  // private to this file

constexpr int L = 256;  // number of gray levels in a uint8 image
constexpr double minus_infinity = -std::numeric_limits<double>::infinity();

// The 256 x 256 "cost" matrix, stored flat: cost[a * L + b] = S_ab^2 / w_ab = the score of ONE class
// made of the gray levels a..b. w_ab = its weight (sum of p), S_ab = its sum of i * p(i).
// a > b is not a real class: -infinity, so it can never win a max.
std::vector<double> class_costs(const std::array<std::int64_t, L>& hist)
{
    std::int64_t n_total = 0;
    for (const std::int64_t count : hist) {
        n_total += count;
    }

    // Cumulative sums with a leading 0, so that the class a..b has
    //   w = P[b + 1] - P[a]   and   s = S[b + 1] - S[a]
    // Python: P = concatenate(([0], cumsum(p))), S = concatenate(([0], cumsum(levels * p)))
    std::array<double, L + 1> P{};
    std::array<double, L + 1> S{};
    for (int i = 0; i < L; ++i) {
        const double p = static_cast<double>(hist[i]) / static_cast<double>(n_total);  // p /= p.sum()
        P[i + 1] = P[i] + p;
        S[i + 1] = S[i] + i * p;
    }

    std::vector<double> cost(L * L);
    for (int a = 0; a < L; ++a) {
        for (int b = 0; b < L; ++b) {
            if (a > b) {
                cost[a * L + b] = minus_infinity;  // invalid class
                continue;
            }
            const double w = P[b + 1] - P[a];
            const double s = S[b + 1] - S[a];
            cost[a * L + b] = (w > 1e-12) ? s * s / w : 0.0;  // test w BEFORE dividing (G10)
        }
    }
    return cost;
}

}  // namespace

std::vector<int> spectral_thresholds(const ImageView& gray, int n_classes)
{
    if (n_classes < 2) {
        throw std::invalid_argument("n_classes must be >= 2");
    }
    const Image gray_image = prepare_gray(gray);
    const std::vector<double> cost = class_costs(compute_histogram(gray_image.view()));

    // Dynamic programming (both tables stored flat: row m, column b -> [m * L + b]):
    //   dp[m][b]   = best total score for splitting the levels 0..b into (m + 1) classes
    //   back[m][b] = the j that gave it: the last class is j+1..b, the levels 0..j hold the other m classes
    std::vector<double> dp(static_cast<std::size_t>(n_classes) * L, minus_infinity);
    std::vector<int> back(static_cast<std::size_t>(n_classes) * L, 0);

    // 1 class (m = 0): the whole range 0..b is one class
    for (int b = 0; b < L; ++b) {
        dp[b] = cost[0 * L + b];
    }

    // m + 1 classes: dp[m][b] = max over j of ( dp[m-1][j] + cost[j+1][b] )
    for (int m = 1; m < n_classes; ++m) {
        const std::size_t row = static_cast<std::size_t>(m) * L;
        const std::size_t previous_row = static_cast<std::size_t>(m - 1) * L;
        for (int b = 0; b < L; ++b) {
            // Python: argmax over j = 0..255 of cand[j, b], where cand[255, b] = -inf.
            // Keep the FIRST maximum (like np.argmax): start at j = 0 and only replace on ">".
            int best_j = 0;
            double best_score = dp[previous_row + 0] + cost[1 * L + b];
            for (int j = 1; j < L - 1; ++j) {
                const double score = dp[previous_row + j] + cost[(j + 1) * L + b];
                if (score > best_score) {
                    best_score = score;
                    best_j = j;
                }
            }
            back[row + b] = best_j;
            dp[row + b] = best_score;
        }
    }

    // Backtrack the thresholds, starting from the last level (255) and the last class.
    std::vector<int> thresholds;
    int b = L - 1;
    for (int m = n_classes - 1; m >= 1; --m) {
        const int j = back[static_cast<std::size_t>(m) * L + b];
        thresholds.push_back(j);
        b = j;
    }
    std::sort(thresholds.begin(), thresholds.end());
    return thresholds;
}

std::vector<int> apply_thresholds(const ImageView& gray, const std::vector<double>& thresholds)
{
    // gray must already be 1 channel (every caller passes a prepared gray image).
    // Python: labels += (gray > t) for every t
    std::vector<int> labels;
    labels.reserve(static_cast<std::size_t>(gray.height) * gray.width);
    for (int row = 0; row < gray.height; ++row) {
        for (int col = 0; col < gray.width; ++col) {
            const std::uint8_t value = gray.at(row, col, 0);
            int label = 0;
            for (const double t : thresholds) {
                if (value > t) {
                    ++label;
                }
            }
            labels.push_back(label);
        }
    }
    return labels;
}

Image labels_to_gray(const std::vector<int>& labels, int height, int width, int n_classes)
{
    Image segmented(height, width, 1);  // starts all 0
    if (n_classes <= 1) {
        return segmented;  // Python: np.zeros
    }

    // Python: lut = np.round(np.linspace(0, 255, n_classes)).astype(np.uint8)
    // np.linspace computes c * step with step = 255 / (n_classes - 1), and sets the last value to 255 exactly.
    // We do the same (not c * 255 / (n - 1)), so a value like 127.5 rounds exactly like numpy (G1).
    const double step = 255.0 / (n_classes - 1);
    std::vector<std::uint8_t> lut(static_cast<std::size_t>(n_classes));
    for (int c = 0; c < n_classes; ++c) {
        lut[c] = static_cast<std::uint8_t>(std::nearbyint(c * step));
    }
    lut[n_classes - 1] = 255;

    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            segmented.at(row, col, 0) = lut[labels[static_cast<std::size_t>(row) * width + col]];
        }
    }
    return segmented;
}

SpectralResult spectral_threshold(const ImageView& gray, int n_classes)
{
    const Image gray_image = prepare_gray(gray);
    const std::vector<int> thresholds = spectral_thresholds(gray_image.view(), n_classes);
    const std::vector<int> labels =
        apply_thresholds(gray_image.view(), std::vector<double>(thresholds.begin(), thresholds.end()));
    return SpectralResult{labels_to_gray(labels, gray_image.height, gray_image.width, n_classes), thresholds};
}

}  // namespace project4
