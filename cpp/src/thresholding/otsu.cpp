#include "project4/thresholding/otsu.hpp"

#include <array>
#include <cstdint>

#include "project4/common/image_utils.hpp"

namespace project4 {

int otsu_threshold_value(const ImageView& img)
{
    const Image gray = prepare_gray(img);
    const std::array<std::int64_t, 256> hist = compute_histogram(gray.view());

    // Flat image: no valid split -> T = that level (everything becomes 0).
    const int level = flat_level(hist);
    if (level >= 0) {
        return level;
    }

    std::int64_t n_total = 0;
    for (const std::int64_t count : hist) {
        n_total += count;
    }

    // One pass over the 256 levels, the same maths as the vectorised Python:
    //   p(t)     = hist[t] / N                  probability of level t
    //   omega(t) = sum of p(i) for i <= t       class-0 weight     (np.cumsum(p))
    //   mu(t)    = sum of i * p(i) for i <= t   cumulative mean    (np.cumsum(np.arange(L) * p))
    // mu_T = mu(255) is only known at the end, so first store omega and mu for every t.
    std::array<double, 256> omega{};
    std::array<double, 256> mu{};
    std::array<bool, 256> valid{};  // both classes non-empty (checked with exact integer counts)
    double running_omega = 0.0;
    double running_mu = 0.0;
    std::int64_t running_count = 0;
    for (int t = 0; t < 256; ++t) {
        const double p = static_cast<double>(hist[t]) / static_cast<double>(n_total);
        running_omega += p;
        running_mu += t * p;
        running_count += hist[t];
        omega[t] = running_omega;
        mu[t] = running_mu;
        valid[t] = (running_count > 0) && (running_count < n_total);
    }
    const double mu_T = mu[255];  // mean of the whole image

    // Score every t and keep the FIRST maximum (like np.argmax).
    // Invalid t (an empty class) score 0, so we never divide by 0 (G10).
    int best_t = 0;
    double best_score = 0.0;
    for (int t = 0; t < 256; ++t) {
        double score = 0.0;
        if (valid[t]) {
            const double w = omega[t];
            const double between = mu_T * w - mu[t];
            score = between * between / (w * (1.0 - w));
        }
        if (score > best_score) {  // ">" (not ">="): an equal score later does not win
            best_score = score;
            best_t = t;
        }
    }
    return best_t;
}

OtsuResult otsu_threshold(const ImageView& img)
{
    const Image gray = prepare_gray(img);
    const int T = otsu_threshold_value(gray.view());
    return OtsuResult{binarize(gray.view(), T), T};
}

}  // namespace project4
