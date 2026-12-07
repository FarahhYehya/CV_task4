#pragma once
// a2: Optimal (iterative) thresholding. Python reference: optimal_otsu.py (optimal_threshold*).

#include "project4/common/image.hpp"

namespace project4 {

// The threshold T only, in gray levels (a float, like the Python).
//   1. Start: the 4 corner pixels = background, every other pixel = object. T = (mu_b + mu_o) / 2
//   2. Split: background = gray <= T, object = gray > T
//   3. T_new = (mu_b + mu_o) / 2
//   4. Stop when |T_new - T| < eps, or after max_iter loops
// A flat image (one gray level) returns that level. An empty class returns the image mean.
// img can be gray or color (converted with prepare_gray).
double optimal_threshold_value(const ImageView& img, double eps = 0.5, int max_iter = 100);

// Python returns the tuple (binary, T).
struct OptimalResult
{
    Image binary;  // 255 where gray > T, 0 elsewhere
    double T;      // in gray levels
};

OptimalResult optimal_threshold(const ImageView& img, double eps = 0.5, int max_iter = 100);

}  // namespace project4
