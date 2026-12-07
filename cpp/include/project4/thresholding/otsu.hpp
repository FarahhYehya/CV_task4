#pragma once
// a3: Otsu thresholding. Python reference: optimal_otsu.py (otsu_threshold*).

#include "project4/common/image.hpp"

namespace project4 {

// The threshold T only, in gray levels (an int, like the Python). Pixels > T are object.
// Tries every t = 0..255 and keeps the FIRST t with the highest between-class variance
//     sigma_B^2(t) = (mu_T * omega(t) - mu(t))^2 / (omega(t) * (1 - omega(t)))
// A t where one class is empty scores 0. A flat image returns its level.
// img can be gray or color (converted with prepare_gray).
int otsu_threshold_value(const ImageView& img);

// Python returns the tuple (binary, T).
struct OtsuResult
{
    Image binary;  // 255 where gray > T, 0 elsewhere
    int T;         // in gray levels
};

OtsuResult otsu_threshold(const ImageView& img);

}  // namespace project4
