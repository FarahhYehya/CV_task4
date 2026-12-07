#pragma once
// a4: Spectral (multi-level) thresholding. Python reference: spectral_agglomerative.py (lines 54-137).

#include <vector>

#include "project4/common/image.hpp"

namespace project4 {

// The (n_classes - 1) thresholds, sorted, in gray levels. They maximise the between-class variance
// (multi-level Otsu), found exactly with dynamic programming over the 256-bin histogram.
// Pixel value v belongs to class c = how many thresholds t have v > t.
// Throws std::invalid_argument if n_classes < 2.
std::vector<int> spectral_thresholds(const ImageView& gray, int n_classes = 3);

// Label of every pixel (row by row): how many thresholds the pixel is above (0..thresholds.size()).
// The thresholds are doubles so local thresholding can pass Optimal's float T too (Python accepts any number).
std::vector<int> apply_thresholds(const ImageView& gray, const std::vector<double>& thresholds);

// Labels 0..n_classes-1 -> evenly spaced gray levels 0..255 (2 classes: 0, 255; 3: 0, 128, 255; ...).
// labels holds height * width values, row by row.
// The caller must make sure: labels.size() == height * width and every label is in 0..n_classes-1
// (apply_thresholds guarantees it). Nothing is checked here, like any other index in C++.
Image labels_to_gray(const std::vector<int>& labels, int height, int width, int n_classes);

// Python returns the tuple (segmented, thresholds).
struct SpectralResult
{
    Image segmented;              // n_classes gray levels
    std::vector<int> thresholds;  // sorted, in gray levels
};

SpectralResult spectral_threshold(const ImageView& gray, int n_classes = 3);

}  // namespace project4
