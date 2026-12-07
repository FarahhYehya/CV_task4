#pragma once
// b1: K-means segmentation. Python reference: kmeans_segmentation.py. Theory: plan 1.6.

#include <cstdint>
#include <vector>

#include "project4/common/image.hpp"
#include "project4/common/points.hpp"
#include "project4/segmentation/segmentation_result.hpp"

namespace project4 {

// Python kmeans returns the tuple (labels, centers, inertia, n_iter).
struct KMeansResult
{
    std::vector<int> labels;  // the cluster id of every point
    Points centers;           // k cluster means
    double inertia = 0.0;     // sum of weight * squared distance to the own center (lower = better)
    int n_iter = 0;           // iterations used by the returned run
};

// Lloyd's k-means on weighted points (Python: kmeans):
//   1. k centers from greedy k-means++
//   2. every point -> its nearest center
//   3. every center -> the weighted mean of its points
//   4. repeat 2-3 until no label changes, no center moves tol gray levels or more, or max_iter loops.
// Run n_init times from different starts; the run with the lowest inertia is returned.
// Above sample_size points, the n_init starts run on a weighted sample and only the best start
// is refined on all the points.
// weights: one per point; empty = all 1 (Python: weights=None).
// Throws std::invalid_argument if k is not in 1..number of points, or n_init < 1.
KMeansResult kmeans(const Points& features, int k, const std::vector<double>& weights = {}, int n_init = 5,
                    int max_iter = 100, double tol = 1e-2, std::uint64_t seed = 0, int sample_size = 20000);

// Segments a gray or color image with k-means on the pixel values (Python: kmeans_segmentation).
// Every distinct color is clustered once, weighted by its pixel count (exact, much faster).
// k is reduced to the number of distinct colors if the image has fewer.
// labels: 0 = the darkest cluster ... k - 1 = the brightest. segmented: each pixel = its cluster's mean color.
// Throws std::invalid_argument if k < 1 (and for a bad image, see prepare_image).
SegmentationResult kmeans_segmentation(const ImageView& img, int k = 4, int n_init = 5, int max_iter = 100,
                                       double tol = 1e-2, std::uint64_t seed = 0);

}  // namespace project4
