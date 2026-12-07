#pragma once
// b3: Agglomerative (hierarchical) segmentation. Python reference: spectral_agglomerative.py (lines 143-299).
// Theory: plan 1.8.

#include <vector>

#include "project4/common/image.hpp"
#include "project4/common/points.hpp"
#include "project4/segmentation/segmentation_result.hpp"

namespace project4 {

// D16: how the distance between two clusters is measured. Python passes it as a string.
enum class Linkage
{
    single,    // the closest pair of members
    complete,  // the farthest pair of members
    average,   // the size-weighted mean distance between members
    centroid,  // the squared distance between the cluster means
    ward,      // how much the within-cluster sum of squares grows if the two are merged (default)
};

// Bottom-up clustering of weighted points (Python: agglomerative_clustering).
// Every point starts as its own cluster; the two closest clusters are merged until n_clusters remain.
// After a merge the distances are updated with Lance-Williams (single / complete / average)
// or recomputed from the merged mean (centroid / ward).
// Returns the cluster id (0..n_clusters-1) of every input point.
std::vector<int> agglomerative_clustering(const Points& means, const std::vector<double>& counts, int n_clusters,
                                          Linkage linkage = Linkage::ward);

// Segments a gray or color image (Python: agglomerative_segmentation).
// The pixels are first grouped (b0): every gray level, or every color box of bins_per_channel^3.
// Those groups are clustered; every pixel is painted with the TRUE mean of its cluster's pixels.
// Throws std::invalid_argument if n_clusters < 1 or bins_per_channel is not in 1..256.
SegmentationResult agglomerative_segmentation(const ImageView& img, int n_clusters = 5,
                                              Linkage linkage = Linkage::ward, int bins_per_channel = 8);

}  // namespace project4
