#pragma once
// What every point b method returns, and the one function that paints it.

#include <vector>

#include "project4/common/image.hpp"
#include "project4/common/points.hpp"

namespace project4 {

// Python returns the tuple (segmented, labels).
struct SegmentationResult
{
    Image segmented;          // every pixel painted with its cluster's color (gray: 1 channel, color: 3)
    std::vector<int> labels;  // the cluster id of every pixel, row by row (H * W values). -1 = no cluster
};

// Renumbers ids to 0, 1, 2, ... with no gaps, keeping their order (the smallest id -> 0).
// Python: _, labels = np.unique(assign, return_inverse=True)
std::vector<int> relabel_from_zero(const std::vector<int>& assign);

// Every pixel gets the cluster of its b0 group (Python: cluster_of_initial[inverse]).
// cluster_of_group: the cluster of every group; inverse: the group of every pixel (InitialClusters::inverse).
std::vector<int> pixel_labels(const std::vector<int>& cluster_of_group, const std::vector<int>& inverse);

// Paints every pixel with the color of its cluster: colors.at(label, c), rounded like np.round
// and kept in 0..255. A pixel with label -1 (region growing: unassigned) stays black.
// restack = true: the input was gray stored as 3 equal channels, so the 1-channel colors are
// written to all 3 channels (Python: np.repeat(segmented[..., None], 3, axis=2)).
// labels holds height * width values, row by row.
Image paint_clusters(const std::vector<int>& labels, const Points& colors, int height, int width, bool restack);

}  // namespace project4
