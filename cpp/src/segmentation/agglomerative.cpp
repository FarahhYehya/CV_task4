#include "project4/segmentation/agglomerative.hpp"

#include <algorithm>  // std::min, std::max, std::min_element, std::sort, std::unique, std::lower_bound
#include <cmath>      // std::sqrt
#include <cstddef>    // std::size_t
#include <limits>     // std::numeric_limits
#include <numeric>    // std::iota
#include <stdexcept>  // std::invalid_argument
#include <utility>    // std::move, std::swap

#include "project4/common/image_utils.hpp"

namespace project4 {

namespace {  // private to this file

constexpr double inf = std::numeric_limits<double>::infinity();  // Python: np.inf

// b3.2 (Python _pairwise_distances): the n0 x n0 table of cluster distances at the start
// (stored in a Points: n0 rows of n0 values).
//   ward    : n_i * n_j / (n_i + n_j) * |mu_i - mu_j|^2
//   centroid: |mu_i - mu_j|^2
//   others  : |mu_i - mu_j| (Euclidean)
Points pairwise_distances(const Points& means, const std::vector<double>& counts, Linkage linkage)
{
    const int n0 = means.count();
    Points D(n0, n0);
    for (int i = 0; i < n0; ++i) {
        for (int j = 0; j < n0; ++j) {
            const double sq = squared_distance(means, i, means, j);
            const double ni = counts[static_cast<std::size_t>(i)];
            const double nj = counts[static_cast<std::size_t>(j)];
            if (linkage == Linkage::ward) {
                D.at(i, j) = (ni * nj / (ni + nj)) * sq;
            } else if (linkage == Linkage::centroid) {
                D.at(i, j) = sq;
            } else {
                D.at(i, j) = std::sqrt(sq);
            }
        }
    }
    return D;
}

// Python: _, labels = np.unique(assign, return_inverse=True)
// The cluster representatives, sorted, get the ids 0, 1, 2, ...
std::vector<int> relabel_from_zero(const std::vector<int>& assign)
{
    std::vector<int> representatives = assign;
    std::sort(representatives.begin(), representatives.end());
    representatives.erase(std::unique(representatives.begin(), representatives.end()), representatives.end());

    std::vector<int> labels(assign.size());
    for (std::size_t point = 0; point < assign.size(); ++point) {
        labels[point] = static_cast<int>(
            std::lower_bound(representatives.begin(), representatives.end(), assign[point]) - representatives.begin());
    }
    return labels;
}

}  // namespace

// b3.3
std::vector<int> agglomerative_clustering(const Points& means_in, const std::vector<double>& counts_in, int n_clusters,
                                          Linkage linkage)
{
    const int n0 = static_cast<int>(counts_in.size());
    Points means = means_in;                 // copies: merging changes them
    std::vector<double> counts = counts_in;

    // 1. The distance table; a cluster is never merged with itself (diagonal = inf)
    Points D = pairwise_distances(means, counts, linkage);
    for (int i = 0; i < n0; ++i) {
        D.at(i, i) = inf;
    }

    std::vector<int> assign(static_cast<std::size_t>(n0));  // point -> its current cluster representative
    std::iota(assign.begin(), assign.end(), 0);
    std::vector<bool> alive(static_cast<std::size_t>(n0), true);
    int n_alive = n0;

    while (n_alive > n_clusters) {
        // 2. The closest pair (i, j), i < j. Python: np.argmin over the flat table (the first min wins)
        const int flat = static_cast<int>(std::min_element(D.values.begin(), D.values.end()) - D.values.begin());
        int i = flat / n0;
        int j = flat % n0;
        if (i > j) {
            std::swap(i, j);
        }
        const double ni = counts[static_cast<std::size_t>(i)];
        const double nj = counts[static_cast<std::size_t>(j)];

        // 3. The distance from the merged cluster (kept in i) to every cluster k
        std::vector<double> new_distances(static_cast<std::size_t>(n0));
        if (linkage == Linkage::centroid || linkage == Linkage::ward) {
            // recompute from the merged mean
            for (int c = 0; c < means.dims; ++c) {
                means.at(i, c) = (ni * means.at(i, c) + nj * means.at(j, c)) / (ni + nj);
            }
        }
        for (int k = 0; k < n0; ++k) {
            double& distance = new_distances[static_cast<std::size_t>(k)];
            switch (linkage) {
            case Linkage::single:  // Lance-Williams: min
                distance = std::min(D.at(i, k), D.at(j, k));
                break;
            case Linkage::complete:  // Lance-Williams: max
                distance = std::max(D.at(i, k), D.at(j, k));
                break;
            case Linkage::average:  // Lance-Williams: size-weighted mean
                distance = (ni * D.at(i, k) + nj * D.at(j, k)) / (ni + nj);
                break;
            case Linkage::centroid:
                distance = squared_distance(means, k, means, i);
                break;
            case Linkage::ward: {
                const double nk = counts[static_cast<std::size_t>(k)];
                distance = (nk * (ni + nj) / (nk + ni + nj)) * squared_distance(means, k, means, i);
                break;
            }
            }
        }

        // 4. Write the merged cluster into row/column i, and kill cluster j
        counts[static_cast<std::size_t>(i)] = ni + nj;
        for (int k = 0; k < n0; ++k) {
            if (!alive[static_cast<std::size_t>(k)]) {
                new_distances[static_cast<std::size_t>(k)] = inf;  // dead clusters are never picked
            }
        }
        new_distances[static_cast<std::size_t>(i)] = inf;
        new_distances[static_cast<std::size_t>(j)] = inf;
        for (int k = 0; k < n0; ++k) {
            D.at(i, k) = new_distances[static_cast<std::size_t>(k)];
            D.at(k, i) = new_distances[static_cast<std::size_t>(k)];
            D.at(j, k) = inf;
            D.at(k, j) = inf;
        }
        alive[static_cast<std::size_t>(j)] = false;
        for (int& representative : assign) {
            if (representative == j) {
                representative = i;
            }
        }
        --n_alive;
    }

    // 5. The representatives -> ids 0..n_clusters-1
    return relabel_from_zero(assign);
}

// b3.4
SegmentationResult agglomerative_segmentation(const ImageView& img, int n_clusters, Linkage linkage, int bins_per_channel)
{
    if (n_clusters < 1) {
        throw std::invalid_argument("n_clusters must be >= 1");  // Python has no check here (it would loop wrongly)
    }
    const PreparedImage prepared = prepare_image(img);  // D8: gray-in-3-channels is clustered as gray
    const Image& image = prepared.image;

    // 1. b0: gray levels (exact) or color boxes, each with its pixel count and mean
    const InitialClusters groups = initial_clusters(image.view(), bins_per_channel);
    const int k = std::min(n_clusters, groups.means.count());

    // 2. Cluster the groups, then every pixel gets its group's cluster
    const std::vector<int> cluster_of_initial = agglomerative_clustering(groups.means, groups.counts, k, linkage);
    std::vector<int> labels = pixel_labels(cluster_of_initial, groups.inverse);

    // 3. Every cluster's color = the TRUE mean of its pixels (not of the box means)
    Points cluster_means(k, image.channels);  // sums first
    std::vector<double> cnt(static_cast<std::size_t>(k), 0.0);
    for (int row = 0; row < image.height; ++row) {
        for (int col = 0; col < image.width; ++col) {
            const int cluster = labels[static_cast<std::size_t>(row) * image.width + col];
            cnt[static_cast<std::size_t>(cluster)] += 1.0;
            for (int c = 0; c < image.channels; ++c) {
                cluster_means.at(cluster, c) += image.at(row, col, c);
            }
        }
    }
    for (int cluster = 0; cluster < k; ++cluster) {
        for (int c = 0; c < image.channels; ++c) {  // Python: sums / np.maximum(cnt, 1)
            cluster_means.at(cluster, c) /= std::max(cnt[static_cast<std::size_t>(cluster)], 1.0);
        }
    }

    // 4. Paint every pixel with its cluster's mean
    Image segmented = paint_clusters(labels, cluster_means, image.height, image.width, prepared.restack);
    return SegmentationResult{std::move(segmented), std::move(labels)};
}

}  // namespace project4
