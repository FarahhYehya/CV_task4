#include "project4/segmentation/kmeans.hpp"

#include <algorithm>  // std::min, std::max, std::stable_sort
#include <cmath>      // std::log, std::sqrt
#include <cstddef>    // std::size_t
#include <numeric>    // std::iota
#include <random>     // std::mt19937_64, std::discrete_distribution, std::uniform_int_distribution
#include <stdexcept>  // std::invalid_argument
#include <string>     // std::to_string
#include <utility>    // std::move

#include "project4/common/image_utils.hpp"

namespace project4 {

namespace {  // private to this file

// G4: C++ random numbers differ from numpy's, so the starts differ from Python's (same quality).
using Rng = std::mt19937_64;

// |x|^2 of every point (Python: np.einsum("ij,ij->i", X, X)).
std::vector<double> squared_norms(const Points& points)
{
    std::vector<double> norms(static_cast<std::size_t>(points.count()), 0.0);
    for (int i = 0; i < points.count(); ++i) {
        for (int c = 0; c < points.dims; ++c) {
            norms[static_cast<std::size_t>(i)] += points.at(i, c) * points.at(i, c);
        }
    }
    return norms;
}

// b1.1 (Python _sq_distances): the N x k table of squared distances, point i to center j.
// Same formula as Python: |x - c|^2 = |x|^2 - 2 x.c + |c|^2, then tiny negative values (rounding) -> 0.
// The table is stored in a Points (N rows of k values): distances.at(i, j).
Points sq_distances(const Points& points, const Points& centers, const std::vector<double>& points_sq)
{
    const std::vector<double> centers_sq = squared_norms(centers);
    Points distances(points.count(), centers.count());
    for (int i = 0; i < points.count(); ++i) {
        for (int j = 0; j < centers.count(); ++j) {
            double dot = 0.0;  // x.c
            for (int c = 0; c < points.dims; ++c) {
                dot += points.at(i, c) * centers.at(j, c);
            }
            const double value = dot * -2.0 + points_sq[static_cast<std::size_t>(i)] + centers_sq[static_cast<std::size_t>(j)];
            distances.at(i, j) = std::max(value, 0.0);
        }
    }
    return distances;
}

// Every point -> the column of its smallest distance (Python: np.argmin(dist, axis=1); the first min wins).
std::vector<int> nearest_centers(const Points& distances)
{
    std::vector<int> labels(static_cast<std::size_t>(distances.count()));
    for (int i = 0; i < distances.count(); ++i) {
        int best = 0;
        for (int j = 1; j < distances.dims; ++j) {
            if (distances.at(i, j) < distances.at(i, best)) {
                best = j;
            }
        }
        labels[static_cast<std::size_t>(i)] = best;
    }
    return labels;
}

// Python _weighted_means returns (means, cluster weights).
struct WeightedMeans
{
    Points means;                         // k cluster means (an empty cluster keeps 0)
    std::vector<double> cluster_weights;  // total weight of every cluster (Python: cw)
};

// b1.2 (Python _weighted_means): the weighted mean of every cluster = sum(w * x) / sum(w).
WeightedMeans weighted_means(const Points& points, const std::vector<double>& weights, const std::vector<int>& labels, int k)
{
    WeightedMeans result{Points(k, points.dims), std::vector<double>(static_cast<std::size_t>(k), 0.0)};

    // 1. Sums per cluster (Python: np.bincount(labels, weights=...)), in point order like bincount
    for (int i = 0; i < points.count(); ++i) {
        const int cluster = labels[static_cast<std::size_t>(i)];
        const double weight = weights[static_cast<std::size_t>(i)];
        result.cluster_weights[static_cast<std::size_t>(cluster)] += weight;
        for (int c = 0; c < points.dims; ++c) {
            result.means.at(cluster, c) += weight * points.at(i, c);
        }
    }
    // 2. Divide by the cluster weight (only clusters that have points: no division by 0, G10)
    for (int cluster = 0; cluster < k; ++cluster) {
        const double cluster_weight = result.cluster_weights[static_cast<std::size_t>(cluster)];
        if (cluster_weight > 0) {
            for (int c = 0; c < points.dims; ++c) {
                result.means.at(cluster, c) /= cluster_weight;
            }
        }
    }
    return result;
}

// Copies point `from` of `source` into row `to` of `target` (Python: centers[j] = points[i]).
void copy_point(const Points& source, int from, Points& target, int to)
{
    for (int c = 0; c < source.dims; ++c) {
        target.at(to, c) = source.at(from, c);
    }
}

// b1.3 (Python _kmeans_pp_init): greedy k-means++.
// The first center is a random point (probability ~ weight). Every next center: draw n_trials
// candidates with probability ~ weight * D^2 (D = distance to the closest center so far) and keep
// the candidate that lowers the total weighted D^2 the most. So the centers spread over the data.
Points kmeans_pp_init(const Points& points, const std::vector<double>& weights, int k, Rng& rng,
                      const std::vector<double>& points_sq)
{
    const int n = points.count();
    const int n_trials = 2 + static_cast<int>(std::log(k));
    Points centers(k, points.dims);

    // 1. The first center: a point drawn with probability ~ its weight
    std::discrete_distribution<int> by_weight(weights.begin(), weights.end());
    copy_point(points, by_weight(rng), centers, 0);

    // closest[i] = D^2 of point i to its closest chosen center (so far only center 0)
    Points first_center(1, points.dims);
    copy_point(centers, 0, first_center, 0);
    const Points first_distances = sq_distances(points, first_center, points_sq);
    std::vector<double> closest(first_distances.values);  // N x 1 table = one value per point

    // 2. Every next center
    for (int j = 1; j < k; ++j) {
        std::vector<double> prob(static_cast<std::size_t>(n));
        double total = 0.0;
        for (int i = 0; i < n; ++i) {
            prob[static_cast<std::size_t>(i)] = weights[static_cast<std::size_t>(i)] * closest[static_cast<std::size_t>(i)];
            total += prob[static_cast<std::size_t>(i)];
        }
        if (total <= 0) {  // every point already sits on a center: any point will do
            std::uniform_int_distribution<int> any_point(0, n - 1);
            copy_point(points, any_point(rng), centers, j);
            continue;
        }

        // 2a. Draw the candidates with probability ~ weight * D^2
        std::discrete_distribution<int> by_prob(prob.begin(), prob.end());
        std::vector<int> candidates(static_cast<std::size_t>(n_trials));
        Points candidate_points(n_trials, points.dims);
        for (int t = 0; t < n_trials; ++t) {
            candidates[static_cast<std::size_t>(t)] = by_prob(rng);
            copy_point(points, candidates[static_cast<std::size_t>(t)], candidate_points, t);
        }

        // 2b. d_cand[i][t] = D^2 of point i if candidate t were added (Python: np.minimum(closest, ...))
        Points d_cand = sq_distances(points, candidate_points, points_sq);
        for (int i = 0; i < n; ++i) {
            for (int t = 0; t < n_trials; ++t) {
                d_cand.at(i, t) = std::min(closest[static_cast<std::size_t>(i)], d_cand.at(i, t));
            }
        }

        // 2c. Keep the candidate with the lowest total weighted D^2 (Python: np.argmin(weights @ d_cand))
        int best = 0;
        double best_total = 0.0;
        for (int t = 0; t < n_trials; ++t) {
            double candidate_total = 0.0;
            for (int i = 0; i < n; ++i) {
                candidate_total += weights[static_cast<std::size_t>(i)] * d_cand.at(i, t);
            }
            if (t == 0 || candidate_total < best_total) {
                best = t;
                best_total = candidate_total;
            }
        }
        copy_point(points, candidates[static_cast<std::size_t>(best)], centers, j);
        for (int i = 0; i < n; ++i) {
            closest[static_cast<std::size_t>(i)] = d_cand.at(i, best);
        }
    }
    return centers;
}

// b1.4 (Python _lloyd): one k-means run from the given start centers.
// Python calls _kmeans_pp_init inside _lloyd when init is None; here the caller passes the start
// (k-means++ or the sample's best), which uses the random numbers in the same order.
KMeansResult lloyd(const Points& X, const std::vector<double>& w, const std::vector<double>& X_sq, Points centers,
                   int max_iter, double tol)
{
    const int n = X.count();
    const int k = centers.count();
    std::vector<int> labels(static_cast<std::size_t>(n), -1);  // -1: no label yet, so the first loop never looks "unchanged"

    int n_iter = 0;
    for (n_iter = 1; n_iter <= max_iter; ++n_iter) {
        // 1. Assign every point to its nearest center, then move every center to its points' mean
        const Points dist = sq_distances(X, centers, X_sq);
        std::vector<int> new_labels = nearest_centers(dist);
        WeightedMeans updated = weighted_means(X, w, new_labels, k);

        // 2. Empty clusters: re-seed each one at the currently worst-fitted point
        //    (the largest weight * D^2 to its own center), then recompute the means.
        std::vector<double> cost;  // filled only when a cluster is empty
        for (int cluster = 0; cluster < k; ++cluster) {
            if (updated.cluster_weights[static_cast<std::size_t>(cluster)] != 0) {
                continue;
            }
            if (cost.empty()) {
                cost.resize(static_cast<std::size_t>(n));
                for (int i = 0; i < n; ++i) {
                    cost[static_cast<std::size_t>(i)] = w[static_cast<std::size_t>(i)] * dist.at(i, new_labels[static_cast<std::size_t>(i)]);
                }
            }
            const int far = static_cast<int>(std::max_element(cost.begin(), cost.end()) - cost.begin());  // first max
            copy_point(X, far, updated.means, cluster);
            new_labels[static_cast<std::size_t>(far)] = cluster;
            cost[static_cast<std::size_t>(far)] = -1.0;  // never pick the same point twice
        }
        if (!cost.empty()) {
            updated = weighted_means(X, w, new_labels, k);
        }

        // 3. Stop rules: the largest center move (gray levels) < tol, or no label changed
        double shift = 0.0;
        for (int cluster = 0; cluster < k; ++cluster) {
            shift = std::max(shift, std::sqrt(squared_distance(updated.means, cluster, centers, cluster)));
        }
        const bool unchanged = (new_labels == labels);
        centers = std::move(updated.means);
        labels = std::move(new_labels);
        if (unchanged || shift < tol) {
            break;
        }
    }
    n_iter = std::min(n_iter, max_iter);  // the for loop ends one past max_iter when it never breaks

    // 4. Final assignment to the final centers, and centers = the exact means of it
    KMeansResult result;
    result.labels = nearest_centers(sq_distances(X, centers, X_sq));
    result.centers = weighted_means(X, w, result.labels, k).means;
    result.n_iter = n_iter;
    for (int i = 0; i < n; ++i) {  // inertia = sum of w * |x - its center|^2
        const int cluster = result.labels[static_cast<std::size_t>(i)];
        result.inertia += w[static_cast<std::size_t>(i)] * squared_distance(X, i, result.centers, cluster);
    }
    return result;
}

// Python: X[idx] and X_sq[idx] (the rows listed in idx).
Points select_points(const Points& points, const std::vector<int>& idx)
{
    Points selected(static_cast<int>(idx.size()), points.dims);
    for (int s = 0; s < static_cast<int>(idx.size()); ++s) {
        copy_point(points, idx[static_cast<std::size_t>(s)], selected, s);
    }
    return selected;
}

}  // namespace

// b1.5
KMeansResult kmeans(const Points& features, int k, const std::vector<double>& weights, int n_init, int max_iter,
                    double tol, std::uint64_t seed, int sample_size)
{
    const int n = features.count();
    const std::vector<double> w = weights.empty() ? std::vector<double>(static_cast<std::size_t>(n), 1.0) : weights;
    if (static_cast<int>(w.size()) != n) {
        throw std::invalid_argument("weights must have one value per point");
    }
    if (k < 1 || k > n) {
        throw std::invalid_argument("k must be between 1 and the number of points (" + std::to_string(n) +
                                    "), got " + std::to_string(k));
    }
    if (n_init < 1) {
        throw std::invalid_argument("n_init must be >= 1, got " + std::to_string(n_init));
    }

    Rng rng(seed);
    const std::vector<double> X_sq = squared_norms(features);

    // n_init runs from different k-means++ starts; keep the lowest inertia (the first one on a tie)
    auto best_of = [&](const Points& P, const std::vector<double>& Pw, const std::vector<double>& P_sq) {
        KMeansResult best;
        for (int run = 0; run < n_init; ++run) {
            KMeansResult result = lloyd(P, Pw, P_sq, kmeans_pp_init(P, Pw, k, rng, P_sq), max_iter, tol);
            if (run == 0 || result.inertia < best.inertia) {
                best = std::move(result);
            }
        }
        return best;
    };

    if (n_init == 1 || n <= sample_size) {
        return best_of(features, w, X_sq);
    }

    // Large input: choose the best start on a sample, then refine it on all the points.
    // Drawing points with probability ~ weight is the same as drawing pixels.
    // Python: idx, cnt = np.unique(rng.choice(n, size=sample_size, p=w / w.sum()), return_counts=True)
    std::discrete_distribution<int> by_weight(w.begin(), w.end());
    std::vector<int> times_drawn(static_cast<std::size_t>(n), 0);
    for (int s = 0; s < sample_size; ++s) {
        ++times_drawn[static_cast<std::size_t>(by_weight(rng))];
    }
    std::vector<int> idx;     // the drawn points, in increasing order (like np.unique)
    std::vector<double> cnt;  // how many times each one was drawn = its weight in the sample
    for (int i = 0; i < n; ++i) {
        if (times_drawn[static_cast<std::size_t>(i)] > 0) {
            idx.push_back(i);
            cnt.push_back(times_drawn[static_cast<std::size_t>(i)]);
        }
    }
    if (static_cast<int>(idx.size()) < k) {  // sample too poor: do it the slow way
        return best_of(features, w, X_sq);
    }

    std::vector<double> sample_sq;
    for (const int i : idx) {
        sample_sq.push_back(X_sq[static_cast<std::size_t>(i)]);
    }
    Points start = best_of(select_points(features, idx), cnt, sample_sq).centers;
    return lloyd(features, w, X_sq, std::move(start), max_iter, tol);
}

// b1.6
SegmentationResult kmeans_segmentation(const ImageView& img, int k, int n_init, int max_iter, double tol,
                                       std::uint64_t seed)
{
    if (k < 1) {
        throw std::invalid_argument("k must be a positive integer, got " + std::to_string(k));
    }
    const PreparedImage prepared = prepare_image(img);  // D8: checks the input; gray-in-3-channels -> 1 channel
    const Image& image = prepared.image;
    const bool is_gray = (image.channels == 1);

    // 1. b0 with 256 bins: every distinct color is one point, weighted by its pixel count (exact).
    //    256 bins -> code = B * 65536 + G * 256 + R, the same code and order as the Python.
    const InitialClusters groups = initial_clusters(image.view(), 256);
    const int k_eff = std::min(k, groups.means.count());  // no more clusters than colors

    // 2. k-means on the distinct colors
    const KMeansResult result = kmeans(groups.means, k_eff, groups.counts, n_init, max_iter, tol, seed);

    // 3. Order the clusters from darkest (label 0) to brightest (label k_eff - 1).
    //    Brightness: the gray value, or 0.114 B + 0.587 G + 0.299 R (luminance).
    std::vector<double> brightness(static_cast<std::size_t>(k_eff));
    for (int cluster = 0; cluster < k_eff; ++cluster) {
        const Points& c = result.centers;
        brightness[static_cast<std::size_t>(cluster)] =
            is_gray ? c.at(cluster, 0) : c.at(cluster, 0) * 0.114 + c.at(cluster, 1) * 0.587 + c.at(cluster, 2) * 0.299;
    }
    std::vector<int> order(static_cast<std::size_t>(k_eff));  // order[r] = the cluster with rank r
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return brightness[static_cast<std::size_t>(a)] < brightness[static_cast<std::size_t>(b)];
    });
    std::vector<int> rank(static_cast<std::size_t>(k_eff));  // rank[cluster] = its new label
    for (int r = 0; r < k_eff; ++r) {
        rank[static_cast<std::size_t>(order[static_cast<std::size_t>(r)])] = r;
    }
    const Points sorted_centers = select_points(result.centers, order);

    // 4. Every color -> its cluster's new (brightness) label; every pixel -> its color's label
    std::vector<int> cluster_of_group(result.labels.size());
    for (std::size_t group = 0; group < cluster_of_group.size(); ++group) {
        cluster_of_group[group] = rank[static_cast<std::size_t>(result.labels[group])];
    }
    std::vector<int> labels = pixel_labels(cluster_of_group, groups.inverse);

    // 5. Paint every pixel with its cluster's mean color
    Image segmented = paint_clusters(labels, sorted_centers, image.height, image.width, prepared.restack);
    return SegmentationResult{std::move(segmented), std::move(labels)};
}

}  // namespace project4
