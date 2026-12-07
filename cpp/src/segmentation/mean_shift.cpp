#include "project4/segmentation/mean_shift.hpp"

#include <cmath>      // std::sqrt
#include <cstddef>    // std::size_t
#include <stdexcept>  // std::invalid_argument
#include <utility>    // std::move
#include <vector>

#include "project4/common/image_utils.hpp"
#include "project4/common/points.hpp"

namespace project4 {

namespace {  // private to this file

// Safety stop for one climb. A flat window always stops moving after a few steps;
// this only guarantees the loop ends even in a strange case.
constexpr int max_climb_steps = 300;

// Euclidean distance between point a of `left` and point b of `right`.
double distance(const Points& left, int a, const Points& right, int b)
{
    return std::sqrt(squared_distance(left, a, right, b));
}

// One climb from point `start` to the top of its hill (a mode), returned as a 1-point Points:
// window of radius bandwidth -> move it to the weighted mean of the points inside -> repeat
// until it moves less than eps. Every point inside any of the windows is marked visited.
Points climb_to_mode(const Points& points, const std::vector<double>& weights, int start, double bandwidth, double eps,
                     std::vector<bool>& visited)
{
    Points position(1, points.dims);  // the window center, starts on the start point
    for (int c = 0; c < points.dims; ++c) {
        position.at(0, c) = points.at(start, c);
    }

    for (int step = 0; step < max_climb_steps; ++step) {
        // 1. The weighted mean of the points inside the window (distance <= bandwidth)
        Points window_mean(1, points.dims);  // a sum first
        double window_weight = 0.0;
        for (int i = 0; i < points.count(); ++i) {
            if (distance(position, 0, points, i) <= bandwidth) {
                const double weight = weights[static_cast<std::size_t>(i)];
                window_weight += weight;
                for (int c = 0; c < points.dims; ++c) {
                    window_mean.at(0, c) += weight * points.at(i, c);
                }
                visited[static_cast<std::size_t>(i)] = true;
            }
        }
        if (window_weight == 0) {
            break;  // an empty window cannot move (G10: no division by 0)
        }
        for (int c = 0; c < points.dims; ++c) {
            window_mean.at(0, c) /= window_weight;
        }

        // 2. Move the window there (the move = the mean shift vector)
        const double shift = distance(window_mean, 0, position, 0);
        position = std::move(window_mean);

        // 3. Stopped moving -> this is the mode
        if (shift < eps) {
            break;
        }
    }
    return position;
}

// The nearest mode of point i (the first one on a tie).
int nearest_mode(const Points& modes, const Points& points, int i)
{
    int best = 0;
    for (int m = 1; m < modes.count(); ++m) {
        if (squared_distance(modes, m, points, i) < squared_distance(modes, best, points, i)) {
            best = m;
        }
    }
    return best;
}

}  // namespace

SegmentationResult mean_shift_segmentation(const ImageView& img, double bandwidth, int bins_per_channel, double eps)
{
    if (!(bandwidth > 0)) {
        throw std::invalid_argument("bandwidth must be > 0 gray levels");
    }
    if (!(eps > 0)) {
        throw std::invalid_argument("eps must be > 0 gray levels");
    }
    const PreparedImage prepared = prepare_image(img);  // D8: gray-in-3-channels -> 1 channel
    const Image& image = prepared.image;

    // 1. b0: the weighted points (gray levels or color boxes)
    const InitialClusters groups = initial_clusters(image.view(), bins_per_channel);
    const Points& points = groups.means;

    // 2. Climb from every point no window has covered yet.
    // 3. Keep a mode only if it is not within bandwidth / 2 of an earlier mode (else it merges into it).
    Points modes(0, points.dims);  // grows by one row per kept mode
    std::vector<bool> visited(static_cast<std::size_t>(points.count()), false);
    for (int start = 0; start < points.count(); ++start) {
        if (visited[static_cast<std::size_t>(start)]) {
            continue;
        }
        const Points mode = climb_to_mode(points, groups.counts, start, bandwidth, eps, visited);

        bool is_new = true;
        for (int m = 0; m < modes.count() && is_new; ++m) {
            is_new = distance(mode, 0, modes, m) >= bandwidth / 2;
        }
        if (is_new) {
            modes.values.insert(modes.values.end(), mode.values.begin(), mode.values.end());
        }
    }

    // 4. Every group -> its nearest mode; every pixel -> its group's mode
    std::vector<int> cluster_of_group(static_cast<std::size_t>(points.count()));
    for (int group = 0; group < points.count(); ++group) {
        cluster_of_group[static_cast<std::size_t>(group)] = nearest_mode(modes, points, group);
    }
    std::vector<int> labels = pixel_labels(cluster_of_group, groups.inverse);

    // 5. Paint every pixel with its mode's color
    Image segmented = paint_clusters(labels, modes, image.height, image.width, prepared.restack);
    return SegmentationResult{std::move(segmented), std::move(labels)};
}

}  // namespace project4
