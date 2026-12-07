#include "project4/segmentation/region_growing.hpp"

#include <algorithm>  // std::stable_sort
#include <array>      // std::array
#include <cmath>      // std::sqrt
#include <cstdlib>    // std::abs (int)
#include <cstddef>    // std::size_t
#include <cstdint>    // std::int64_t
#include <numeric>    // std::iota
#include <queue>      // std::queue (BFS)
#include <stdexcept>  // std::invalid_argument
#include <utility>    // std::move

#include "project4/common/image_utils.hpp"
#include "project4/common/points.hpp"

namespace project4 {

namespace {  // private to this file

// A step from a pixel to one of its neighbours.
struct Offset
{
    int d_row;
    int d_col;
};

// FIXED neighbour order: the region mean changes after every added pixel,
// so the order can change the result slightly (plan 1.7). Always check in this order.
const std::vector<Offset> four_neighbours = {{-1, 0}, {0, -1}, {0, 1}, {1, 0}};  // up, left, right, down
const std::vector<Offset> eight_neighbours = {                                  // row by row
    {-1, -1}, {-1, 0}, {-1, 1},
    {0, -1},           {0, 1},
    {1, -1},  {1, 0},  {1, 1},
};

// The peak gray levels: the most frequent level first, then the next most frequent level that is
// at least min_gap gray levels away from every chosen peak (so the peaks come from DIFFERENT modes,
// not 68, 69, 70 of the same one), until n_peaks are chosen. Only levels that occur.
// Equal counts: the darker level first. Returns is_peak[level] for every gray level 0..255.
std::array<bool, 256> peak_levels(const std::array<std::int64_t, 256>& hist, int n_peaks, double min_gap)
{
    std::array<int, 256> levels{};
    std::iota(levels.begin(), levels.end(), 0);
    std::stable_sort(levels.begin(), levels.end(), [&](int a, int b) { return hist[a] > hist[b]; });  // most frequent first

    std::array<bool, 256> is_peak{};  // all false
    std::vector<int> chosen;
    for (const int level : levels) {
        if (static_cast<int>(chosen.size()) == n_peaks || hist[level] == 0) {
            break;  // enough peaks, or no more levels that occur
        }
        bool far_from_chosen = true;
        for (const int peak : chosen) {
            far_from_chosen = far_from_chosen && std::abs(level - peak) >= min_gap;
        }
        if (far_from_chosen) {
            chosen.push_back(level);
            is_peak[level] = true;
        }
    }
    return is_peak;
}

// Automatic seeds: every pixel whose gray level is a peak level, row by row.
// The peaks are at least T apart (T = the growing threshold: closer levels would grow into one region anyway).
std::vector<Seed> automatic_seeds(const Image& gray, int n_peaks, double T)
{
    const std::array<bool, 256> is_peak = peak_levels(compute_histogram(gray.view()), n_peaks, T);
    std::vector<Seed> seeds;
    for (int row = 0; row < gray.height; ++row) {
        for (int col = 0; col < gray.width; ++col) {
            if (is_peak[gray.at(row, col, 0)]) {
                seeds.push_back(Seed{row, col});
            }
        }
    }
    return seeds;
}

// Distance between a pixel and a region's current mean (= sum / count):
// gray: |value - mean|; color: Euclidean distance over B, G, R.
double distance_to_mean(const Image& image, int row, int col, const std::vector<double>& region_sum, double region_count)
{
    double sq = 0.0;
    for (int c = 0; c < image.channels; ++c) {
        const double diff = image.at(row, col, c) - region_sum[static_cast<std::size_t>(c)] / region_count;
        sq += diff * diff;
    }
    return std::sqrt(sq);
}

}  // namespace

SegmentationResult region_growing_segmentation(const ImageView& img, double T, Connectivity connectivity, int n_peaks,
                                               const std::vector<Seed>& seeds)
{
    if (!(T > 0)) {
        throw std::invalid_argument("T must be > 0 gray levels");
    }
    const PreparedImage prepared = prepare_image(img);  // D8: gray-in-3-channels -> 1 channel
    const Image& image = prepared.image;
    const int height = image.height;
    const int width = image.width;
    const int dims = image.channels;

    // 1. The seeds: given, or the pixels at the n_peaks most frequent gray levels
    std::vector<Seed> seed_pixels = seeds;
    if (seed_pixels.empty()) {
        if (n_peaks < 1) {
            throw std::invalid_argument("n_peaks must be >= 1");
        }
        seed_pixels = automatic_seeds(to_grayscale(image.view()), n_peaks, T);
    }
    for (const Seed& seed : seed_pixels) {
        if (seed.row < 0 || seed.row >= height || seed.col < 0 || seed.col >= width) {
            throw std::invalid_argument("every seed (x, y) must be inside the image");
        }
    }

    const std::vector<Offset>& neighbours = (connectivity == Connectivity::eight) ? eight_neighbours : four_neighbours;
    auto pixel_index = [width](int row, int col) { return static_cast<std::size_t>(row) * width + col; };

    std::vector<int> labels(static_cast<std::size_t>(height) * width, -1);  // -1 = no region yet
    std::vector<double> region_sums;    // the value sums of every region: region r, channel c -> r * dims + c
    std::vector<double> region_counts;  // the pixel count of every region
    int n_regions = 0;

    // 2. Grow one region from every seed that no region has reached yet
    for (const Seed& seed : seed_pixels) {
        if (labels[pixel_index(seed.row, seed.col)] != -1) {
            continue;  // already inside a region
        }
        const int region = n_regions++;

        // 2a. The new region = the seed alone: its mean = the seed's value
        labels[pixel_index(seed.row, seed.col)] = region;
        std::vector<double> sum(static_cast<std::size_t>(dims));  // this region's value sums (mean = sum / count)
        for (int c = 0; c < dims; ++c) {
            sum[static_cast<std::size_t>(c)] = image.at(seed.row, seed.col, c);
        }
        double count = 1.0;

        // 2b. BFS: pop a pixel, add each similar neighbour that has no region, push it
        std::queue<Seed> frontier;  // pixels added to the region whose neighbours are not checked yet
        frontier.push(seed);
        while (!frontier.empty()) {
            const Seed current = frontier.front();
            frontier.pop();
            for (const Offset& offset : neighbours) {
                const int row = current.row + offset.d_row;
                const int col = current.col + offset.d_col;
                if (row < 0 || row >= height || col < 0 || col >= width) {
                    continue;  // outside the image
                }
                if (labels[pixel_index(row, col)] != -1 || distance_to_mean(image, row, col, sum, count) >= T) {
                    continue;  // already in a region, or not similar enough
                }
                labels[pixel_index(row, col)] = region;
                for (int c = 0; c < dims; ++c) {  // the mean is updated right away (running mean)
                    sum[static_cast<std::size_t>(c)] += image.at(row, col, c);
                }
                count += 1.0;
                frontier.push(Seed{row, col});
            }
        }

        // 2c. The region is finished: keep its sums and count for its color
        region_sums.insert(region_sums.end(), sum.begin(), sum.end());
        region_counts.push_back(count);
    }

    // 3. Every region's color = its mean; unreached pixels (-1) stay black
    Points region_means(n_regions, dims);
    for (int region = 0; region < n_regions; ++region) {
        for (int c = 0; c < dims; ++c) {
            region_means.at(region, c) = region_sums[static_cast<std::size_t>(region) * dims + c] /
                                         region_counts[static_cast<std::size_t>(region)];
        }
    }
    Image segmented = paint_clusters(labels, region_means, height, width, prepared.restack);
    return SegmentationResult{std::move(segmented), std::move(labels)};
}

}  // namespace project4
