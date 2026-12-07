#include "project4/common/image_utils.hpp"

#include <algorithm>  // std::clamp, std::sort, std::unique, std::lower_bound, std::max_element
#include <cmath>      // std::nearbyint
#include <random>     // std::mt19937_64 (random_color_labels)
#include <stdexcept>  // std::invalid_argument
#include <utility>    // std::move

namespace project4 {

namespace {  // private to this file

// Python: np.clip(np.round(0.299 * r + 0.587 * g + 0.114 * b), 0, 255).astype(np.uint8)
std::uint8_t luminance(std::uint8_t b, std::uint8_t g, std::uint8_t r)
{
    // same order of operations as the Python, in double (= float64), so the result matches exactly
    const double gray = 0.299 * r + 0.587 * g + 0.114 * b;
    return round_to_uint8(gray);
}

}  // namespace

std::uint8_t round_to_uint8(double value)
{
    // std::nearbyint rounds half to even, like np.round (std::round would give 3 for 2.5, see G1)
    return static_cast<std::uint8_t>(std::clamp(std::nearbyint(value), 0.0, 255.0));
}

Image to_grayscale(const ImageView& img)
{
    // 0 or 2 channels: there is no B, G, R to read (Python would fail with IndexError)
    if (img.channels != 1 && img.channels < 3) {
        throw std::invalid_argument("to_grayscale: expected 1 channel (gray) or at least 3 channels (BGR)");
    }

    Image gray(img.height, img.width, 1);

    for (int row = 0; row < img.height; ++row) {
        for (int col = 0; col < img.width; ++col) {
            if (img.channels == 1) {
                gray.at(row, col, 0) = img.at(row, col, 0);  // already gray: copy
            } else {
                // OpenCV order: channel 0 = B, 1 = G, 2 = R
                gray.at(row, col, 0) = luminance(img.at(row, col, 0), img.at(row, col, 1), img.at(row, col, 2));
            }
        }
    }
    return gray;
}

std::array<std::int64_t, 256> compute_histogram(const ImageView& gray)
{
    std::array<std::int64_t, 256> hist{};  // {} = every count starts at 0

    for (int row = 0; row < gray.height; ++row) {
        for (int col = 0; col < gray.width; ++col) {
            for (int channel = 0; channel < gray.channels; ++channel) {
                ++hist[gray.at(row, col, channel)];
            }
        }
    }
    return hist;
}

int flat_level(const std::array<std::int64_t, 256>& hist)
{
    int level = -1;
    for (int i = 0; i < 256; ++i) {
        if (hist[i] > 0) {
            if (level >= 0) {
                return -1;  // a second level is present: not flat
            }
            level = i;
        }
    }
    return level;
}

PreparedImage prepare_image(const ImageView& img)
{
    // Python: if img.size == 0: raise ValueError("Image is empty")
    if (img.height == 0 || img.width == 0 || img.channels == 0) {
        throw std::invalid_argument("Image is empty");
    }
    // Python: only H x W (x 1), H x W x 3 and H x W x 4 are accepted
    if (img.channels != 1 && img.channels != 3 && img.channels != 4) {
        throw std::invalid_argument("Expected a gray (H x W) or color (H x W x 3) image");
    }

    // 1. Gray input: copy it as it is.
    if (img.channels == 1) {
        return PreparedImage{to_grayscale(img), false};  // to_grayscale copies a 1-channel image
    }

    // 2. Color input: is it gray stored as 3 equal channels (B == G == R for every pixel)?
    //    Python: np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 1], img[..., 2])
    bool restack = true;
    for (int row = 0; row < img.height && restack; ++row) {
        for (int col = 0; col < img.width && restack; ++col) {
            const std::uint8_t b = img.at(row, col, 0);
            restack = (b == img.at(row, col, 1)) && (b == img.at(row, col, 2));
        }
    }

    // 3. Copy the pixels we keep: channel 0 only (restack), or B, G, R (alpha is dropped).
    const int channels_kept = restack ? 1 : 3;
    Image prepared(img.height, img.width, channels_kept);
    for (int row = 0; row < img.height; ++row) {
        for (int col = 0; col < img.width; ++col) {
            for (int channel = 0; channel < channels_kept; ++channel) {
                prepared.at(row, col, channel) = img.at(row, col, channel);
            }
        }
    }
    return PreparedImage{std::move(prepared), restack};
}

Image prepare_gray(const ImageView& img)
{
    // Python: prepare_gray = check the input, then to_grayscale (luminance for BGR, copy for gray).
    // A restacked image is already 1 channel; its value equals the luminance of (v, v, v) = v.
    const PreparedImage prepared = prepare_image(img);
    return to_grayscale(prepared.image.view());
}

Image binarize(const ImageView& gray, double T)
{
    // Python: ((gray > T) * 255).astype(np.uint8)
    Image binary(gray.height, gray.width, 1);  // starts all 0 (background)
    for (int row = 0; row < gray.height; ++row) {
        for (int col = 0; col < gray.width; ++col) {
            if (gray.at(row, col, 0) > T) {
                binary.at(row, col, 0) = 255;  // object
            }
        }
    }
    return binary;
}

InitialClusters initial_clusters(const ImageView& img, int bins_per_channel)
{
    if (bins_per_channel < 1 || bins_per_channel > 256) {
        throw std::invalid_argument("bins_per_channel must be between 1 and 256");
    }
    const int n_pixels = img.height * img.width;

    // 1. One code per pixel (row by row).
    //    gray : the gray value
    //    color: q = value * bins / 256 per channel (its box), code = (qB * bins + qG) * bins + qR
    std::vector<std::int64_t> codes(static_cast<std::size_t>(n_pixels));
    for (int row = 0; row < img.height; ++row) {
        for (int col = 0; col < img.width; ++col) {
            std::int64_t code = 0;
            if (img.channels == 1) {
                code = img.at(row, col, 0);
            } else {
                for (int channel = 0; channel < img.channels; ++channel) {
                    const std::int64_t box = (static_cast<std::int64_t>(img.at(row, col, channel)) * bins_per_channel) / 256;
                    code = code * bins_per_channel + box;
                }
            }
            codes[static_cast<std::size_t>(row) * img.width + col] = code;
        }
    }

    // 2. The distinct codes, sorted: one group each (D15: what np.unique does).
    std::vector<std::int64_t> distinct_codes = codes;
    std::sort(distinct_codes.begin(), distinct_codes.end());
    distinct_codes.erase(std::unique(distinct_codes.begin(), distinct_codes.end()), distinct_codes.end());
    const int n_groups = static_cast<int>(distinct_codes.size());

    // 3. Every pixel -> its group (the position of its code in the sorted list),
    //    and add the pixel to its group's count and value sums.
    InitialClusters groups{Points(n_groups, img.channels), std::vector<double>(static_cast<std::size_t>(n_groups), 0.0),
                           std::vector<int>(static_cast<std::size_t>(n_pixels))};
    for (int row = 0; row < img.height; ++row) {
        for (int col = 0; col < img.width; ++col) {
            const std::size_t pixel = static_cast<std::size_t>(row) * img.width + col;
            const int group = static_cast<int>(
                std::lower_bound(distinct_codes.begin(), distinct_codes.end(), codes[pixel]) - distinct_codes.begin());
            groups.inverse[pixel] = group;
            groups.counts[static_cast<std::size_t>(group)] += 1.0;
            for (int channel = 0; channel < img.channels; ++channel) {
                groups.means.at(group, channel) += img.at(row, col, channel);  // a sum for now
            }
        }
    }

    // 4. Sums -> means (Python: np.bincount(inverse, weights=feats[:, c]) / counts)
    for (int group = 0; group < n_groups; ++group) {
        for (int channel = 0; channel < img.channels; ++channel) {
            groups.means.at(group, channel) /= groups.counts[static_cast<std::size_t>(group)];
        }
    }
    return groups;
}

Image random_color_labels(const std::vector<int>& labels, int height, int width, std::uint64_t seed)
{
    // Python: palette = rng.integers(40, 256, size=(labels.max() + 1, 3)); return palette[labels]
    const int n_labels = labels.empty() ? 0 : *std::max_element(labels.begin(), labels.end()) + 1;

    // 1. One random color per label, drawn in the same order as numpy fills (label 0: B, G, R, label 1: ...)
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> channel_value(40, 255);
    std::vector<std::uint8_t> palette(static_cast<std::size_t>(n_labels) * 3);
    for (std::uint8_t& value : palette) {
        value = static_cast<std::uint8_t>(channel_value(rng));
    }

    // 2. Paint every pixel with its label's color. Label -1 (unassigned) stays black (Image starts at 0).
    Image colored(height, width, 3);
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const int label = labels[static_cast<std::size_t>(row) * width + col];
            if (label < 0) {
                continue;
            }
            for (int channel = 0; channel < 3; ++channel) {
                colored.at(row, col, channel) = palette[static_cast<std::size_t>(label) * 3 + channel];
            }
        }
    }
    return colored;
}

}  // namespace project4
