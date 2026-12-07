#include "project4/segmentation/segmentation_result.hpp"

#include "project4/common/image_utils.hpp"

namespace project4 {

std::vector<int> pixel_labels(const std::vector<int>& cluster_of_group, const std::vector<int>& inverse)
{
    std::vector<int> labels(inverse.size());
    for (std::size_t pixel = 0; pixel < inverse.size(); ++pixel) {
        labels[pixel] = cluster_of_group[static_cast<std::size_t>(inverse[pixel])];
    }
    return labels;
}

Image paint_clusters(const std::vector<int>& labels, const Points& colors, int height, int width, bool restack)
{
    const int out_channels = restack ? 3 : colors.dims;
    Image segmented(height, width, out_channels);  // starts all 0 = black

    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const int label = labels[static_cast<std::size_t>(row) * width + col];
            if (label < 0) {
                continue;  // unassigned pixel: stays black
            }
            for (int channel = 0; channel < out_channels; ++channel) {
                // restack: the one gray value goes to B, G and R
                const int color_channel = restack ? 0 : channel;
                segmented.at(row, col, channel) = round_to_uint8(colors.at(label, color_channel));
            }
        }
    }
    return segmented;
}

}  // namespace project4
