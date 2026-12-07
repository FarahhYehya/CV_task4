// The Python module "project4". The ONLY file that includes pybind11:
// it converts numpy <-> Image/ImageView and calls the C++ core.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // std::vector <-> list, std::optional <-> None (thresholds, seeds)

#include <algorithm>
#include <cctype>  // std::tolower
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "project4/common/image.hpp"
#include "project4/common/image_utils.hpp"
#include "project4/segmentation/agglomerative.hpp"
#include "project4/segmentation/kmeans.hpp"
#include "project4/segmentation/mean_shift.hpp"
#include "project4/segmentation/region_growing.hpp"
#include "project4/segmentation/segmentation_result.hpp"
#include "project4/thresholding/local.hpp"
#include "project4/thresholding/optimal.hpp"
#include "project4/thresholding/otsu.hpp"
#include "project4/thresholding/spectral.hpp"

namespace py = pybind11;

using project4::Connectivity;
using project4::Image;
using project4::ImageView;
using project4::Linkage;
using project4::Seed;
using project4::ThresholdMethod;

namespace {  // private to this file

// A uint8 numpy array stored row by row (C order).
using UInt8Array = py::array_t<std::uint8_t, py::array::c_style>;

// numpy (H, W) or (H, W, C) -> an ImageView on the SAME memory (zero-copy in).
// The numpy array must stay alive while the view is used; it does, because the caller holds it.
ImageView to_image_view(const UInt8Array& array)
{
    if (array.ndim() != 2 && array.ndim() != 3) {
        throw std::invalid_argument("expected a 2-D (gray) or 3-D (color) uint8 image");  // -> Python ValueError
    }

    // The C++ core indexes pixels with int. Reject images whose byte count doesn't fit in an int
    // (more than ~2.1 GB), so an index can never overflow and read outside the image.
    if (array.nbytes() > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("image is too large");
    }

    ImageView view;
    view.data = array.data();
    view.height = static_cast<int>(array.shape(0));
    view.width = static_cast<int>(array.shape(1));
    view.channels = (array.ndim() == 3) ? static_cast<int>(array.shape(2)) : 1;
    view.row_stride = static_cast<int>(array.strides(0));  // bytes from one row to the next
    return view;
}

// A C++ vector -> numpy WITHOUT copying the values (zero-copy out).
// The vector moves to the heap; a capsule deletes it when numpy no longer needs the array.
template <typename T>
py::array_t<T> hand_over_to_numpy(std::vector<T>&& values, const std::vector<py::ssize_t>& shape)
{
    auto owned = std::make_unique<std::vector<T>>(std::move(values));
    T* data = owned->data();

    py::capsule owner(owned.get(), [](void* p) { delete static_cast<std::vector<T>*>(p); });
    owned.release();  // the capsule owns the vector now

    return py::array_t<T>(shape, data, owner);
}

// Image -> numpy, zero-copy. gray -> (H, W) like the Python version; color -> (H, W, C)
UInt8Array to_numpy(Image&& image)
{
    std::vector<py::ssize_t> shape{image.height, image.width};
    if (image.channels > 1) {
        shape.push_back(image.channels);
    }
    return hand_over_to_numpy(std::move(image.data), shape);
}

// Segmentation labels (H * W values, row by row) -> an int32 numpy array (H, W), zero-copy.
// Python returns labels as int32 too. (int is 32 bits with MSVC and GCC/Clang on 64-bit systems.)
py::array_t<int> labels_to_numpy(std::vector<int>&& labels, int height, int width)
{
    return hand_over_to_numpy(std::move(labels), {height, width});
}

// Python returns the tuple (segmented, labels).
py::tuple segmentation_to_python(project4::SegmentationResult&& result)
{
    const int height = result.segmented.height;
    const int width = result.segmented.width;
    return py::make_tuple(to_numpy(std::move(result.segmented)),
                          labels_to_numpy(std::move(result.labels), height, width));
}

// D16: Python passes the inner method as a string, C++ uses an enum class.
ThresholdMethod to_threshold_method(const std::string& method)
{
    if (method == "optimal") {
        return ThresholdMethod::optimal;
    }
    if (method == "otsu") {
        return ThresholdMethod::otsu;
    }
    if (method == "spectral") {
        return ThresholdMethod::spectral;
    }
    throw std::invalid_argument("method must be 'optimal', 'otsu' or 'spectral'");  // -> Python ValueError
}

// The per-block thresholds -> a numpy float64 array of shape (blocks_down, blocks_across, n_thresholds).
// A copy, on purpose: it holds only a few numbers per block (the image itself is never copied).
py::array_t<double> block_thresholds_to_numpy(const project4::LocalResult& result)
{
    py::array_t<double> thresholds({result.blocks_down, result.blocks_across, result.n_thresholds});
    std::copy(result.thresholds.begin(), result.thresholds.end(), thresholds.mutable_data());
    return thresholds;
}

// Binds point a (thresholding). Every function keeps the Python name, parameters and defaults,
// and returns the same tuple as the Python reference.
void bind_thresholding(py::module_& thresholding)
{
    thresholding.def(
        "optimal_threshold",
        [](const UInt8Array& img, double eps, int max_iter) {
            project4::OptimalResult result = project4::optimal_threshold(to_image_view(img), eps, max_iter);
            return py::make_tuple(to_numpy(std::move(result.binary)), result.T);
        },
        "Optimal (iterative) thresholding -> (binary, T). Same as optimal_otsu.optimal_threshold",
        py::arg("img").noconvert(), py::arg("eps") = 0.5, py::arg("max_iter") = 100);

    thresholding.def(
        "otsu_threshold",
        [](const UInt8Array& img) {
            project4::OtsuResult result = project4::otsu_threshold(to_image_view(img));
            return py::make_tuple(to_numpy(std::move(result.binary)), result.T);
        },
        "Otsu thresholding -> (binary, T). Same as optimal_otsu.otsu_threshold",
        py::arg("img").noconvert());

    thresholding.def(
        "spectral_threshold",
        [](const UInt8Array& gray, int n_classes) {
            project4::SpectralResult result = project4::spectral_threshold(to_image_view(gray), n_classes);
            return py::make_tuple(to_numpy(std::move(result.segmented)), result.thresholds);  // vector -> list
        },
        "Spectral (multi-level) thresholding -> (segmented, thresholds). "
        "Same as spectral_agglomerative.spectral_threshold",
        py::arg("gray").noconvert(), py::arg("n_classes") = 3);

    thresholding.def(
        "local_threshold",
        [](const UInt8Array& img, int block_size, const std::string& method, int n_classes, double min_std) {
            project4::LocalResult result = project4::local_threshold(to_image_view(img), block_size,
                                                                     to_threshold_method(method), n_classes, min_std);
            py::array_t<double> thresholds = block_thresholds_to_numpy(result);
            return py::make_tuple(to_numpy(std::move(result.segmented)), thresholds);
        },
        "Local (block) thresholding -> (segmented, thresholds). thresholds has the shape "
        "(blocks_down, blocks_across, n_thresholds), in gray levels. method: 'optimal', 'otsu' or 'spectral'. "
        "A block whose std <= min_std (gray levels) uses the whole image's threshold(s)",
        py::arg("img").noconvert(), py::arg("block_size") = 64, py::arg("method") = "otsu",
        py::arg("n_classes") = 3, py::arg("min_std") = 0.0);
}

// D16: Python passes the linkage as a string (any case: Python does linkage.lower()), C++ uses an enum class.
Linkage to_linkage(std::string linkage)
{
    std::transform(linkage.begin(), linkage.end(), linkage.begin(),
                   [](unsigned char letter) { return static_cast<char>(std::tolower(letter)); });
    if (linkage == "single") {
        return Linkage::single;
    }
    if (linkage == "complete") {
        return Linkage::complete;
    }
    if (linkage == "average") {
        return Linkage::average;
    }
    if (linkage == "centroid") {
        return Linkage::centroid;
    }
    if (linkage == "ward") {
        return Linkage::ward;
    }
    throw std::invalid_argument("Unknown linkage '" + linkage + "'");  // the same message as Python
}

// Python passes the connectivity as the number 4 or 8.
Connectivity to_connectivity(int connectivity)
{
    if (connectivity == 4) {
        return Connectivity::four;
    }
    if (connectivity == 8) {
        return Connectivity::eight;
    }
    throw std::invalid_argument("connectivity must be 4 or 8");
}

// Python seeds: a list of (x, y) = (column, row) points, or None for the automatic seeds.
std::vector<Seed> to_seeds(const std::optional<std::vector<std::pair<int, int>>>& seeds)
{
    std::vector<Seed> converted;
    if (seeds) {
        for (const auto& [x, y] : *seeds) {
            converted.push_back(Seed{y, x});  // Seed is {row, col}
        }
    }
    return converted;
}

// Binds point b (segmentation). Same Python names, parameters and defaults as the Python reference
// (k-means, agglomerative); every method returns (segmented, labels).
void bind_segmentation(py::module_& segmentation)
{
    segmentation.def(
        "kmeans_segmentation",
        [](const UInt8Array& img, int k, int n_init, int max_iter, double tol, std::uint64_t seed) {
            return segmentation_to_python(
                project4::kmeans_segmentation(to_image_view(img), k, n_init, max_iter, tol, seed));
        },
        "K-means segmentation -> (segmented, labels). labels: 0 = darkest cluster. "
        "Same as kmeans_segmentation.kmeans_segmentation (other random numbers: G4)",
        py::arg("img").noconvert(), py::arg("k") = 4, py::arg("n_init") = 5, py::arg("max_iter") = 100,
        py::arg("tol") = 1e-2, py::arg("seed") = 0);

    segmentation.def(
        "region_growing_segmentation",
        [](const UInt8Array& img, double T, int connectivity, int n_peaks,
           const std::optional<std::vector<std::pair<int, int>>>& seeds) {
            return segmentation_to_python(project4::region_growing_segmentation(
                to_image_view(img), T, to_connectivity(connectivity), n_peaks, to_seeds(seeds)));
        },
        "Region growing -> (segmented, labels). T in gray levels, connectivity 4 or 8, seeds: list of (x, y) "
        "or None (= every pixel at the n_peaks peak gray levels: most frequent first, at least T apart). "
        "labels -1 = not reached (black)",
        py::arg("img").noconvert(), py::arg("T") = 20.0, py::arg("connectivity") = 4, py::arg("n_peaks") = 3,
        py::arg("seeds") = py::none());

    segmentation.def(
        "agglomerative_segmentation",
        [](const UInt8Array& img, int n_clusters, const std::string& linkage, int bins_per_channel) {
            return segmentation_to_python(project4::agglomerative_segmentation(
                to_image_view(img), n_clusters, to_linkage(linkage), bins_per_channel));
        },
        "Agglomerative segmentation -> (segmented, labels). linkage: single, complete, average, centroid, ward. "
        "Same as spectral_agglomerative.agglomerative_segmentation",
        py::arg("img").noconvert(), py::arg("n_clusters") = 5, py::arg("linkage") = "ward",
        py::arg("bins_per_channel") = 8);

    segmentation.def(
        "mean_shift_segmentation",
        [](const UInt8Array& img, double bandwidth, int bins_per_channel, double eps) {
            return segmentation_to_python(
                project4::mean_shift_segmentation(to_image_view(img), bandwidth, bins_per_channel, eps));
        },
        "Mean shift segmentation (flat window on the colors) -> (segmented, labels). "
        "bandwidth and eps in gray levels",
        py::arg("img").noconvert(), py::arg("bandwidth") = 30.0, py::arg("bins_per_channel") = 16,
        py::arg("eps") = 0.5);

    segmentation.def(
        "random_color_labels",
        [](const py::array_t<int, py::array::c_style>& labels, std::uint64_t seed) {
            if (labels.ndim() != 2) {
                throw std::invalid_argument("labels must be a 2-D (H, W) array");
            }
            const int height = static_cast<int>(labels.shape(0));
            const int width = static_cast<int>(labels.shape(1));
            const std::vector<int> values(labels.data(), labels.data() + labels.size());  // a few bytes per pixel
            return to_numpy(project4::random_color_labels(values, height, width, seed));
        },
        "Display helper: every cluster id -> a random BGR color (H, W, 3); -1 -> black. "
        "Same idea as spectral_agglomerative.random_color_labels (other random numbers: G4)",
        py::arg("labels").noconvert(), py::arg("seed") = 0);
}

}  // namespace

PYBIND11_MODULE(project4, m)
{
    m.doc() = "Project 4: thresholding (point a) and segmentation (point b) in C++";

    // B7: one submodule per point
    py::module_ thresholding = m.def_submodule("thresholding", "Point a: optimal, otsu, spectral, local thresholding");
    bind_thresholding(thresholding);
    py::module_ segmentation =
        m.def_submodule("segmentation", "Point b: k-means, region growing, agglomerative, mean shift");
    bind_segmentation(segmentation);

    m.def(
        "to_grayscale",
        [](const UInt8Array& img) { return to_numpy(project4::to_grayscale(to_image_view(img))); },
        "BGR -> gray (0.299 R + 0.587 G + 0.114 B), same result as spectral_agglomerative.to_grayscale",
        // noconvert: refuse (TypeError) instead of silently copying a non-uint8 or non-contiguous array (G12)
        py::arg("img").noconvert());

    m.def(
        "compute_histogram",
        [](const UInt8Array& gray) {
            if (gray.ndim() != 2) {
                throw std::invalid_argument("gray must be a 2-D (H, W) image");  // -> Python ValueError
            }
            return project4::compute_histogram(to_image_view(gray));  // std::array -> list of 256 ints
        },
        "Count of every gray level 0..255 of a gray image. Same as spectral_agglomerative.compute_histogram, "
        "but the counts are exact ints (Python returns float64 counts, G2)",
        py::arg("gray").noconvert());
}
