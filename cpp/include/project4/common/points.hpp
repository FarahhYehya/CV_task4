#pragma once
// Points in feature space (Python: an (N, d) float64 array), used by every segmentation method.

#include <cmath>    // std::sqrt
#include <cstddef>  // std::size_t
#include <vector>   // std::vector

namespace project4 {

// N points with `dims` values each (1 for gray, 3 for B, G, R), stored row by row:
// value c of point i = values[i * dims + c].
struct Points
{
    std::vector<double> values;
    int dims = 1;

    Points() = default;

    // count points, every value starts at 0 (Python: np.zeros((count, dims)))
    Points(int count, int dims)
        : values(static_cast<std::size_t>(count) * static_cast<std::size_t>(dims), 0.0), dims(dims)
    {
    }

    int count() const { return static_cast<int>(values.size()) / dims; }

    double& at(int point, int c) { return values[index(point, c)]; }       // write: points.at(i, c) = 5.0;
    double at(int point, int c) const { return values[index(point, c)]; }  // read from a const Points

private:
    // the one place that knows how (point, c) maps to a position in values
    std::size_t index(int point, int c) const
    {
        return static_cast<std::size_t>(point) * static_cast<std::size_t>(dims) + static_cast<std::size_t>(c);
    }
};

// |a - b|^2: the squared Euclidean distance between point a of `left` and point b of `right`
// (both have the same dims). inline: this header is included by several .cpp files.
inline double squared_distance(const Points& left, int a, const Points& right, int b)
{
    double sq = 0.0;
    for (int c = 0; c < left.dims; ++c) {
        const double diff = left.at(a, c) - right.at(b, c);
        sq += diff * diff;
    }
    return sq;
}

// |a - b|: the Euclidean distance (in gray levels) between point a of `left` and point b of `right`.
inline double distance(const Points& left, int a, const Points& right, int b)
{
    return std::sqrt(squared_distance(left, a, right, b));
}

// Copies point `from` of `source` into row `to` of `target` (Python: target[to] = source[from]).
inline void copy_point(const Points& source, int from, Points& target, int to)
{
    for (int c = 0; c < source.dims; ++c) {
        target.at(to, c) = source.at(from, c);
    }
}

}  // namespace project4
