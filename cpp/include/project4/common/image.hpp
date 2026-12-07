#pragma once
// Include this header only once per .cpp file, even if it is #included many times.

#include <cstddef>  // std::size_t
#include <cstdint>  // std::uint8_t
#include <vector>   // std::vector

namespace project4 {

// A read-only window onto pixels that someone else owns (an Image, or a numpy array).
// It never allocates or frees memory, so passing a view around is cheap: one pointer + 4 ints.
struct ImageView
{
    const std::uint8_t* data = nullptr;  // pointer to const: we can read the pixels, never change them
    int height = 0;
    int width = 0;
    int channels = 0;
    int row_stride = 0;  // bytes from the start of one row to the start of the next.
                         // Usually width * channels, but bigger when the view is a block
                         // inside a bigger image (local thresholding).

    std::uint8_t at(int row, int col, int channel) const
    {
        // the pixels are stored row by row in one flat array
        return data[row * row_stride + col * channels + channel];
    }
};

// An image that owns its pixels, stored row by row (for color: B, G, R, B, G, R, ...).
struct Image
{
    std::vector<std::uint8_t> data;
    int height = 0;
    int width = 0;
    int channels = 0;

    Image(int height, int width, int channels)
        : data(static_cast<std::size_t>(height * width * channels)),  // every pixel starts at 0
          height(height),
          width(width),
          channels(channels)
    {
    }

    std::uint8_t& at(int row, int col, int channel)  // write: img.at(1, 2, 0) = 7;
    {  // returns a reference (another name for the real byte), so the caller can change the pixel
        return data[index(row, col, channel)];
    }

    std::uint8_t at(int row, int col, int channel) const  // read from a const Image
    {  // const = this function is read-only for the object itself

        return data[index(row, col, channel)];
    }

    ImageView view() const
    {
        return ImageView{data.data(), height, width, channels, width * channels};
    }

private:
    // the one place that knows how (row, col, channel) maps to a position in data
    std::size_t index(int row, int col, int channel) const
    {
        return static_cast<std::size_t>((row * width + col) * channels + channel);
    }
};

}  // namespace project4
