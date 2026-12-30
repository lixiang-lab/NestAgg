#pragma once
#include <stdexcept>
#include <climits>
#include <cmath>
namespace rectagg::ours {
inline void checked(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
inline void dimensions(int rows, int cols) {
    if (rows < 1 || cols < 1 || int64_t(rows) * cols > INT_MAX / 3)
        throw std::invalid_argument("Unsupported image dimensions");
}
inline void validate(int rows, int cols, RectExtents w, Config c) {
    dimensions(rows, cols);
    if (unsigned(c.width_path) > unsigned(WidthPath::kAuto) ||
        unsigned(c.haar_path) > unsigned(HaarPath::kDirect))
        throw std::invalid_argument("Invalid window path");
    if (w.top < 0 || w.bottom < 0 || w.left < 0 || w.right < 0 || int64_t(w.left) + w.right > INT_MAX / 2 ||
        int64_t(w.top) + w.bottom > INT_MAX / 2)
        throw std::invalid_argument("Invalid window extent");
    if (c.width_path == WidthPath::kWarpPrefix && w.width() > 225)
        throw std::invalid_argument("Explicit prefix supports widths up to 225");
    if (c.block_x < 32 || c.block_x > 256 || c.block_x % 32 || c.rows_per_block < 1 ||
        1 + (rows - 1) / c.rows_per_block > 65535)
        throw std::invalid_argument("Invalid launch geometry");
    if (c.width_path == WidthPath::kDirectShuffle && w.width() > 32)
        throw std::invalid_argument("Direct width above 32");
}
inline bool integrated_device() {
    int device, integrated;
    checked(cudaGetDevice(&device));
    checked(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device));
    return integrated != 0;
}
} // namespace rectagg::ours
