#pragma once

#include <cuda_runtime.h>
#include <stdexcept>

#include "rectagg/image_view.cuh"

namespace rectagg {
namespace ours {

// Exact clipped-window extents around an output pixel.  Centered() assigns the
// extra sample of an even-sized window to the positive (bottom/right) side.
struct RectExtents {
    int top;
    int bottom;
    int left;
    int right;

    static RectExtents Centered(int height, int width) {
        if (height < 1 || width < 1)
            throw std::invalid_argument("Window dimensions must be positive");
        const int top = (height - 1) / 2;
        const int left = (width - 1) / 2;
        return {top, height - 1 - top, left, width - 1 - left};
    }

    __host__ __device__ int height() const { return top + bottom + 1; }
    __host__ __device__ int width() const { return left + right + 1; }
};

// Auto supports wide windows via a clipped sliding sum. Forced warp prefix
// and direct shuffle are limited to widths of 225 and 32 respectively.
enum class WidthPath { kWarpPrefix, kDirectShuffle, kAuto };
// Regions keeps the original per-region schedule. Full, Single and Direct
// combine the bands into two column responses before exchanging data.
enum class HaarPath { kAuto, kRegions, kFull, kSingle, kDirect };

struct Config {
    int block_x = 128;
    int rows_per_block = 64;
    WidthPath width_path = WidthPath::kAuto;
    HaarPath haar_path = HaarPath::kAuto;
};

// Device-resident, allocation-free execution entry points. Input and output
// must be contiguous, single-channel FP32 images and must not alias.
void mean(ConstImageViewF32 input, ImageViewF32 output, RectExtents window, Config config,
          cudaStream_t stream = nullptr);
void variance(ConstImageViewF32 input, ImageViewF32 output, RectExtents window, Config config,
              cudaStream_t stream = nullptr);

// Preallocates coefficient and iteration buffers required by complete operator
// pipelines. No method allocates memory or synchronizes the device.
class OursPlan {
  public:
    OursPlan(int rows, int cols);
    ~OursPlan();
    OursPlan(const OursPlan&) = delete;
    OursPlan& operator=(const OursPlan&) = delete;

    void guided_gray(const float* input, const float* guide, float* output, RectExtents window, float epsilon,
                     Config config, cudaStream_t stream = nullptr);
    // guide3 is interleaved three-channel FP32; channel order is preserved.
    void guided_color(const float* input, const float* guide3, float* output, RectExtents window,
                      float epsilon, Config config, cudaStream_t stream = nullptr);
    void iterated_guided(const float* fixed_input, const float* initial_guide, float* output,
                         RectExtents window, float epsilon, int iterations, Config config,
                         cudaStream_t stream = nullptr);
    void haar_edge(const float* input, float* dx, float* dy, RectExtents window, Config config,
                   cudaStream_t stream = nullptr);
    void haar_line(const float* input, float* lx, float* ly, RectExtents window, Config config,
                   cudaStream_t stream = nullptr);

  private:
    int rows_, cols_;
    float* work_;
};
} // namespace ours
} // namespace rectagg
