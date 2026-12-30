#include "rectagg/ours.cuh"

#include "validate.cuh"
#include "wide.cuh"

namespace rectagg {
namespace ours {
namespace {
constexpr unsigned kMask = 0xffffffffu;
struct Region {
    int top, bottom, left, right;
    float weight;
    int output;
};
template <int K> struct RegionPack {
    Region x[K];
};

__device__ float prefix(float v, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        float q = __shfl_up_sync(kMask, v, d);
        if (lane >= d)
            v += q;
    }
    return v;
}
__device__ float select_segment(const float cumulative[8], int segments, int index) {
    // Even the lane whose logical prefix index is -1 must participate in every
    // full-mask shuffle; its collected value is discarded afterwards.
    int segment = index < 0 ? 0 : index >> 5, lane = index < 0 ? 0 : index & 31;
    float result = 0;
    for (int s = 0; s < segments; ++s) {
        float q = __shfl_sync(kMask, cumulative[s], lane);
        if (s == segment)
            result = q;
    }
    return index < 0 ? 0.0f : result;
}
__device__ int clipped_length(int center, int low, int high, int limit) {
    int a = max(0, center + low), b = min(limit - 1, center + high);
    return max(0, b - a + 1);
}

#include "haar_bands.cuh"

template <int K>
__global__ void haar_prefix(const float* input, float* out0, float* out1, int rows, int cols,
                            RegionPack<K> regions, int max_left, int max_right, int rows_per_block) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, base = blockIdx.x * blockDim.x + warp * 32;
    int load_base = base - max_left, segments = (31 + max_left + max_right + 1 + 31) / 32,
        y0 = blockIdx.y * rows_per_block;
    float vertical[K][8];
    for (int k = 0; k < K; ++k)
        for (int s = 0; s < segments; ++s) {
            vertical[k][s] = 0;
            int x = load_base + s * 32 + lane;
            if (x >= 0 && x < cols)
                for (int yy = max(0, y0 + regions.x[k].top); yy <= min(rows - 1, y0 + regions.x[k].bottom);
                     ++yy)
                    vertical[k][s] += input[yy * cols + x];
        }
    for (int local = 0; local < rows_per_block; ++local) {
        int y = y0 + local;
        if (y >= rows)
            break;
        float output[2] = {0, 0};
        for (int k = 0; k < K; ++k) {
            float cumulative[8], carry = 0;
            for (int s = 0; s < segments; ++s) {
                float v = prefix(vertical[k][s], lane) + carry;
                cumulative[s] = v;
                carry = __shfl_sync(kMask, v, 31);
            }
            int right = lane + max_left + regions.x[k].right,
                left_before = lane + max_left + regions.x[k].left - 1;
            float sum = select_segment(cumulative, segments, right) -
                        select_segment(cumulative, segments, left_before);
            int x = base + lane, nx = clipped_length(x, regions.x[k].left, regions.x[k].right, cols);
            int ny = clipped_length(y, regions.x[k].top, regions.x[k].bottom, rows);
            if (nx && ny)
                output[regions.x[k].output] += regions.x[k].weight * sum / (nx * ny);
        }
        int x = base + lane;
        if (x < cols) {
            out0[y * cols + x] = output[0];
            out1[y * cols + x] = output[1];
        }
        if (local + 1 == rows_per_block || y + 1 == rows)
            break;
        for (int k = 0; k < K; ++k) {
            int outgoing = y + regions.x[k].top, incoming = y + regions.x[k].bottom + 1;
            for (int s = 0; s < segments; ++s) {
                int xload = load_base + s * 32 + lane;
                if (xload < 0 || xload >= cols)
                    continue;
                if (outgoing >= 0 && outgoing < rows)
                    vertical[k][s] -= input[outgoing * cols + xload];
                if (incoming >= 0 && incoming < rows)
                    vertical[k][s] += input[incoming * cols + xload];
            }
        }
    }
}

template <int K>
__global__ void haar_direct(const float* input, float* out0, float* out1, int rows, int cols,
                            RegionPack<K> regions, int max_left, int max_right, int rows_per_block) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, useful = 32 - (max_left + max_right);
    int base = blockIdx.x * (blockDim.x / 32) * useful + warp * useful, load_x = base + lane - max_left,
        y0 = blockIdx.y * rows_per_block;
    float vertical[K];
    for (int k = 0; k < K; ++k) {
        vertical[k] = 0;
        if (load_x >= 0 && load_x < cols)
            for (int yy = max(0, y0 + regions.x[k].top); yy <= min(rows - 1, y0 + regions.x[k].bottom); ++yy)
                vertical[k] += input[yy * cols + load_x];
    }
    for (int local = 0; local < rows_per_block; ++local) {
        int y = y0 + local;
        if (y >= rows)
            break;
        float output[2] = {0, 0};
        for (int k = 0; k < K; ++k) {
            float sum = 0;
            int start = max_left + regions.x[k].left, count = regions.x[k].right - regions.x[k].left + 1;
            for (int d = 0; d < count; ++d)
                sum += __shfl_down_sync(kMask, vertical[k], start + d);
            int x = base + lane, nx = clipped_length(x, regions.x[k].left, regions.x[k].right, cols),
                ny = clipped_length(y, regions.x[k].top, regions.x[k].bottom, rows);
            if (nx && ny)
                output[regions.x[k].output] += regions.x[k].weight * sum / (nx * ny);
        }
        int x = base + lane;
        if (lane < useful && x < cols) {
            out0[y * cols + x] = output[0];
            out1[y * cols + x] = output[1];
        }
        if (local + 1 == rows_per_block || y + 1 == rows)
            break;
        for (int k = 0; k < K; ++k)
            if (load_x >= 0 && load_x < cols) {
                int outgoing = y + regions.x[k].top, incoming = y + regions.x[k].bottom + 1;
                if (outgoing >= 0 && outgoing < rows)
                    vertical[k] -= input[outgoing * cols + load_x];
                if (incoming >= 0 && incoming < rows)
                    vertical[k] += input[incoming * cols + load_x];
            }
    }
}

struct ReadPixel {
    const float* p;
    struct Pixel {
        float x[1];
    };
    __device__ Pixel operator()(int pos) const { return {{p[pos]}}; }
};
template <int K>
__global__ void haar_wide(const float* input, float* a, float* b, int rows, int cols, RegionPack<K> regions,
                          int strip) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= cols)
        return;
    int start = blockIdx.y * strip;
    double sums[K][1] = {};
    for (int y = start; y < start + min(strip, rows - start); y++) {
        double v[2] = {};
#pragma unroll
        for (int j = 0; j < K; ++j) {
            auto r = regions.x[j];
            int n = wide::slide(sums[j], ReadPixel{input}, x, y, start, rows, cols, r.top, r.bottom, r.left,
                                r.right);
            if (n)
                v[r.output] += r.weight * sums[j][0] / n;
        }
        a[y * cols + x] = float(v[0]);
        b[y * cols + x] = float(v[1]);
    }
}

template <int K>
void launch(const float* input, float* a, float* b, int rows, int cols, const Region (&h)[K], int max_left,
            int max_right, Config c, cudaStream_t stream) {
    if (!input || !a || !b || a == b || input == a || input == b)
        throw std::invalid_argument("Haar requires distinct buffers");
    const int width = max_left + max_right + 1;
    if (width > 225 && c.haar_path != HaarPath::kAuto && c.haar_path != HaarPath::kRegions)
        throw std::invalid_argument("Explicit Haar bands support widths up to 225");
    if (c.haar_path == HaarPath::kAuto) {
        c.haar_path = HaarPath::kRegions;
        if (c.width_path == WidthPath::kAuto && width <= 225) {
            const bool single =
                width <= 9 || (width <= 21 && !integrated_device() && (K == 4 || width <= 11));
            c.haar_path = single ? HaarPath::kSingle : HaarPath::kFull;
        }
    }
    if (c.haar_path != HaarPath::kRegions) {
        RectExtents window{-h[0].top, h[0].bottom, max_left, max_right};
        return launch_bands<K / 2>(input, a, b, rows, cols, window, c, stream);
    }
    RegionPack<K> pack;
    for (int i = 0; i < K; ++i)
        pack.x[i] = h[i];
    int gy = 1 + (rows - 1) / c.rows_per_block;
    if (width > 225) {
        haar_wide<K><<<dim3(1 + (cols - 1) / c.block_x, gy), c.block_x, 0, stream>>>(input, a, b, rows, cols,
                                                                                     pack, c.rows_per_block);
    } else if (c.width_path == WidthPath::kDirectShuffle) {
        int outputs = (c.block_x / 32) * (33 - width);
        haar_direct<K><<<dim3((cols + outputs - 1) / outputs, gy), c.block_x, 0, stream>>>(
            input, a, b, rows, cols, pack, max_left, max_right, c.rows_per_block);
    } else {
        haar_prefix<K><<<dim3((cols + c.block_x - 1) / c.block_x, gy), c.block_x, 0, stream>>>(
            input, a, b, rows, cols, pack, max_left, max_right, c.rows_per_block);
    }
    checked(cudaGetLastError());
}

} // namespace

void OursPlan::haar_edge(const float* input, float* dx, float* dy, RectExtents w, Config c,
                         cudaStream_t stream) {
    validate(rows_, cols_, w, c);
    if (w.left == 0 || w.right == 0 || w.top == 0 || w.bottom == 0)
        throw std::invalid_argument("HEF requires nonempty positive and negative halves");
    const Region regions[4] = {{-w.top, w.bottom, -w.left, -1, -1, 0},
                               {-w.top, w.bottom, 0, w.right, 1, 0},
                               {-w.top, -1, -w.left, w.right, -1, 1},
                               {0, w.bottom, -w.left, w.right, 1, 1}};
    launch(input, dx, dy, rows_, cols_, regions, w.left, w.right, c, stream);
}
void OursPlan::haar_line(const float* input, float* lx, float* ly, RectExtents w, Config c,
                         cudaStream_t stream) {
    validate(rows_, cols_, w, c);
    int width = w.width(), height = w.height(), wx = width / 3, wy = height / 3;
    if (wx == 0 || wy == 0)
        throw std::invalid_argument("HLF requires dimensions >= 3");
    int x0 = -w.left, x1 = x0 + wx, x2 = x1 + wx, y0 = -w.top, y1 = y0 + wy, y2 = y1 + wy;
    const Region regions[6] = {{-w.top, w.bottom, x0, x1 - 1, 1, 0},  {-w.top, w.bottom, x1, x2 - 1, -2, 0},
                               {-w.top, w.bottom, x2, w.right, 1, 0}, {y0, y1 - 1, -w.left, w.right, 1, 1},
                               {y1, y2 - 1, -w.left, w.right, -2, 1}, {y2, w.bottom, -w.left, w.right, 1, 1}};
    launch(input, lx, ly, rows_, cols_, regions, w.left, w.right, c, stream);
}
} // namespace ours
} // namespace rectagg
