#include "rectagg/ours.cuh"

#include <cuda_runtime.h>

#include "validate.cuh"
#include "wide.cuh"

namespace rectagg {
namespace ours {
namespace {

constexpr unsigned kMask = 0xffffffffu;

template <int N> struct Values {
    float x[N];
    __device__ void clear() {
#pragma unroll
        for (int i = 0; i < N; ++i)
            x[i] = 0.0f;
    }
    __device__ void add(const Values& other) {
#pragma unroll
        for (int i = 0; i < N; ++i)
            x[i] += other.x[i];
    }
    __device__ void subtract(const Values& other) {
#pragma unroll
        for (int i = 0; i < N; ++i)
            x[i] -= other.x[i];
    }
};

template <int N> __device__ Values<N> prefix(Values<N> v, int lane) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float q = __shfl_up_sync(kMask, v.x[i], offset);
            if (lane >= offset)
                v.x[i] += q;
        }
    }
    return v;
}

template <int N> __device__ Values<N> shuffle(Values<N> v, int source_lane) {
#pragma unroll
    for (int i = 0; i < N; ++i)
        v.x[i] = __shfl_sync(kMask, v.x[i], source_lane);
    return v;
}

template <int N> __device__ Values<N> shuffle_down(Values<N> v, int delta) {
#pragma unroll
    for (int i = 0; i < N; ++i)
        v.x[i] = __shfl_down_sync(kMask, v.x[i], delta);
    return v;
}

template <int N, class Loader, class Writer>
__global__ void aggregate_direct(Loader loader, Writer writer, int rows, int cols, RectExtents w,
                                 int rows_per_block) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int useful = 33 - w.width();
    const int base = blockIdx.x * (blockDim.x / 32) * useful + warp * useful;
    const int load_x = base + lane - w.left;
    const int y0 = blockIdx.y * rows_per_block;
    Values<N> vertical;
    vertical.clear();
    if (load_x >= 0 && load_x < cols)
        for (int yy = max(0, y0 - w.top); yy <= min(rows - 1, y0 + w.bottom); ++yy)
            vertical.add(loader(yy * cols + load_x));
    for (int local = 0; local < rows_per_block; ++local) {
        const int y = y0 + local;
        if (y >= rows)
            break;
        Values<N> sum = vertical;
        for (int delta = 1; delta < w.width(); ++delta)
            sum.add(shuffle_down(vertical, delta));
        const int x = base + lane;
        if (lane < useful && x < cols) {
            const int nx = min(cols - 1, x + w.right) - max(0, x - w.left) + 1;
            const int ny = min(rows - 1, y + w.bottom) - max(0, y - w.top) + 1;
            writer(y * cols + x, sum, 1.0f / static_cast<float>(nx * ny));
        }
        if (local + 1 == rows_per_block || y + 1 == rows)
            break;
        const int outgoing = y - w.top, incoming = y + w.bottom + 1;
        if (load_x >= 0 && load_x < cols) {
            if (outgoing >= 0 && outgoing < rows)
                vertical.subtract(loader(outgoing * cols + load_x));
            if (incoming >= 0 && incoming < rows)
                vertical.add(loader(incoming * cols + load_x));
        }
    }
}

template <int N, int Segments, class Loader, class Writer>
__global__ void aggregate_prefix(Loader loader, Writer writer, int rows, int cols, RectExtents w,
                                 int rows_per_block) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int base = blockIdx.x * blockDim.x + warp * 32;
    const int load_base = base - w.left;
    const int y0 = blockIdx.y * rows_per_block;
    Values<N> vertical[Segments];
#pragma unroll
    for (int s = 0; s < Segments; ++s) {
        vertical[s].clear();
        const int x = load_base + s * 32 + lane;
        if (x >= 0 && x < cols)
            for (int yy = max(0, y0 - w.top); yy <= min(rows - 1, y0 + w.bottom); ++yy)
                vertical[s].add(loader(yy * cols + x));
    }
    for (int local = 0; local < rows_per_block; ++local) {
        const int y = y0 + local;
        if (y >= rows)
            break;
        Values<N> carry;
        carry.clear();
        Values<N> sum;
        sum.clear();
        Values<N> left;
        left.clear();
        const int ri = lane + w.width() - 1, rs = ri >> 5, rl = ri & 31;
#pragma unroll
        for (int s = 0; s < Segments; ++s) {
            auto v = prefix(vertical[s], lane);
            v.add(carry);
            // Consume each segment prefix immediately.  Keeping all cumulative
            // segments alive doubles the per-thread state for no mathematical
            // benefit: each lane selects exactly one right endpoint, and only the
            // first segment can contain its left endpoint.
            const auto candidate = shuffle(v, rl);
            if (rs == s)
                sum = candidate;
            if (s == 0)
                left = shuffle(v, max(lane - 1, 0));
            if (s + 1 < Segments)
                carry = shuffle(v, 31);
        }
        if (lane > 0)
            sum.subtract(left);
        const int x = base + lane;
        if (x < cols) {
            const int nx = min(cols - 1, x + w.right) - max(0, x - w.left) + 1;
            const int ny = min(rows - 1, y + w.bottom) - max(0, y - w.top) + 1;
            writer(y * cols + x, sum, 1.0f / static_cast<float>(nx * ny));
        }
        if (local + 1 == rows_per_block || y + 1 == rows)
            break;
        const int outgoing = y - w.top, incoming = y + w.bottom + 1;
#pragma unroll
        for (int s = 0; s < Segments; ++s) {
            const int xload = load_base + s * 32 + lane;
            if (xload < 0 || xload >= cols)
                continue;
            if (outgoing >= 0 && outgoing < rows)
                vertical[s].subtract(loader(outgoing * cols + xload));
            if (incoming >= 0 && incoming < rows)
                vertical[s].add(loader(incoming * cols + xload));
        }
    }
}

template <int N, int Segments, class Loader, class Writer>
void launch_prefix(Loader loader, Writer writer, int rows, int cols, RectExtents w, Config config, int gy,
                   cudaStream_t stream) {
    aggregate_prefix<N, Segments>
        <<<dim3((cols + config.block_x - 1) / config.block_x, gy), config.block_x, 0, stream>>>(
            loader, writer, rows, cols, w, config.rows_per_block);
}

template <int N, class Loader, class Writer>
__global__ void aggregate_wide(Loader read, Writer write, int rows, int cols, RectExtents w, int strip) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= cols)
        return;
    int start = blockIdx.y * strip;
    double sums[N] = {};
    for (int y = start; y < start + min(strip, rows - start); y++) {
        int count = wide::slide(sums, read, x, y, start, rows, cols, -w.top, w.bottom, -w.left, w.right);
        Values<N> value;
#pragma unroll
        for (int k = 0; k < N; k++)
            value.x[k] = float(sums[k]);
        write(y * cols + x, value, 1.f / count);
    }
}

template <int N, class Loader, class Writer>
void aggregate(Loader loader, Writer writer, int rows, int cols, RectExtents w, Config config,
               cudaStream_t stream) {
    const int gy = 1 + (rows - 1) / config.rows_per_block;
    if (w.width() > 225) {
        aggregate_wide<N><<<dim3(1 + (cols - 1) / config.block_x, gy), config.block_x, 0, stream>>>(
            loader, writer, rows, cols, w, config.rows_per_block);
    } else if (config.width_path == WidthPath::kDirectShuffle) {
        const int outputs = (config.block_x / 32) * (33 - w.width());
        aggregate_direct<N><<<dim3((cols + outputs - 1) / outputs, gy), config.block_x, 0, stream>>>(
            loader, writer, rows, cols, w, config.rows_per_block);
    } else {
        const int segments = (31 + w.width() + 31) / 32;
        switch (segments) {
        case 1:
            launch_prefix<N, 1>(loader, writer, rows, cols, w, config, gy, stream);
            break;
        case 2:
            launch_prefix<N, 2>(loader, writer, rows, cols, w, config, gy, stream);
            break;
        case 3:
            launch_prefix<N, 3>(loader, writer, rows, cols, w, config, gy, stream);
            break;
        case 4:
            launch_prefix<N, 4>(loader, writer, rows, cols, w, config, gy, stream);
            break;
        case 5:
            launch_prefix<N, 5>(loader, writer, rows, cols, w, config, gy, stream);
            break;
        case 6:
            launch_prefix<N, 6>(loader, writer, rows, cols, w, config, gy, stream);
            break;
        case 7:
            launch_prefix<N, 7>(loader, writer, rows, cols, w, config, gy, stream);
            break;
        case 8:
            launch_prefix<N, 8>(loader, writer, rows, cols, w, config, gy, stream);
            break;
        default:
            throw std::invalid_argument("prefix path supports one to eight segments");
        }
    }
    checked(cudaGetLastError());
}

struct GrayStage1Loader {
    const float* p;
    const float* guide;
    __device__ Values<4> operator()(int i) const {
        const float g = guide[i], v = p[i];
        Values<4> z{{g, v, g * g, g * v}};
        return z;
    }
};
struct GrayStage1Writer {
    float* a;
    float* b;
    float eps;
    __device__ void operator()(int i, Values<4> s, float inv) const {
        const float mg = s.x[0] * inv, mp = s.x[1] * inv;
        const float var = fmaxf(s.x[2] * inv - mg * mg, 0.0f);
        const float av = (s.x[3] * inv - mg * mp) / (var + eps);
        a[i] = av;
        b[i] = mp - av * mg;
    }
};
struct GrayStage2Loader {
    const float* a;
    const float* b;
    __device__ Values<2> operator()(int i) const {
        Values<2> z{{a[i], b[i]}};
        return z;
    }
};
struct GrayStage2Writer {
    const float* guide;
    float* output;
    __device__ void operator()(int i, Values<2> s, float inv) const {
        output[i] = (s.x[0] * inv) * guide[i] + s.x[1] * inv;
    }
};

__device__ void solve3(float a00, float a01, float a02, float a11, float a12, float a22, float b0, float b1,
                       float b2, float& x0, float& x1, float& x2) {
    const float c00 = a11 * a22 - a12 * a12, c01 = a02 * a12 - a01 * a22, c02 = a01 * a12 - a02 * a11;
    const float c11 = a00 * a22 - a02 * a02, c12 = a01 * a02 - a00 * a12, c22 = a00 * a11 - a01 * a01;
    const float d = a00 * c00 + a01 * c01 + a02 * c02;
    if (fabsf(d) < 1e-20f) {
        x0 = x1 = x2 = 0.0f;
        return;
    }
    const float inv = 1.0f / d;
    x0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv;
    x1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv;
    x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv;
}
struct ColorStage1Loader {
    const float* p;
    const float* g;
    __device__ Values<13> operator()(int i) const {
        const float c0 = g[3 * i], c1 = g[3 * i + 1], c2 = g[3 * i + 2], v = p[i];
        Values<13> z{
            {c0, c1, c2, v, c0 * c0, c0 * c1, c0 * c2, c1 * c1, c1 * c2, c2 * c2, c0 * v, c1 * v, c2 * v}};
        return z;
    }
};
struct ColorStage1Writer {
    float *a0, *a1, *a2, *b;
    float eps;
    __device__ void operator()(int i, Values<13> s, float inv) const {
        const float m0 = s.x[0] * inv, m1 = s.x[1] * inv, m2 = s.x[2] * inv, mp = s.x[3] * inv;
        float x0, x1, x2;
        solve3(fmaxf(s.x[4] * inv - m0 * m0, 0.0f) + eps, s.x[5] * inv - m0 * m1, s.x[6] * inv - m0 * m2,
               fmaxf(s.x[7] * inv - m1 * m1, 0.0f) + eps, s.x[8] * inv - m1 * m2,
               fmaxf(s.x[9] * inv - m2 * m2, 0.0f) + eps, s.x[10] * inv - m0 * mp, s.x[11] * inv - m1 * mp,
               s.x[12] * inv - m2 * mp, x0, x1, x2);
        a0[i] = x0;
        a1[i] = x1;
        a2[i] = x2;
        b[i] = mp - x0 * m0 - x1 * m1 - x2 * m2;
    }
};
struct ColorStage2Loader {
    const float *a0, *a1, *a2, *b;
    __device__ Values<4> operator()(int i) const {
        Values<4> z{{a0[i], a1[i], a2[i], b[i]}};
        return z;
    }
};
struct ColorStage2Writer {
    const float* g;
    float* output;
    __device__ void operator()(int i, Values<4> s, float inv) const {
        output[i] = inv * (s.x[0] * g[3 * i] + s.x[1] * g[3 * i + 1] + s.x[2] * g[3 * i + 2] + s.x[3]);
    }
};

template <int N> struct Moment {
    const float* p;
    __device__ Values<N> operator()(int i) const {
        if constexpr (N == 1)
            return {{p[i]}};
        else
            return {{p[i], p[i] * p[i]}};
    }
};
template <int N> struct WriteMoment {
    float* q;
    __device__ void operator()(int i, Values<N> sum, float inv) const {
        float mean = sum.x[0] * inv;
        if constexpr (N == 1)
            q[i] = mean;
        else
            q[i] = fmaxf(0.f, sum.x[1] * inv - mean * mean);
    }
};
template <int N> void moment(ConstImageViewF32 p, ImageViewF32 q, RectExtents w, Config c, cudaStream_t s) {
    validate(p.rows, p.cols, w, c);
    if (!p.data || !q.data || p.data == q.data || p.rows != q.rows || p.cols != q.cols || p.channels != 1 ||
        q.channels != 1)
        throw std::invalid_argument("Invalid scalar images");
    if (c.width_path == WidthPath::kAuto && (w.width() <= 9 || (w.width() <= 15 && !integrated_device())))
        c.width_path = WidthPath::kDirectShuffle;
    aggregate<N>(Moment<N>{p.data}, WriteMoment<N>{q.data}, p.rows, p.cols, w, c, s);
}
// Narrow windows avoid the prefix scan and its extra input segment.
// A wider direct sum loses too many output columns per warp.
void choose_guided_path(Config& c, RectExtents w) {
    if (c.width_path == WidthPath::kAuto && w.width() <= 225) {
        bool direct = w.width() <= 9 || (w.width() <= 11 && !integrated_device());
        c.width_path = direct ? WidthPath::kDirectShuffle : WidthPath::kWarpPrefix;
    }
}
void validate_guides(const float* p, const float* g, float* q, float eps) {
    if (!p || !g || !q || q == p || q == g || !std::isfinite(eps) || eps <= 0)
        throw std::invalid_argument("Invalid guided filter buffers or epsilon");
}
} // namespace
void mean(ConstImageViewF32 p, ImageViewF32 q, RectExtents w, Config c, cudaStream_t s) {
    moment<1>(p, q, w, c, s);
}
void variance(ConstImageViewF32 p, ImageViewF32 q, RectExtents w, Config c, cudaStream_t s) {
    moment<2>(p, q, w, c, s);
}
OursPlan::OursPlan(int rows, int cols) : rows_(rows), cols_(cols), work_(nullptr) {
    dimensions(rows, cols);
    checked(cudaMalloc(&work_, size_t(rows) * cols * 4 * sizeof(float)));
}
OursPlan::~OursPlan() { cudaFree(work_); }
void OursPlan::guided_gray(const float* p, const float* g, float* q, RectExtents w, float eps, Config c,
                           cudaStream_t s) {
    validate(rows_, cols_, w, c);
    validate_guides(p, g, q, eps);
    float *a = work_, *b = a + size_t(rows_) * cols_;
    choose_guided_path(c, w);
    aggregate<4>(GrayStage1Loader{p, g}, GrayStage1Writer{a, b, eps}, rows_, cols_, w, c, s);
    aggregate<2>(GrayStage2Loader{a, b}, GrayStage2Writer{g, q}, rows_, cols_, w, c, s);
}
void OursPlan::guided_color(const float* p, const float* g, float* q, RectExtents w, float eps, Config c,
                            cudaStream_t s) {
    validate(rows_, cols_, w, c);
    validate_guides(p, g, q, eps);
    size_t n = size_t(rows_) * cols_;
    float *x = work_, *y = x + n, *z = y + n, *b = z + n;
    choose_guided_path(c, w);
    aggregate<13>(ColorStage1Loader{p, g}, ColorStage1Writer{x, y, z, b, eps}, rows_, cols_, w, c, s);
    aggregate<4>(ColorStage2Loader{x, y, z, b}, ColorStage2Writer{g, q}, rows_, cols_, w, c, s);
}
void OursPlan::iterated_guided(const float* p, const float* guide, float* q, RectExtents w, float eps,
                               int steps, Config c, cudaStream_t s) {
    validate_guides(p, guide, q, eps);
    if (steps < 1)
        throw std::invalid_argument("Invalid iteration count");
    validate(rows_, cols_, w, c);
    choose_guided_path(c, w);
    for (int i = 0; i < steps; ++i) {
        float* target = (i + 1 == steps) ? q : work_ + (2 + (i & 1)) * size_t(rows_) * cols_;
        guided_gray(p, guide, target, w, eps, c, s);
        guide = target;
    }
}
} // namespace ours
} // namespace rectagg
