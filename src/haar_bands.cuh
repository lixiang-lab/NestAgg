// Split at the original window boundaries, then clip each band separately.
// Edge filters split at the anchor. Line filters assign the remainder to band 3.
template <int D> __device__ __forceinline__ int cut(int j, int anchor, int length) {
    if (j == D)
        return length;
    return D == 2 ? (j ? anchor : 0) : j * (length / 3);
}
template <int D> __device__ __forceinline__ float coefficient(int j) {
    return D == 2 ? (j ? 1.f : -1.f) : (j == 1 ? -2.f : 1.f);
}
template <int S> __device__ __forceinline__ float endpoint(const float (&a)[S], int i) {
    float result = 0;
#pragma unroll
    for (int s = 0; s < S; s++) {
        float value = __shfl_sync(kMask, a[s], i & 31);
        if (i >= s * 32)
            result = value;
    }
    return result;
}
template <int S> __device__ __forceinline__ void scan_bands(float (&a)[S], int lane) {
    float carry = 0;
#pragma unroll
    for (int s = 0; s < S; s++) {
        a[s] = prefix(a[s], lane) + carry;
        if (s + 1 < S)
            carry = __shfl_sync(kMask, a[s], 31);
    }
}

// Keep D vertical sums but exchange only two column responses: A for
// the horizontal contrast and B for the normalized vertical contrast.
template <int D, int S, bool direct>
__global__ void two_responses(const float* input, float* outX, float* outY, int rows, int cols, RectExtents w,
                              int strip) {
    const int lane = threadIdx.x % 32, W = w.width(), H = w.height();
    const int useful = S == 1 ? 33 - W : 32;
    const int x = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * useful + lane;
    const int start = blockIdx.y * strip;
    float bands[D][S] = {};
    for (int y = start; y < start + min(strip, rows - start); y++) {
        float A[S] = {}, B[S] = {};
#pragma unroll
        for (int j = 0; j < D; j++) {
            int lo = cut<D>(j, w.top, H) - w.top;
            int hi = cut<D>(j + 1, w.top, H) - w.top;
            int height = clipped_length(y, lo, hi - 1, rows);
            float scale = height ? coefficient<D>(j) / height : 0.f;
#pragma unroll
            for (int s = 0; s < S; s++) {
                int col = x - w.left + 32 * s;
                if (col >= 0 && col < cols) {
                    if (y == start) {
                        for (int r = max(0, y + lo); r < min(rows, y + hi); r++)
                            bands[j][s] += input[r * cols + col];
                    } else {
                        int old = y + lo - 1, next = y + hi - 1;
                        if (old >= 0 && old < rows)
                            bands[j][s] -= input[old * cols + col];
                        if (next >= 0 && next < rows)
                            bands[j][s] += input[next * cols + col];
                    }
                }
                A[s] += bands[j][s];
                B[s] += bands[j][s] * scale;
            }
        }
        int height = clipped_length(y, -w.top, w.bottom, rows);
        int width = clipped_length(x, -w.left, w.right, cols);
        float dx = 0, dy = 0, left = 0;
        if constexpr (direct) {
            dy = B[0];
            for (int i = 1; i < W; i++)
                dy += __shfl_down_sync(kMask, B[0], i);
        } else {
            scan_bands(A, lane);
            scan_bands(B, lane);
            left = endpoint(A, lane - 1);
            dy = endpoint(B, lane + W - 1) - endpoint(B, lane - 1);
        }
#pragma unroll
        for (int j = 0; j < D; j++) {
            int lo = cut<D>(j, w.left, W), hi = cut<D>(j + 1, w.left, W);
            int length = clipped_length(x, lo - w.left, hi - 1 - w.left, cols);
            float sum = 0;
            if constexpr (direct) {
                for (int i = lo; i < hi; i++)
                    sum += i ? __shfl_down_sync(kMask, A[0], i) : A[0];
            } else {
                float edge = endpoint(A, lane + hi - 1);
                sum = edge - left;
                left = edge;
            }
            if (length)
                dx += coefficient<D>(j) * sum / (float(length) * height);
        }
        if (lane < useful && x < cols) {
            outX[y * cols + x] = dx;
            outY[y * cols + x] = dy / width;
        }
    }
}

template <int D>
void launch_bands(const float* input, float* a, float* b, int rows, int cols, RectExtents w, Config c,
                  cudaStream_t stream) {
    int segments = (w.width() + 62) / 32;
    bool direct = c.haar_path == HaarPath::kDirect;
    if (direct || c.haar_path == HaarPath::kSingle)
        segments = 1;
    if (segments == 1 && w.width() > 32)
        throw std::invalid_argument("Single-warp band paths need width <= 32");
    int outputs = (c.block_x / 32) * (segments == 1 ? 33 - w.width() : 32);
    dim3 grid(1 + (cols - 1) / outputs, 1 + (rows - 1) / c.rows_per_block);
    auto kernel = two_responses<D, 1, false>;
    switch (segments) {
    case 1:
        if (direct)
            kernel = two_responses<D, 1, true>;
        break;
    case 2:
        kernel = two_responses<D, 2, false>;
        break;
    case 3:
        kernel = two_responses<D, 3, false>;
        break;
    case 4:
        kernel = two_responses<D, 4, false>;
        break;
    case 5:
        kernel = two_responses<D, 5, false>;
        break;
    case 6:
        kernel = two_responses<D, 6, false>;
        break;
    case 7:
        kernel = two_responses<D, 7, false>;
        break;
    case 8:
        kernel = two_responses<D, 8, false>;
        break;
    default:
        throw std::invalid_argument("Unsupported Haar width");
    }
    kernel<<<grid, c.block_x, 0, stream>>>(input, a, b, rows, cols, w, c.rows_per_block);
    checked(cudaGetLastError());
}
