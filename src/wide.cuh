#pragma once
// Width-independent fallback. Each thread slides its clipped rectangle down
// a column. Accumulation is double precision to limit drift on long strips.
namespace rectagg::ours::wide {
template <int N, class Loader>
__device__ void update(double (&sums)[N], Loader read, int y, int cols, int left, int right, int sign) {
    for (int x = left; x <= right; x++) {
        auto v = read(y * cols + x);
#pragma unroll
        for (int i = 0; i < N; i++)
            sums[i] += sign * double(v.x[i]);
    }
}
template <int N, class Loader>
__device__ int slide(double (&sums)[N], Loader read, int x, int y, int start, int rows, int cols, int top,
                     int bottom, int left, int right) {
    int lo = max(0, x + left), hi = min(cols - 1, x + right);
    int a = y + top, b = y + bottom;
    if (hi < lo)
        return 0;
    if (y == start) {
        for (int r = max(0, a); r <= min(rows - 1, b); r++)
            update(sums, read, r, cols, lo, hi, 1);
    } else {
        if (a > 0 && a <= rows)
            update(sums, read, a - 1, cols, lo, hi, -1);
        if (b >= 0 && b < rows)
            update(sums, read, b, cols, lo, hi, 1);
    }
    return (hi - lo + 1) * max(0, min(rows - 1, b) - max(0, a) + 1);
}
} // namespace rectagg::ours::wide
