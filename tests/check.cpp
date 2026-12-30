#include "rectagg/ours.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
using namespace rectagg::ours;
using Image = std::vector<double>;
void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}

struct Cpu {
    int h, w;
    RectExtents r;
    template <class F> double avg(int p, int x0, int x1, int y0, int y1, F read) const {
        int count = 0;
        double sum = 0;
        for (int y = std::max(0, p / w + y0); y <= std::min(h - 1, p / w + y1); ++y)
            for (int x = std::max(0, p % w + x0); x <= std::min(w - 1, p % w + x1); ++x) {
                sum += read(y * w + x);
                ++count;
            }
        return count ? sum / count : 0;
    }
    template <class F> double box(int p, F f) const { return avg(p, -r.left, r.right, -r.top, r.bottom, f); }
    Image guided(const Image& a, const Image& guide, int d) const {
        std::vector<Image> coef(d + 1, Image(h * w));
        for (int p = 0; p < h * w; ++p) {
            double mp = box(p, [&](int i) { return a[i]; });
            double mg[3]{}, sys[3][4]{};
            for (int j = 0; j < d; ++j)
                mg[j] = box(p, [&](int i) { return guide[i * d + j]; });
            for (int j = 0; j < d; ++j) {
                for (int k = 0; k <= d; ++k)
                    sys[j][k] = box(p, [&](int i) {
                        return (guide[i * d + j] - mg[j]) * (k == d ? a[i] - mp : guide[i * d + k] - mg[k]);
                    });
                sys[j][j] += double(.01f);
            }
            for (int j = 0; j < d; ++j) {
                double pivot = sys[j][j];
                for (int k = j; k <= d; ++k)
                    sys[j][k] /= pivot;
                for (int t = 0; t < d; ++t)
                    if (t != j) {
                        double factor = sys[t][j];
                        for (int k = j; k <= d; ++k)
                            sys[t][k] -= factor * sys[j][k];
                    }
            }
            coef[d][p] = mp;
            for (int j = 0; j < d; ++j) {
                coef[j][p] = sys[j][d];
                coef[d][p] -= mg[j] * sys[j][d];
            }
        }
        Image out(h * w);
        for (int p = 0; p < h * w; ++p)
            out[p] = box(p, [&](int i) {
                double v = coef[d][i];
                for (int j = 0; j < d; ++j)
                    v += guide[d * p + j] * coef[j][i];
                return v;
            });
        return out;
    }
};

void run(int h, int w, int kh, int kw, bool asymmetric = false) {
    auto r = asymmetric ? RectExtents{1, kh - 2, 2, kw - 3} : RectExtents::Centered(kh, kw);
    Cpu cpu{h, w, r};
    int n = h * w;
    std::mt19937 rng(121);
    Image a(n), gray(n), rgb(n * 3);
    float* buffer;
    check(cudaMalloc(&buffer, size_t(7) * n * sizeof(float)));
    float *p = buffer, *g = p + n, *color = g + n, *q = color + 3 * n, *qy = q + n;
    auto fill = [&](Image& v, float* device) {
        std::vector<float> tmp(v.size());
        for (size_t i = 0; i < v.size(); i++)
            v[i] = tmp[i] = (rng() % 256) / 255.f;
        check(cudaMemcpy(device, tmp.data(), tmp.size() * 4, cudaMemcpyHostToDevice));
    };
    fill(a, p);
    fill(gray, g);
    fill(rgb, color);
    std::vector<Image> gold(9, Image(n));
    for (int i = 0; i < n; i++) {
        double m = cpu.box(i, [&](int j) { return a[j]; });
        gold[0][i] = m;
        gold[1][i] = cpu.box(i, [&](int j) { return (a[j] - m) * (a[j] - m); });
        for (int axis = 0; axis < 2; axis++) {
            auto part = [&](int lo, int hi) {
                return cpu.avg(i, axis ? -r.left : lo, axis ? r.right : hi, axis ? lo : -r.top,
                               axis ? hi : r.bottom, [&](int j) { return a[j]; });
            };
            int l = axis ? -r.top : -r.left, u = axis ? r.bottom : r.right, third = (u - l + 1) / 3;
            gold[5 + axis][i] = part(0, u) - part(l, -1);
            gold[7 + axis][i] =
                part(l, l + third - 1) - 2 * part(l + third, l + 2 * third - 1) + part(l + 2 * third, u);
        }
    }
    gold[2] = cpu.guided(a, gray, 1);
    gold[3] = cpu.guided(a, rgb, 3);
    gold[4] = gold[2];
    for (int i = 1; i < 4; i++)
        gold[4] = cpu.guided(a, gold[4], 1);
    OursPlan plan(h, w);
    for (Config cfg : {Config{64, 8, WidthPath::kDirectShuffle}, Config{64, 8, WidthPath::kWarpPrefix},
                       Config{}, Config{64, 8, WidthPath::kAuto, HaarPath::kFull},
                       Config{64, 8, WidthPath::kAuto, HaarPath::kSingle},
                       Config{64, 8, WidthPath::kAuto, HaarPath::kDirect}}) {
        auto path = cfg.width_path;
        if (kw > 225 && (cfg.haar_path != HaarPath::kAuto || path != WidthPath::kAuto))
            continue;
        if ((cfg.haar_path == HaarPath::kSingle || cfg.haar_path == HaarPath::kDirect) && kw > 32)
            continue;
        if (path == WidthPath::kDirectShuffle && kw > 32)
            continue;

        for (int op = cfg.haar_path == HaarPath::kAuto ? 0 : 5; op < (kw >= 3 && kh >= 3 ? 7 : 5); op++) {
            check(cudaMemset(q, 0xff, 2 * n * 4));
            switch (op) {
            case 0:
                mean({p, h, w, 1}, {q, h, w, 1}, r, cfg);
                break;
            case 1:
                variance({p, h, w, 1}, {q, h, w, 1}, r, cfg);
                break;
            case 2:
                plan.guided_gray(p, g, q, r, .01f, cfg);
                break;
            case 3:
                plan.guided_color(p, color, q, r, .01f, cfg);
                break;
            case 4:
                plan.iterated_guided(p, g, q, r, .01f, 4, cfg);
                break;
            case 5:
                plan.haar_edge(p, q, qy, r, cfg);
                break;
            case 6:
                plan.haar_line(p, q, qy, r, cfg);
                break;
            }
            for (int axis = 0; axis < (op >= 5 ? 2 : 1); axis++) {
                std::vector<float> result(n);
                check(cudaMemcpy(result.data(), q + n * axis, n * 4, cudaMemcpyDeviceToHost));
                double error = 0;
                for (int i = 0; i < n; i++) {
                    double diff = std::abs(result[i] - gold[op + (op == 6) + axis][i]);
                    if (!std::isfinite(diff))
                        throw std::runtime_error("nonfinite");
                    error = std::max(error, diff);
                }
                std::printf("%d,%d,%d,%d,%s,%d,%d,%.10g\n", w, h, kw, kh,
                            path == WidthPath::kWarpPrefix       ? "prefix"
                            : path == WidthPath::kDirectShuffle  ? "direct"
                            : cfg.haar_path == HaarPath::kAuto   ? "auto"
                            : cfg.haar_path == HaarPath::kFull   ? "full"
                            : cfg.haar_path == HaarPath::kSingle ? "single"
                                                                 : "bands",
                            op, axis, error);
                if (error > 1e-4)
                    throw std::runtime_error("FP64 difference exceeds 1e-4");
            }
        }
    }
    check(cudaFree(buffer));
}
int main() {
    std::puts("width,height,kw,kh,path,op,axis,error");
    try {
        RectExtents::Centered(3, 0);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    run(1, 1, 1, 1);
    run(11, 31, 2, 2);
    run(7, 211, 5, 193);
    run(2, 3, 5, 7);
    run(13, 33, 3, 3);
    run(19, 63, 4, 6);
    run(11, 65, 7, 31);
    run(17, 97, 5, 32);
    run(17, 67, 11, 33);
    run(15, 131, 3, 65);
    run(17, 37, 101, 101);
    run(9, 40, 7, 225);
    run(65, 129, 15, 35);
    run(67, 131, 15, 11);
    run(17, 67, 9, 11, true);
    run(13, 259, 7, 226);
    run(67, 31, 15, 301, true);
    run(11, 29, 301, 451);
}
