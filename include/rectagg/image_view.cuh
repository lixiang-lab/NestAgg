#pragma once
#include <cuda_runtime.h>

namespace rectagg {
struct ImageViewF32 {
    float* data;
    int rows;
    int cols;
    int channels;
};
struct ConstImageViewF32 {
    const float* data;
    int rows;
    int cols;
    int channels;
};

} // namespace rectagg
