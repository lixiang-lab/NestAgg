# NestAgg

A CUDA library for rectangular window aggregation. It supports local mean and variance, guided filtering, and Haar edge and line responses.

## Publication

[An Embedded GPU Execution Framework for Rectangular Window-Based Local Aggregation](https://doi.org/10.1145/3871077)<br>
Xiang Li, Qiong Chang, Ziyang Yu, Yun Li, Jun Miyazaki<br>
*ACM Transactions on Architecture and Code Optimization (TACO)*, 2026.

## Requirements

- NVIDIA GPU and CUDA Toolkit
- C++17 compiler and CMake 3.22 or later

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Usage

Link against `nestagg` and include [rectagg/ours.cuh](include/rectagg/ours.cuh). For a sequence of equally sized images, reuse one `OursPlan` for guided filters and Haar operators.

Run the [reference tests](tests/check.cpp) for all seven operators.

```sh
./build/check_window
```

The test prints the image size, window size, implementation, operator, axis and maximum absolute error as CSV.

## CUDA API

This example computes a 15×31 local mean. Input and output are separate, contiguous `float32` images on the GPU. Windows are clipped at image boundaries. The default configuration selects the kernel automatically and uses a sliding sum for widths above 225.

```cpp
#include "rectagg/ours.cuh"

cudaError_t box_mean(const float* input, float* output, int rows, int cols) {
    using namespace rectagg::ours;
    auto window = RectExtents::Centered(15, 31);
    mean({input, rows, cols, 1}, {output, rows, cols, 1}, window, {});
    return cudaStreamSynchronize(nullptr);
}
```

## Benchmark

Profile the kernels on the reference test cases with NVIDIA Nsight Systems.

```sh
nsys profile --trace=cuda --sample=none --stats=true ./build/check_window
```

## Citation

```bibtex
@article{li2026nestagg,
  author  = {Li, Xiang and Chang, Qiong and Yu, Ziyang and Li, Yun and Miyazaki, Jun},
  title   = {An Embedded {GPU} Execution Framework for Rectangular Window-Based Local Aggregation},
  journal = {ACM Transactions on Architecture and Code Optimization},
  year    = {2026},
  doi     = {10.1145/3871077}
}
```
