### NestAgg

CUDA library for aggregating image values over rectangular windows. The [public API](include/rectagg/ours.cuh) exposes the operations implemented in [window.cu](src/window.cu) and [haar.cu](src/haar.cu). See the [reference test](tests/check.cpp) for example calls.

[An Embedded GPU Execution Framework for Rectangular Window-Based Local Aggregation](https://doi.org/10.1145/3871077)<br>
Xiang Li, Qiong Chang, Ziyang Yu, Yun Li, Jun Miyazaki<br>
*ACM Transactions on Architecture and Code Optimization (TACO), 2026*

#### Build and test

Use CMake 3.24 or later, the CUDA Toolkit and a CUDA-capable NVIDIA GPU.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```
