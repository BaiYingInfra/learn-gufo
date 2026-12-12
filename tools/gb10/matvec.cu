#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace {
void Check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

// One warp per GGML Q8_0 row. Each 34-byte block starts with an FP16 scale.
__global__ void Q8(const unsigned char* weights, const float* x, float* y,
                   int blocks, int rows) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  if (row >= rows)
    return;
  const int lane = threadIdx.x;
  const auto* p = weights + static_cast<std::size_t>(row) * blocks * 34;
  float sum = 0;
  for (int i = 0; i < blocks; ++i, p += 34) {
    const float d = __half2float(*reinterpret_cast<const __half*>(p));
    sum += d * reinterpret_cast<const signed char*>(p + 2)[lane] *
           x[i * 32 + lane];
  }
  for (int offset = 16; offset; offset /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  if (lane == 0)
    y[row] = sum;
}

struct Buffer {
  void* ptr = nullptr;
  std::size_t capacity = 0;
  ~Buffer() { cudaFree(ptr); }
  void Reserve(std::size_t bytes) {
    if (bytes > capacity) {
      Check(cudaFree(ptr));
      ptr = nullptr;
      capacity = 0;
      Check(cudaMalloc(&ptr, bytes));
      capacity = bytes;
    }
  }
};
}  // namespace

void GufoQ8(const void* weights, const float* x, float* y, int cols, int rows) {
  thread_local Buffer input, output, staging;
  input.Reserve(cols * sizeof(float));
  output.Reserve(rows * sizeof(float));
  Check(cudaMemcpy(input.ptr, x, cols * sizeof(float), cudaMemcpyHostToDevice));
  // GB10 can address file-backed pages directly with Linux HMM/ATS. Stage
  // explicitly on drivers without pageable memory access.
  int pageable = 0;
  Check(cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, 0));
  if (!pageable) {
    const auto bytes = static_cast<std::size_t>(cols / 32) * rows * 34;
    staging.Reserve(bytes);
    Check(cudaMemcpy(staging.ptr, weights, bytes, cudaMemcpyHostToDevice));
    weights = staging.ptr;
  }
  Q8<<<(rows + 3) / 4, dim3(32, 4)>>>(
      static_cast<const unsigned char*>(weights),
      static_cast<const float*>(input.ptr), static_cast<float*>(output.ptr),
      cols / 32, rows);
  Check(cudaGetLastError());
  Check(
      cudaMemcpy(y, output.ptr, rows * sizeof(float), cudaMemcpyDeviceToHost));
}

std::string GufoDevice() {
  cudaDeviceProp p{};
  Check(cudaGetDeviceProperties(&p, 0));
  if (p.major != 12 || p.minor != 1)
    throw std::runtime_error("this build targets sm_121");
  return p.name;
}
