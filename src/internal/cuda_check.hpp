#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace transfer_lab {

inline void checkCuda(cudaError_t result, const char *expression,
                      const char *file, int line) {
  if (result == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "CUDA error at %s:%d: %s -> %s\n", file, line,
               expression, cudaGetErrorString(result));
  std::abort();
}

inline void checkDriver(CUresult result, const char *expression,
                        const char *file, int line) {
  if (result == CUDA_SUCCESS) {
    return;
  }
  const char *name = nullptr;
  const char *message = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &message);
  std::fprintf(stderr, "CUDA driver error at %s:%d: %s -> %s: %s\n", file, line,
               expression, name ? name : "unknown",
               message ? message : "unknown");
  std::abort();
}

} // namespace transfer_lab

#define CUDA_CHECK(expr)                                                       \
  ::transfer_lab::checkCuda((expr), #expr, __FILE__, __LINE__)
#define CU_CHECK(expr)                                                         \
  ::transfer_lab::checkDriver((expr), #expr, __FILE__, __LINE__)
