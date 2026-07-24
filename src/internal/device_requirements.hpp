#pragma once

#include "cuda_check.hpp"

#include <atomic>
#include <cstdint>
#include <stdexcept>

namespace transfer_lab {

inline bool probeStreamMemoryOperations(int device_ordinal) {
  CUDA_CHECK(cudaSetDevice(device_ordinal));

  void *allocation = nullptr;
  void *device_pointer = nullptr;
  cudaStream_t stream = nullptr;
  CUDA_CHECK(
      cudaHostAlloc(&allocation, sizeof(std::uint32_t), cudaHostAllocMapped));
  auto *host_word = static_cast<volatile std::uint32_t *>(allocation);
  *host_word = 1;
  std::atomic_thread_fence(std::memory_order_release);
  CUDA_CHECK(cudaHostGetDevicePointer(&device_pointer, allocation, 0));
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  const CUresult wait_result =
      cuStreamWaitValue32(reinterpret_cast<CUstream>(stream),
                          reinterpret_cast<CUdeviceptr>(device_pointer), 1,
                          CU_STREAM_WAIT_VALUE_GEQ);
  CUresult write_result = CUDA_ERROR_NOT_SUPPORTED;
  if (wait_result == CUDA_SUCCESS) {
    write_result =
        cuStreamWriteValue32(reinterpret_cast<CUstream>(stream),
                             reinterpret_cast<CUdeviceptr>(device_pointer), 2,
                             CU_STREAM_WRITE_VALUE_DEFAULT);
  }

  bool supported = false;
  if (wait_result == CUDA_SUCCESS && write_result == CUDA_SUCCESS) {
    supported = cudaStreamSynchronize(stream) == cudaSuccess;
    std::atomic_thread_fence(std::memory_order_acquire);
    supported = supported && *host_word == 2;
  }

  cudaStreamDestroy(stream);
  cudaFreeHost(allocation);
  return supported;
}

inline void requireTransferDeviceSupport(int device_ordinal) {
  int can_map_host_memory = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(
      &can_map_host_memory, cudaDevAttrCanMapHostMemory, device_ordinal));

  if (!can_map_host_memory || !probeStreamMemoryOperations(device_ordinal)) {
    throw std::runtime_error(
        "device must support mapped host memory and CUDA stream memory "
        "operations");
  }
}

} // namespace transfer_lab
