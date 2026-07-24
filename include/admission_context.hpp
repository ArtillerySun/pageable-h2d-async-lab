#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include <memory>

namespace transfer_lab {

enum class TransferStatus {
  Success,
  WouldBlock,
};

struct AdmissionConfig {
  int device = 0;
  std::size_t staging_threads = 2;
  std::size_t bundles = 2;
  std::size_t pinned_slots = 4;
  std::size_t chunk_bytes = 2u << 20;
};

class AdmissionContext;
class AdmissionContextImpl;

// A successful call reserves one complete transfer bundle and installs all
// CUDA work before returning. If no bundle is idle, the function returns
// WouldBlock without adding work or waits to user_stream. src, dst, context,
// and a non-default user_stream must remain valid until stream completion.
// CUDA Graph capture is rejected.
TransferStatus tryMemcpyAsync(AdmissionContext &context, void *dst,
                              const void *src, std::size_t bytes,
                              cudaStream_t user_stream);

class AdmissionContext {
public:
  explicit AdmissionContext(const AdmissionConfig &config = {});
  AdmissionContext(const AdmissionContext &) = delete;
  AdmissionContext &operator=(const AdmissionContext &) = delete;
  AdmissionContext(AdmissionContext &&) = delete;
  AdmissionContext &operator=(AdmissionContext &&) = delete;
  ~AdmissionContext();

private:
  std::unique_ptr<AdmissionContextImpl> impl_;

  friend TransferStatus tryMemcpyAsync(AdmissionContext &, void *, const void *,
                                       std::size_t, cudaStream_t);
};

} // namespace transfer_lab
