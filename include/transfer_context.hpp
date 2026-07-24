#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>

namespace transfer_lab {

struct TransferConfig {
  int device = 0;
  std::size_t staging_threads = 2;
  std::size_t copy_lanes = 2;
  std::size_t pinned_slots = 4;
  std::size_t chunk_bytes = 2u << 20;
};

class TransferContext;
class TransferContextImpl;

// Experimental host-asynchronous H2D copy. The user stream receives a
// whole-job completion gate before this function returns. Fixed finite lanes
// do not provide a general deadlock-free guarantee for arbitrary dependency
// graphs; see docs/research_notes.md.
//
// src and dst are non-owning and must remain valid and unmodified until the
// user stream completes. context and a non-default user stream must also
// outlive the transfer. CUDA Graph capture is rejected.
void memcpyAsync(TransferContext &context, void *dst, const void *src,
                 std::size_t bytes, cudaStream_t user_stream);

// Owns transfer resources and configuration; it is not itself a copy API.
// The staging pool and fixed copy lanes (stream + private pinned slots) are
// private state.
class TransferContext {
public:
  explicit TransferContext(const TransferConfig &config = {});
  TransferContext(const TransferContext &) = delete;
  TransferContext &operator=(const TransferContext &) = delete;
  TransferContext(TransferContext &&) = delete;
  TransferContext &operator=(TransferContext &&) = delete;
  ~TransferContext();

private:
  std::unique_ptr<TransferContextImpl> impl_;

  friend void memcpyAsync(TransferContext &, void *, const void *, std::size_t,
                          cudaStream_t);
};

} // namespace transfer_lab
