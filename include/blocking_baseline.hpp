#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>

namespace transfer_lab {

struct BlockingBaselineConfig {
  int device = 0;
  std::size_t worker_threads = 2;
  std::size_t slots_per_worker = 4;
  std::size_t chunk_bytes = 2u << 20;
};

class BlockingBaselineImpl;

// A deliberately simple pageable H2D baseline:
//   pageable source -> CPU memcpy -> reusable pinned slot -> cudaMemcpyAsync
//
// The function respects work already submitted to user_stream and returns only
// after every chunk reaches dst. It is a throughput baseline, not an async API.
class BlockingBaseline {
public:
  explicit BlockingBaseline(const BlockingBaselineConfig &config = {});
  BlockingBaseline(const BlockingBaseline &) = delete;
  BlockingBaseline &operator=(const BlockingBaseline &) = delete;
  BlockingBaseline(BlockingBaseline &&) = delete;
  BlockingBaseline &operator=(BlockingBaseline &&) = delete;
  ~BlockingBaseline();

  void copyH2D(void *dst, const void *src, std::size_t bytes,
               cudaStream_t user_stream);

  const BlockingBaselineConfig &config() const noexcept;

private:
  std::unique_ptr<BlockingBaselineImpl> impl_;
};

} // namespace transfer_lab
