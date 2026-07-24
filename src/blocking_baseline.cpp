#include "blocking_baseline.hpp"

#include "internal/cuda_check.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <future>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace transfer_lab {

class BlockingBaselineImpl {
public:
  explicit BlockingBaselineImpl(BlockingBaselineConfig config)
      : config_(std::move(config)) {
    if (config_.worker_threads == 0 || config_.slots_per_worker == 0 ||
        config_.chunk_bytes == 0) {
      throw std::invalid_argument(
          "baseline worker, slot, and chunk counts must be positive");
    }

    CUDA_CHECK(cudaSetDevice(config_.device));
    const std::size_t slot_count =
        config_.worker_threads * config_.slots_per_worker;
    CUDA_CHECK(cudaMallocHost(&pinned_, slot_count * config_.chunk_bytes));

    workers_.resize(config_.worker_threads);
    for (std::size_t worker_index = 0; worker_index < config_.worker_threads;
         ++worker_index) {
      Worker &worker = workers_[worker_index];
      CUDA_CHECK(
          cudaStreamCreateWithFlags(&worker.stream, cudaStreamNonBlocking));
      worker.events.resize(config_.slots_per_worker);
      for (cudaEvent_t &event : worker.events) {
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
      }
    }
  }

  ~BlockingBaselineImpl() {
    cudaSetDevice(config_.device);
    for (Worker &worker : workers_) {
      for (cudaEvent_t event : worker.events) {
        cudaEventDestroy(event);
      }
      cudaStreamDestroy(worker.stream);
    }
    cudaFreeHost(pinned_);
  }

  const BlockingBaselineConfig &config() const noexcept { return config_; }

  void copyH2D(void *dst, const void *src, std::size_t bytes,
               cudaStream_t user_stream) {
    if (!dst || !src || bytes == 0) {
      throw std::invalid_argument(
          "copyH2D requires non-null pointers and non-zero bytes");
    }

    // Buffers and streams are reused across calls. Serializing this blocking
    // baseline keeps its ownership rules explicit and easy to inspect.
    std::lock_guard<std::mutex> call_lock(call_mutex_);
    CUDA_CHECK(cudaSetDevice(config_.device));

    cudaEvent_t upstream = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&upstream, cudaEventDisableTiming));
    try {
      CUDA_CHECK(cudaEventRecord(upstream, user_stream));
      // CPU staging reads src, so waiting only on the GPU worker streams would
      // be insufficient. This blocking baseline deliberately waits on the
      // captured upstream point before any CPU worker may touch src.
      CUDA_CHECK(cudaEventSynchronize(upstream));
      CUDA_CHECK(cudaEventDestroy(upstream));
      upstream = nullptr;

      std::atomic<std::size_t> next_offset{0};
      std::vector<std::future<void>> tasks;
      tasks.reserve(config_.worker_threads);
      for (std::size_t worker_index = 0; worker_index < config_.worker_threads;
           ++worker_index) {
        tasks.emplace_back(std::async(std::launch::async, [this, worker_index,
                                                           dst, src, bytes,
                                                           &next_offset] {
          runWorker(worker_index, static_cast<std::byte *>(dst),
                    static_cast<const std::byte *>(src), bytes, next_offset);
        }));
      }

      std::exception_ptr first_error;
      for (auto &task : tasks) {
        try {
          task.get();
        } catch (...) {
          if (!first_error) {
            first_error = std::current_exception();
          }
        }
      }
      if (first_error) {
        std::rethrow_exception(first_error);
      }
    } catch (...) {
      if (upstream) {
        cudaEventDestroy(upstream);
      }
      throw;
    }
  }

private:
  struct Worker {
    cudaStream_t stream = nullptr;
    std::vector<cudaEvent_t> events;
  };

  void runWorker(std::size_t worker_index, std::byte *dst, const std::byte *src,
                 std::size_t bytes, std::atomic<std::size_t> &next_offset) {
    CUDA_CHECK(cudaSetDevice(config_.device));
    Worker &worker = workers_[worker_index];
    std::vector<bool> slot_in_flight(config_.slots_per_worker, false);
    std::size_t slot_index = 0;

    for (;;) {
      const std::size_t offset =
          next_offset.fetch_add(config_.chunk_bytes, std::memory_order_relaxed);
      if (offset >= bytes) {
        break;
      }

      const std::size_t count = std::min(config_.chunk_bytes, bytes - offset);
      if (slot_in_flight[slot_index]) {
        CUDA_CHECK(cudaEventSynchronize(worker.events[slot_index]));
      }

      const std::size_t global_slot =
          worker_index * config_.slots_per_worker + slot_index;
      auto *staging =
          static_cast<std::byte *>(pinned_) + global_slot * config_.chunk_bytes;
      std::memcpy(staging, src + offset, count);
      CUDA_CHECK(cudaMemcpyAsync(dst + offset, staging, count,
                                 cudaMemcpyHostToDevice, worker.stream));
      CUDA_CHECK(cudaEventRecord(worker.events[slot_index], worker.stream));
      slot_in_flight[slot_index] = true;
      slot_index = (slot_index + 1) % config_.slots_per_worker;
    }

    for (std::size_t index = 0; index < config_.slots_per_worker; ++index) {
      if (slot_in_flight[index]) {
        CUDA_CHECK(cudaEventSynchronize(worker.events[index]));
      }
    }
  }

  BlockingBaselineConfig config_;
  void *pinned_ = nullptr;
  std::vector<Worker> workers_;
  std::mutex call_mutex_;
};

BlockingBaseline::BlockingBaseline(const BlockingBaselineConfig &config)
    : impl_(std::make_unique<BlockingBaselineImpl>(config)) {}

BlockingBaseline::~BlockingBaseline() = default;

void BlockingBaseline::copyH2D(void *dst, const void *src, std::size_t bytes,
                               cudaStream_t user_stream) {
  impl_->copyH2D(dst, src, bytes, user_stream);
}

const BlockingBaselineConfig &BlockingBaseline::config() const noexcept {
  return impl_->config();
}

} // namespace transfer_lab
