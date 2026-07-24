#include "transfer_context.hpp"

#include "internal/cuda_check.hpp"
#include "internal/device_requirements.hpp"
#include "internal/pool_concurrency.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace transfer_lab {

namespace {

// CPU writes ready after staging; GPU writes consumed after DMA.
struct alignas(64) SlotControl {
  volatile std::uint32_t ready = 0;
  volatile std::uint32_t consumed = 0;
};

struct PoolSlot {
  void *pinned = nullptr;
  SlotControl *host_control = nullptr;
  CUdeviceptr device_ready = 0;
  CUdeviceptr device_consumed = 0;
  std::uint32_t next_generation = 0;
};

struct PoolJob {
  const std::byte *src = nullptr;
  std::byte *dst = nullptr;
  std::size_t bytes = 0;
  std::vector<std::uint32_t> generations;
  unsigned long long user_stream_id = 0;
  std::size_t lane_index = 0;
};

struct StreamBinding {
  std::size_t lane_index = 0;
  std::size_t pending_jobs = 0;
};

struct TransferLane {
  cudaStream_t copy_stream = nullptr;
  std::vector<PoolSlot> slots;
  std::mutex submit_mutex;
  std::size_t pending_bytes = 0;
};

struct CallbackData {
  TransferContextImpl *owner = nullptr;
  std::shared_ptr<PoolJob> job;
};

} // namespace

class TransferContextImpl {
public:
  explicit TransferContextImpl(const TransferConfig &config) : config_(config) {
    if (config_.staging_threads == 0 || config_.copy_lanes == 0 ||
        config_.pinned_slots == 0 || config_.chunk_bytes == 0) {
      throw std::invalid_argument("staging_threads, copy_lanes, pinned_slots "
                                  "and chunk_bytes must be positive");
    }

    CUDA_CHECK(cudaSetDevice(config_.device));
    CUDA_CHECK(cudaFree(nullptr));
    CU_CHECK(cuInit(0));
    requireTransferDeviceSupport(config_.device);

    lanes_.reserve(config_.copy_lanes);
    for (std::size_t lane_index = 0; lane_index < config_.copy_lanes;
         ++lane_index) {
      auto lane = std::make_unique<TransferLane>();
      CUDA_CHECK(
          cudaStreamCreateWithFlags(&lane->copy_stream, cudaStreamNonBlocking));

      lane->slots.reserve(config_.pinned_slots);
      for (std::size_t slot_index = 0; slot_index < config_.pinned_slots;
           ++slot_index) {
        lane->slots.emplace_back();
        PoolSlot &slot = lane->slots.back();
        CUDA_CHECK(cudaMallocHost(&slot.pinned, config_.chunk_bytes));

        void *control = nullptr;
        CUDA_CHECK(
            cudaHostAlloc(&control, sizeof(SlotControl), cudaHostAllocMapped));
        slot.host_control = new (control) SlotControl{};

        void *device_control = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&device_control, control, 0));
        const auto base = reinterpret_cast<CUdeviceptr>(device_control);
        slot.device_ready = base + offsetof(SlotControl, ready);
        slot.device_consumed = base + offsetof(SlotControl, consumed);
      }
      lanes_.push_back(std::move(lane));
    }

    staging_pool_ = std::make_unique<ThreadPool>(config_.staging_threads);
  }

  ~TransferContextImpl() {
    CUDA_CHECK(cudaSetDevice(config_.device));
    // Lane callbacks still need the staging pool, so destroy it afterwards.
    for (auto &lane : lanes_) {
      CUDA_CHECK(cudaStreamSynchronize(lane->copy_stream));
    }
    staging_pool_.reset();

    for (auto &lane : lanes_) {
      for (auto &slot : lane->slots) {
        CUDA_CHECK(cudaFreeHost(slot.host_control));
        CUDA_CHECK(cudaFreeHost(slot.pinned));
      }
      CUDA_CHECK(cudaStreamDestroy(lane->copy_stream));
    }
  }

  void memcpyAsync(void *dst, const void *src, std::size_t bytes,
                   cudaStream_t user_stream) {
    CUDA_CHECK(cudaSetDevice(config_.device));
    if (bytes != 0 && (!dst || !src)) {
      throw std::invalid_argument(
          "src and dst must be non-null for a non-empty transfer");
    }

    if (bytes == 0) {
      return;
    }

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(user_stream, &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone) {
      throw std::runtime_error(
          "memcpyAsync is not supported during CUDA stream capture");
    }

    cudaEvent_t completion = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&completion, cudaEventDisableTiming));

    auto job = std::make_shared<PoolJob>();
    job->src = static_cast<const std::byte *>(src);
    job->dst = static_cast<std::byte *>(dst);
    job->bytes = bytes;
    job->generations.resize((bytes + config_.chunk_bytes - 1) /
                            config_.chunk_bytes);
    CUDA_CHECK(cudaStreamGetId(user_stream, &job->user_stream_id));

    job->lane_index = acquireLane(job->user_stream_id, bytes);
    TransferLane &lane = *lanes_[job->lane_index];
    std::lock_guard<std::mutex> submit_lock(lane.submit_mutex);

    if (job->generations.size() > std::numeric_limits<std::uint32_t>::max()) {
      releaseLane(*job);
      throw std::overflow_error("job has too many chunks");
    }
    for (const auto &slot : lane.slots) {
      if (slot.next_generation >
          std::numeric_limits<std::uint32_t>::max() - job->generations.size()) {
        releaseLane(*job);
        throw std::overflow_error("slot generation exhausted");
      }
    }

    for (std::size_t chunk_index = 0; chunk_index < job->generations.size();
         ++chunk_index) {
      PoolSlot &slot = lane.slots[chunk_index % lane.slots.size()];
      job->generations[chunk_index] = ++slot.next_generation;
    }

    cudaEvent_t upstream = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&upstream, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(upstream, user_stream));
    CUDA_CHECK(cudaStreamWaitEvent(lane.copy_stream, upstream, 0));

    // This callback dispatches CPU memcpy tasks and makes no CUDA calls.
    auto *start = new CallbackData{this, job};
    CUDA_CHECK(cudaLaunchHostFunc(lane.copy_stream,
                                  &TransferContextImpl::startStaging, start));

    // Install the complete wait -> H2D -> consumed skeleton before returning.
    for (std::size_t chunk_index = 0; chunk_index < job->generations.size();
         ++chunk_index) {
      PoolSlot &slot = lane.slots[chunk_index % lane.slots.size()];
      const std::uint32_t generation = job->generations[chunk_index];
      const std::size_t offset = chunk_index * config_.chunk_bytes;
      const std::size_t count =
          std::min(config_.chunk_bytes, job->bytes - offset);

      CU_CHECK(cuStreamWaitValue32(reinterpret_cast<CUstream>(lane.copy_stream),
                                   slot.device_ready, generation,
                                   CU_STREAM_WAIT_VALUE_GEQ));
      CUDA_CHECK(cudaMemcpyAsync(job->dst + offset, slot.pinned, count,
                                 cudaMemcpyHostToDevice, lane.copy_stream));
      CU_CHECK(cuStreamWriteValue32(
          reinterpret_cast<CUstream>(lane.copy_stream), slot.device_consumed,
          generation, CU_STREAM_WRITE_VALUE_DEFAULT));
    }

    CUDA_CHECK(cudaEventRecord(completion, lane.copy_stream));
    CUDA_CHECK(cudaStreamWaitEvent(user_stream, completion, 0));

    // The finish callback keeps the Job alive until the Lane reaches the end.
    auto *finish = new CallbackData{this, job};
    CUDA_CHECK(cudaLaunchHostFunc(lane.copy_stream,
                                  &TransferContextImpl::finishJob, finish));

    CUDA_CHECK(cudaEventDestroy(upstream));
    CUDA_CHECK(cudaEventDestroy(completion));
  }

private:
  static void startStaging(void *data) {
    std::unique_ptr<CallbackData> callback(static_cast<CallbackData *>(data));
    TransferContextImpl &owner = *callback->owner;
    const std::shared_ptr<PoolJob> job = std::move(callback->job);
    TransferLane &lane = *owner.lanes_[job->lane_index];
    const std::size_t chunk_bytes = owner.config_.chunk_bytes;

    for (std::size_t chunk_index = 0; chunk_index < job->generations.size();
         ++chunk_index) {
      owner.staging_pool_->submit([&lane, job, chunk_index, chunk_bytes] {
        PoolSlot &slot = lane.slots[chunk_index % lane.slots.size()];
        const std::uint32_t generation = job->generations[chunk_index];

        if (generation > 1) {
          while (slot.host_control->consumed < generation - 1) {
            std::this_thread::yield();
          }
          std::atomic_thread_fence(std::memory_order_acquire);
        }

        const std::size_t offset = chunk_index * chunk_bytes;
        const std::size_t count = std::min(chunk_bytes, job->bytes - offset);
        std::memcpy(slot.pinned, job->src + offset, count);

        std::atomic_thread_fence(std::memory_order_release);
        slot.host_control->ready = generation;
      });
    }
  }

  static void finishJob(void *data) {
    std::unique_ptr<CallbackData> callback(static_cast<CallbackData *>(data));
    callback->owner->releaseLane(*callback->job);
  }

  std::size_t acquireLane(unsigned long long user_stream_id,
                          std::size_t bytes) {
    std::lock_guard<std::mutex> lock(binding_mutex_);
    auto existing = stream_bindings_.find(user_stream_id);
    if (existing != stream_bindings_.end()) {
      ++existing->second.pending_jobs;
      lanes_[existing->second.lane_index]->pending_bytes += bytes;
      return existing->second.lane_index;
    }

    std::size_t best_lane = next_lane_tie_break_;
    for (std::size_t offset = 1; offset < lanes_.size(); ++offset) {
      const std::size_t candidate =
          (next_lane_tie_break_ + offset) % lanes_.size();
      if (lanes_[candidate]->pending_bytes < lanes_[best_lane]->pending_bytes) {
        best_lane = candidate;
      }
    }
    next_lane_tie_break_ = (best_lane + 1) % lanes_.size();
    stream_bindings_.emplace(user_stream_id, StreamBinding{best_lane, 1});
    lanes_[best_lane]->pending_bytes += bytes;
    return best_lane;
  }

  void releaseLane(const PoolJob &job) {
    std::lock_guard<std::mutex> lock(binding_mutex_);
    auto binding = stream_bindings_.find(job.user_stream_id);
    lanes_[job.lane_index]->pending_bytes -= job.bytes;
    if (--binding->second.pending_jobs == 0) {
      stream_bindings_.erase(binding);
    }
  }

  TransferConfig config_;
  std::unique_ptr<ThreadPool> staging_pool_;
  std::vector<std::unique_ptr<TransferLane>> lanes_;
  std::mutex binding_mutex_;
  std::unordered_map<unsigned long long, StreamBinding> stream_bindings_;
  std::size_t next_lane_tie_break_ = 0;
};

TransferContext::TransferContext(const TransferConfig &config)
    : impl_(std::make_unique<TransferContextImpl>(config)) {}

TransferContext::~TransferContext() = default;

void memcpyAsync(TransferContext &context, void *dst, const void *src,
                 std::size_t bytes, cudaStream_t user_stream) {
  context.impl_->memcpyAsync(dst, src, bytes, user_stream);
}

} // namespace transfer_lab
