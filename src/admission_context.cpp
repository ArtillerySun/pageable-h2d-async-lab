#include "internal/cuda_check.hpp"
#include "internal/device_requirements.hpp"
#include "internal/pool_concurrency.hpp"

#include "admission_context.hpp"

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
#include <vector>

namespace transfer_lab {
namespace {

struct alignas(64) SlotControl {
  volatile std::uint32_t ready = 0;
  volatile std::uint32_t consumed = 0;
};

struct Slot {
  void *pinned = nullptr;
  SlotControl *host_control = nullptr;
  CUdeviceptr device_ready = 0;
  CUdeviceptr device_consumed = 0;
};

struct Bundle {
  cudaStream_t copy_stream = nullptr;
  std::vector<Slot> slots;
  bool busy = false;
};

struct Job {
  const std::byte *src = nullptr;
  std::byte *dst = nullptr;
  std::size_t bytes = 0;
  std::size_t bundle_index = 0;
  std::vector<std::uint32_t> generations;
};

struct CallbackData {
  AdmissionContextImpl *owner = nullptr;
  std::shared_ptr<Job> job;
};

} // namespace

class AdmissionContextImpl {
public:
  explicit AdmissionContextImpl(const AdmissionConfig &config)
      : config_(config) {
    if (config_.staging_threads == 0 || config_.bundles == 0 ||
        config_.pinned_slots == 0 || config_.chunk_bytes == 0) {
      throw std::invalid_argument(
          "staging_threads, bundles, pinned_slots and chunk_bytes must be "
          "positive");
    }

    CUDA_CHECK(cudaSetDevice(config_.device));
    CUDA_CHECK(cudaFree(nullptr));
    CU_CHECK(cuInit(0));
    requireTransferDeviceSupport(config_.device);

    bundles_.reserve(config_.bundles);
    for (std::size_t bundle_index = 0; bundle_index < config_.bundles;
         ++bundle_index) {
      auto bundle = std::make_unique<Bundle>();
      CUDA_CHECK(cudaStreamCreateWithFlags(&bundle->copy_stream,
                                           cudaStreamNonBlocking));
      bundle->slots.reserve(config_.pinned_slots);
      for (std::size_t slot_index = 0; slot_index < config_.pinned_slots;
           ++slot_index) {
        bundle->slots.emplace_back();
        Slot &slot = bundle->slots.back();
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
      bundles_.push_back(std::move(bundle));
    }
    staging_pool_ = std::make_unique<ThreadPool>(config_.staging_threads);
  }

  ~AdmissionContextImpl() {
    CUDA_CHECK(cudaSetDevice(config_.device));
    for (auto &bundle : bundles_) {
      CUDA_CHECK(cudaStreamSynchronize(bundle->copy_stream));
    }
    staging_pool_.reset();
    for (auto &bundle : bundles_) {
      for (auto &slot : bundle->slots) {
        CUDA_CHECK(cudaFreeHost(slot.host_control));
        CUDA_CHECK(cudaFreeHost(slot.pinned));
      }
      CUDA_CHECK(cudaStreamDestroy(bundle->copy_stream));
    }
  }

  TransferStatus tryMemcpyAsync(void *dst, const void *src, std::size_t bytes,
                                cudaStream_t user_stream) {
    CUDA_CHECK(cudaSetDevice(config_.device));
    if (bytes != 0 && (!dst || !src)) {
      throw std::invalid_argument(
          "src and dst must be non-null for a non-empty transfer");
    }
    if (bytes == 0) {
      return TransferStatus::Success;
    }

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(user_stream, &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone) {
      throw std::runtime_error(
          "tryMemcpyAsync is not supported during CUDA stream capture");
    }

    // Validate every bounded counter before reserving a bundle or changing
    // user_stream. This makes all ordinary rejection paths failure-atomic.
    const std::size_t chunks = (bytes - 1) / config_.chunk_bytes + 1;
    const std::size_t uses_per_slot = (chunks - 1) / config_.pinned_slots + 1;
    if (uses_per_slot > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error(
          "job exhausts the 32-bit slot generation counter");
    }

    const std::size_t bundle_index = tryAcquireBundle();
    if (bundle_index == bundles_.size()) {
      return TransferStatus::WouldBlock;
    }

    Bundle &bundle = *bundles_[bundle_index];
    auto job = std::make_shared<Job>();
    job->src = static_cast<const std::byte *>(src);
    job->dst = static_cast<std::byte *>(dst);
    job->bytes = bytes;
    job->bundle_index = bundle_index;
    job->generations.resize(chunks);

    for (Slot &slot : bundle.slots) {
      slot.host_control->ready = 0;
      slot.host_control->consumed = 0;
    }
    for (std::size_t chunk_index = 0; chunk_index < chunks; ++chunk_index) {
      job->generations[chunk_index] =
          static_cast<std::uint32_t>(chunk_index / bundle.slots.size() + 1);
    }

    cudaEvent_t upstream = nullptr;
    cudaEvent_t completion = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&upstream, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&completion, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(upstream, user_stream));
    CUDA_CHECK(cudaStreamWaitEvent(bundle.copy_stream, upstream, 0));

    auto *start = new CallbackData{this, job};
    CUDA_CHECK(cudaLaunchHostFunc(bundle.copy_stream,
                                  &AdmissionContextImpl::startStaging, start));

    for (std::size_t chunk_index = 0; chunk_index < chunks; ++chunk_index) {
      Slot &slot = bundle.slots[chunk_index % bundle.slots.size()];
      const std::uint32_t generation = job->generations[chunk_index];
      const std::size_t offset = chunk_index * config_.chunk_bytes;
      const std::size_t count =
          std::min(config_.chunk_bytes, job->bytes - offset);

      CU_CHECK(cuStreamWaitValue32(
          reinterpret_cast<CUstream>(bundle.copy_stream), slot.device_ready,
          generation, CU_STREAM_WAIT_VALUE_GEQ));
      CUDA_CHECK(cudaMemcpyAsync(job->dst + offset, slot.pinned, count,
                                 cudaMemcpyHostToDevice, bundle.copy_stream));
      CU_CHECK(cuStreamWriteValue32(
          reinterpret_cast<CUstream>(bundle.copy_stream), slot.device_consumed,
          generation, CU_STREAM_WRITE_VALUE_DEFAULT));
    }

    CUDA_CHECK(cudaEventRecord(completion, bundle.copy_stream));
    CUDA_CHECK(cudaStreamWaitEvent(user_stream, completion, 0));
    auto *finish = new CallbackData{this, job};
    CUDA_CHECK(cudaLaunchHostFunc(bundle.copy_stream,
                                  &AdmissionContextImpl::finishJob, finish));

    CUDA_CHECK(cudaEventDestroy(upstream));
    CUDA_CHECK(cudaEventDestroy(completion));
    return TransferStatus::Success;
  }

private:
  std::size_t tryAcquireBundle() {
    std::lock_guard<std::mutex> lock(bundle_mutex_);
    for (std::size_t index = 0; index < bundles_.size(); ++index) {
      if (!bundles_[index]->busy) {
        bundles_[index]->busy = true;
        return index;
      }
    }
    return bundles_.size();
  }

  void releaseBundle(std::size_t index) {
    std::lock_guard<std::mutex> lock(bundle_mutex_);
    bundles_[index]->busy = false;
  }

  static void startStaging(void *opaque) {
    std::unique_ptr<CallbackData> callback(static_cast<CallbackData *>(opaque));
    AdmissionContextImpl &owner = *callback->owner;
    const std::shared_ptr<Job> job = std::move(callback->job);
    Bundle &bundle = *owner.bundles_[job->bundle_index];
    const std::size_t chunk_bytes = owner.config_.chunk_bytes;

    for (std::size_t chunk_index = 0; chunk_index < job->generations.size();
         ++chunk_index) {
      owner.staging_pool_->submit([&bundle, job, chunk_index, chunk_bytes] {
        Slot &slot = bundle.slots[chunk_index % bundle.slots.size()];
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

  static void finishJob(void *opaque) {
    std::unique_ptr<CallbackData> callback(static_cast<CallbackData *>(opaque));
    callback->owner->releaseBundle(callback->job->bundle_index);
  }

  AdmissionConfig config_;
  std::unique_ptr<ThreadPool> staging_pool_;
  std::vector<std::unique_ptr<Bundle>> bundles_;
  std::mutex bundle_mutex_;
};

AdmissionContext::AdmissionContext(const AdmissionConfig &config)
    : impl_(std::make_unique<AdmissionContextImpl>(config)) {}

AdmissionContext::~AdmissionContext() = default;

TransferStatus tryMemcpyAsync(AdmissionContext &context, void *dst,
                              const void *src, std::size_t bytes,
                              cudaStream_t user_stream) {
  return context.impl_->tryMemcpyAsync(dst, src, bytes, user_stream);
}

} // namespace transfer_lab
