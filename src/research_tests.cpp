#include "internal/cuda_check.hpp"
#include "internal/device_requirements.hpp"

#include "admission_context.hpp"
#include "transfer_context.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace transfer_lab {
namespace {

constexpr std::size_t kBytes = 1u << 20;

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Exception, typename Function>
void requireThrows(Function &&function, const std::string &message) {
  try {
    function();
  } catch (const Exception &) {
    return;
  }
  throw std::runtime_error(message);
}

void verify(const void *device, const std::vector<unsigned char> &expected) {
  std::vector<unsigned char> actual(expected.size());
  CUDA_CHECK(
      cudaMemcpy(actual.data(), device, actual.size(), cudaMemcpyDeviceToHost));
  require(actual == expected, "device data verification failed");
}

struct TestResources {
  explicit TestResources(std::size_t stream_count, std::size_t gate_count_value)
      : streams(stream_count, nullptr), destinations(stream_count, nullptr),
        gate_count(gate_count_value) {
    for (std::size_t i = 0; i < stream_count; ++i) {
      CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
      CUDA_CHECK(cudaMalloc(&destinations[i], kBytes));
    }
    CUDA_CHECK(cudaHostAlloc(&gate_allocation,
                             gate_count_value * sizeof(std::uint32_t),
                             cudaHostAllocMapped));
    gates = static_cast<volatile std::uint32_t *>(gate_allocation);
    for (std::size_t i = 0; i < gate_count_value; ++i) {
      gates[i] = 0;
    }
    CUDA_CHECK(cudaHostGetDevicePointer(&gate_device, gate_allocation, 0));
  }

  ~TestResources() {
    for (cudaStream_t stream : streams) {
      cudaStreamDestroy(stream);
    }
    for (void *destination : destinations) {
      cudaFree(destination);
    }
    cudaFreeHost(gate_allocation);
  }

  CUdeviceptr gateDevice(std::size_t index) const {
    return reinterpret_cast<CUdeviceptr>(gate_device) +
           index * sizeof(std::uint32_t);
  }

  void releaseFromHost() {
    std::atomic_thread_fence(std::memory_order_release);
    for (std::size_t i = 0; i < gate_count; ++i) {
      gates[i] = 1;
    }
  }

  std::vector<cudaStream_t> streams;
  std::vector<void *> destinations;
  std::size_t gate_count;
  void *gate_allocation = nullptr;
  volatile std::uint32_t *gates = nullptr;
  void *gate_device = nullptr;
};

void waitForBundleRelease(AdmissionContext &context, void *dst, const void *src,
                          std::size_t bytes, cudaStream_t stream) {
  TransferStatus status = TransferStatus::WouldBlock;
  for (int attempt = 0; attempt < 100 && status == TransferStatus::WouldBlock;
       ++attempt) {
    status = tryMemcpyAsync(context, dst, src, bytes, stream);
    if (status == TransferStatus::WouldBlock) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  require(status == TransferStatus::Success,
          "bundle was not released after admitted work completed");
}

void reportDeviceCapabilities() {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  require(device_count > 0, "no CUDA device is available");

  std::cout << "[INFO] CUDA device capability report (" << device_count
            << " device(s))\n";
  for (int device = 0; device < device_count; ++device) {
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    int pageable = 0;
    int host_page_tables = 0;
    int concurrent_managed = 0;
    int host_register = 0;
    int can_map_host = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&pageable,
                                      cudaDevAttrPageableMemoryAccess, device));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &host_page_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables,
        device));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &concurrent_managed, cudaDevAttrConcurrentManagedAccess, device));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &host_register, cudaDevAttrHostRegisterSupported, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&can_map_host,
                                      cudaDevAttrCanMapHostMemory, device));
    const bool stream_mem_ops =
        can_map_host != 0 && probeStreamMemoryOperations(device);
    std::cout << "  device " << device << " " << properties.name
              << ": pageableAccess=" << pageable
              << ", hostPageTables=" << host_page_tables
              << ", concurrentManaged=" << concurrent_managed
              << ", hostRegister=" << host_register
              << ", canMapHost=" << can_map_host
              << ", streamMemOpsProbe=" << (stream_mem_ops ? "pass" : "fail")
              << "\n";
  }
}

void testPerThreadDefaultStreamIdentity(int device) {
  struct Result {
    std::uintptr_t raw = 0;
    unsigned long long id = 0;
  };
  Result results[2];
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  std::thread threads[2];

  for (int index = 0; index < 2; ++index) {
    threads[index] = std::thread([&, index] {
      CUDA_CHECK(cudaSetDevice(device));
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      cudaStream_t stream = cudaStreamPerThread;
      results[index].raw = reinterpret_cast<std::uintptr_t>(stream);
      CUDA_CHECK(cudaStreamGetId(stream, &results[index].id));
    });
  }
  while (ready.load(std::memory_order_acquire) != 2) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);
  for (auto &thread : threads) {
    thread.join();
  }

  require(results[0].raw == results[1].raw,
          "PTDS raw handles unexpectedly differ; test assumption changed");
  require(results[0].id != results[1].id,
          "cudaStreamGetId did not distinguish per-thread default streams");
  std::cout << "[PASS] PTDS raw handle collision: raw=0x" << std::hex
            << results[0].raw << std::dec << ", ids=" << results[0].id << "/"
            << results[1].id << "\n";
}

void testPerThreadDefaultStreamsUseDistinctBindings(
    const std::vector<unsigned char> &source, int device) {
  TransferConfig config;
  config.device = device;
  config.staging_threads = 2;
  config.copy_lanes = 2;
  config.pinned_slots = 2;
  config.chunk_bytes = kBytes;
  TransferContext context(config);

  void *gate_allocation = nullptr;
  void *gate_device_pointer = nullptr;
  void *blocked_destination = nullptr;
  void *ready_destination = nullptr;
  cudaEvent_t ready_done = nullptr;
  CUDA_CHECK(cudaHostAlloc(&gate_allocation, sizeof(std::uint32_t),
                           cudaHostAllocMapped));
  auto *gate = static_cast<volatile std::uint32_t *>(gate_allocation);
  *gate = 0;
  CUDA_CHECK(
      cudaHostGetDevicePointer(&gate_device_pointer, gate_allocation, 0));
  CUDA_CHECK(cudaMalloc(&blocked_destination, kBytes));
  CUDA_CHECK(cudaMalloc(&ready_destination, kBytes));
  CUDA_CHECK(cudaEventCreateWithFlags(&ready_done, cudaEventDisableTiming));

  std::atomic<bool> blocker_submitted{false};
  std::atomic<bool> ready_recorded{false};
  std::atomic<bool> finish_threads{false};

  std::thread blocker([&] {
    CUDA_CHECK(cudaSetDevice(device));
    CU_CHECK(
        cuStreamWaitValue32(reinterpret_cast<CUstream>(cudaStreamPerThread),
                            reinterpret_cast<CUdeviceptr>(gate_device_pointer),
                            1, CU_STREAM_WAIT_VALUE_GEQ));
    memcpyAsync(context, blocked_destination, source.data(), kBytes,
                cudaStreamPerThread);
    blocker_submitted.store(true, std::memory_order_release);
    while (!finish_threads.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
  });

  std::thread ready([&] {
    CUDA_CHECK(cudaSetDevice(device));
    while (!blocker_submitted.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    memcpyAsync(context, ready_destination, source.data(), kBytes,
                cudaStreamPerThread);
    CUDA_CHECK(cudaEventRecord(ready_done, cudaStreamPerThread));
    ready_recorded.store(true, std::memory_order_release);
    while (!finish_threads.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
  });

  while (!ready_recorded.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const cudaError_t ready_status = cudaEventQuery(ready_done);
  const bool ready_bypassed_blocker = ready_status == cudaSuccess;
  if (ready_status != cudaSuccess && ready_status != cudaErrorNotReady) {
    CUDA_CHECK(ready_status);
  }

  std::atomic_thread_fence(std::memory_order_release);
  *gate = 1;
  finish_threads.store(true, std::memory_order_release);
  blocker.join();
  ready.join();

  verify(blocked_destination, source);
  verify(ready_destination, source);
  CUDA_CHECK(cudaEventDestroy(ready_done));
  CUDA_CHECK(cudaFree(blocked_destination));
  CUDA_CHECK(cudaFree(ready_destination));
  CUDA_CHECK(cudaFreeHost(gate_allocation));

  require(ready_bypassed_blocker,
          "different PTDS instances shared one sticky Lane binding");
  std::cout << "[PASS] distinct PTDS IDs received distinct Lane bindings\n";
}

void testFixedLaneDependencyCycle(const std::vector<unsigned char> &source,
                                  int device, std::size_t lanes) {
  TransferConfig config;
  config.device = device;
  config.staging_threads = lanes;
  config.copy_lanes = lanes;
  config.pinned_slots = 2;
  config.chunk_bytes = kBytes;
  TransferContext context(config);
  TestResources resources(lanes + 1, lanes);

  for (std::size_t lane = 0; lane < lanes; ++lane) {
    CU_CHECK(cuStreamWaitValue32(
        reinterpret_cast<CUstream>(resources.streams[lane]),
        resources.gateDevice(lane), 1, CU_STREAM_WAIT_VALUE_GEQ));
    memcpyAsync(context, resources.destinations[lane], source.data(), kBytes,
                resources.streams[lane]);
  }

  const std::size_t ready_index = lanes;
  memcpyAsync(context, resources.destinations[ready_index], source.data(),
              kBytes, resources.streams[ready_index]);
  for (std::size_t lane = 0; lane < lanes; ++lane) {
    CU_CHECK(cuStreamWriteValue32(
        reinterpret_cast<CUstream>(resources.streams[ready_index]),
        resources.gateDevice(lane), 1, CU_STREAM_WRITE_VALUE_DEFAULT));
  }
  cudaEvent_t ready_done = nullptr;
  CUDA_CHECK(cudaEventCreateWithFlags(&ready_done, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventRecord(ready_done, resources.streams[ready_index]));

  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  require(cudaEventQuery(ready_done) == cudaErrorNotReady,
          "fixed-lane cycle did not stall as expected");
  for (std::size_t lane = 0; lane < lanes; ++lane) {
    require(resources.gates[lane] == 0,
            "ready stream unexpectedly reached its gate write");
  }

  resources.releaseFromHost();
  for (cudaStream_t stream : resources.streams) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  for (void *destination : resources.destinations) {
    verify(destination, source);
  }
  CUDA_CHECK(cudaEventDestroy(ready_done));
  std::cout << "[PASS] fixed-lane dependency cycle reproduced for " << lanes
            << " lane(s) and recovered\n";
}

void testAdmissionWithRealCudaFallback(const std::vector<unsigned char> &source,
                                       int device) {
  AdmissionConfig config;
  config.device = device;
  config.staging_threads = 1;
  config.bundles = 1;
  config.pinned_slots = 2;
  config.chunk_bytes = kBytes;
  AdmissionContext context(config);
  TestResources resources(2, 1);

  CU_CHECK(cuStreamWaitValue32(reinterpret_cast<CUstream>(resources.streams[0]),
                               resources.gateDevice(0), 1,
                               CU_STREAM_WAIT_VALUE_GEQ));
  require(tryMemcpyAsync(context, resources.destinations[0], source.data(),
                         kBytes,
                         resources.streams[0]) == TransferStatus::Success,
          "idle admission bundle unexpectedly rejected a blocker");

  const auto rejected_begin = std::chrono::steady_clock::now();
  require(tryMemcpyAsync(context, resources.destinations[1], source.data(),
                         kBytes,
                         resources.streams[1]) == TransferStatus::WouldBlock,
          "saturated admission context did not return WouldBlock");
  const auto rejected_end = std::chrono::steady_clock::now();

  // This is the real fallback, not merely a gate write: CUDA handles an
  // ordinary pageable source on the still-unmodified ready stream.
  const auto fallback_begin = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaMemcpyAsync(resources.destinations[1], source.data(), kBytes,
                             cudaMemcpyHostToDevice, resources.streams[1]));
  const auto fallback_end = std::chrono::steady_clock::now();
  CU_CHECK(cuStreamWriteValue32(
      reinterpret_cast<CUstream>(resources.streams[1]), resources.gateDevice(0),
      1, CU_STREAM_WRITE_VALUE_DEFAULT));

  CUDA_CHECK(cudaStreamSynchronize(resources.streams[1]));
  CUDA_CHECK(cudaStreamSynchronize(resources.streams[0]));
  verify(resources.destinations[0], source);
  verify(resources.destinations[1], source);

  waitForBundleRelease(context, resources.destinations[1], source.data(),
                       kBytes, resources.streams[1]);
  CUDA_CHECK(cudaStreamSynchronize(resources.streams[1]));
  verify(resources.destinations[1], source);

  const double rejected_us =
      std::chrono::duration<double, std::micro>(rejected_end - rejected_begin)
          .count();
  const double fallback_us =
      std::chrono::duration<double, std::micro>(fallback_end - fallback_begin)
          .count();
  std::cout << "[PASS] real pageable CUDA fallback made progress after "
               "WouldBlock (reject="
            << rejected_us << " us, fallback API=" << fallback_us << " us)\n";
}

void testSameUserStreamAdmission(const std::vector<unsigned char> &source,
                                 int device) {
  AdmissionConfig config;
  config.device = device;
  config.staging_threads = 2;
  config.bundles = 2;
  config.pinned_slots = 2;
  config.chunk_bytes = kBytes;
  AdmissionContext context(config);
  TestResources resources(3, 1);
  cudaStream_t stream = resources.streams[0];

  CU_CHECK(cuStreamWaitValue32(reinterpret_cast<CUstream>(stream),
                               resources.gateDevice(0), 1,
                               CU_STREAM_WAIT_VALUE_GEQ));
  require(tryMemcpyAsync(context, resources.destinations[0], source.data(),
                         kBytes, stream) == TransferStatus::Success,
          "first same-stream submission failed");
  require(tryMemcpyAsync(context, resources.destinations[1], source.data(),
                         kBytes, stream) == TransferStatus::Success,
          "second same-stream submission failed despite an idle bundle");
  require(tryMemcpyAsync(context, resources.destinations[2], source.data(),
                         kBytes, stream) == TransferStatus::WouldBlock,
          "third same-stream submission did not observe bundle saturation");

  resources.releaseFromHost();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  verify(resources.destinations[0], source);
  verify(resources.destinations[1], source);

  waitForBundleRelease(context, resources.destinations[2], source.data(),
                       kBytes, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  verify(resources.destinations[2], source);
  std::cout << "[PASS] same user stream preserved order across two bundles; "
               "third call was rejected and retried\n";
}

void testConcurrentAdmission(const std::vector<unsigned char> &source,
                             int device) {
  constexpr std::size_t bundles = 4;
  constexpr std::size_t callers = 8;
  AdmissionConfig config;
  config.device = device;
  config.staging_threads = bundles;
  config.bundles = bundles;
  config.pinned_slots = 2;
  config.chunk_bytes = kBytes;
  AdmissionContext context(config);
  TestResources resources(callers, 1);

  for (cudaStream_t stream : resources.streams) {
    CU_CHECK(cuStreamWaitValue32(reinterpret_cast<CUstream>(stream),
                                 resources.gateDevice(0), 1,
                                 CU_STREAM_WAIT_VALUE_GEQ));
  }

  std::vector<TransferStatus> statuses(callers, TransferStatus::WouldBlock);
  std::vector<std::thread> threads;
  std::atomic<std::size_t> ready{0};
  std::atomic<bool> start{false};
  threads.reserve(callers);
  for (std::size_t index = 0; index < callers; ++index) {
    threads.emplace_back([&, index] {
      CUDA_CHECK(cudaSetDevice(device));
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      statuses[index] =
          tryMemcpyAsync(context, resources.destinations[index], source.data(),
                         kBytes, resources.streams[index]);
    });
  }
  while (ready.load(std::memory_order_acquire) != callers) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);
  for (auto &thread : threads) {
    thread.join();
  }

  std::size_t accepted = 0;
  for (TransferStatus status : statuses) {
    accepted += status == TransferStatus::Success ? 1 : 0;
  }
  require(accepted == bundles, "concurrent admission did not reserve exactly "
                               "the configured bundle count");

  resources.releaseFromHost();
  for (std::size_t index = 0; index < callers; ++index) {
    CUDA_CHECK(cudaStreamSynchronize(resources.streams[index]));
    if (statuses[index] == TransferStatus::Success) {
      verify(resources.destinations[index], source);
    }
  }
  std::cout << "[PASS] concurrent admission accepted exactly " << accepted
            << "/" << callers << " callers\n";
}

void testPreflightRejectionIsAtomic(const std::vector<unsigned char> &source,
                                    int device) {
  AdmissionConfig invalid;
  invalid.device = device;
  invalid.staging_threads = 0;
  requireThrows<std::invalid_argument>(
      [&] { AdmissionContext context(invalid); },
      "zero staging_threads was accepted");
  invalid = {};
  invalid.device = device;
  invalid.bundles = 0;
  requireThrows<std::invalid_argument>(
      [&] { AdmissionContext context(invalid); }, "zero bundles was accepted");
  invalid = {};
  invalid.device = device;
  invalid.pinned_slots = 0;
  requireThrows<std::invalid_argument>(
      [&] { AdmissionContext context(invalid); },
      "zero pinned_slots was accepted");
  invalid = {};
  invalid.device = device;
  invalid.chunk_bytes = 0;
  requireThrows<std::invalid_argument>(
      [&] { AdmissionContext context(invalid); },
      "zero chunk_bytes was accepted");

  AdmissionConfig config;
  config.device = device;
  config.staging_threads = 1;
  config.bundles = 1;
  config.pinned_slots = 2;
  config.chunk_bytes = 1;
  AdmissionContext context(config);
  TestResources resources(1, 1);

  requireThrows<std::invalid_argument>(
      [&] {
        tryMemcpyAsync(context, resources.destinations[0], nullptr, 1,
                       resources.streams[0]);
      },
      "null source was accepted");
  require(tryMemcpyAsync(context, nullptr, nullptr, 0, resources.streams[0]) ==
              TransferStatus::Success,
          "empty transfer was rejected");

  const std::size_t too_many_bytes =
      static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) *
          config.pinned_slots +
      1;
  requireThrows<std::overflow_error>(
      [&] {
        tryMemcpyAsync(context, reinterpret_cast<void *>(std::uintptr_t{1}),
                       reinterpret_cast<const void *>(std::uintptr_t{1}),
                       too_many_bytes, resources.streams[0]);
      },
      "generation overflow was not rejected before allocation");

  unsigned char byte = source[0];
  require(tryMemcpyAsync(context, resources.destinations[0], &byte, 1,
                         resources.streams[0]) == TransferStatus::Success,
          "preflight error leaked the only bundle");
  CUDA_CHECK(cudaStreamSynchronize(resources.streams[0]));
  unsigned char actual = 0;
  CUDA_CHECK(cudaMemcpy(&actual, resources.destinations[0], 1,
                        cudaMemcpyDeviceToHost));
  require(actual == byte, "post-rejection one-byte copy failed");
  std::cout << "[PASS] invalid/overflow/empty preflight paths are atomic and "
               "leave the bundle usable\n";
}

void testGraphCaptureRejection(const std::vector<unsigned char> &source,
                               int device) {
  AdmissionConfig config;
  config.device = device;
  config.staging_threads = 1;
  config.bundles = 1;
  config.pinned_slots = 2;
  config.chunk_bytes = kBytes;
  AdmissionContext context(config);
  TestResources resources(1, 1);

  CUDA_CHECK(cudaStreamBeginCapture(resources.streams[0],
                                    cudaStreamCaptureModeThreadLocal));
  requireThrows<std::runtime_error>(
      [&] {
        tryMemcpyAsync(context, resources.destinations[0], source.data(),
                       kBytes, resources.streams[0]);
      },
      "stream capture was not explicitly rejected");
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamEndCapture(resources.streams[0], &graph));
  CUDA_CHECK(cudaGraphDestroy(graph));

  require(tryMemcpyAsync(context, resources.destinations[0], source.data(),
                         kBytes,
                         resources.streams[0]) == TransferStatus::Success,
          "capture rejection leaked the only bundle");
  CUDA_CHECK(cudaStreamSynchronize(resources.streams[0]));
  verify(resources.destinations[0], source);
  std::cout << "[PASS] CUDA Graph capture is explicitly rejected without "
               "corrupting stream or bundle state\n";
}

void testFixedLaneGraphCaptureRejection(
    const std::vector<unsigned char> &source, int device) {
  TransferConfig config;
  config.device = device;
  config.staging_threads = 1;
  config.copy_lanes = 1;
  config.pinned_slots = 2;
  config.chunk_bytes = kBytes;
  TransferContext context(config);
  TestResources resources(1, 1);

  CUDA_CHECK(cudaStreamBeginCapture(resources.streams[0],
                                    cudaStreamCaptureModeThreadLocal));
  requireThrows<std::runtime_error>(
      [&] {
        memcpyAsync(context, resources.destinations[0], source.data(), kBytes,
                    resources.streams[0]);
      },
      "fixed-lane memcpyAsync did not reject stream capture");
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamEndCapture(resources.streams[0], &graph));
  CUDA_CHECK(cudaGraphDestroy(graph));

  memcpyAsync(context, resources.destinations[0], source.data(), kBytes,
              resources.streams[0]);
  CUDA_CHECK(cudaStreamSynchronize(resources.streams[0]));
  verify(resources.destinations[0], source);
  std::cout << "[PASS] fixed-lane stream capture rejection left context "
               "usable\n";
}

void testDestructorWaitsForInFlightWork(
    const std::vector<unsigned char> &source, int device) {
  AdmissionConfig config;
  config.device = device;
  config.staging_threads = 1;
  config.bundles = 1;
  config.pinned_slots = 2;
  config.chunk_bytes = kBytes;
  TestResources resources(1, 1);
  auto context = std::make_unique<AdmissionContext>(config);

  CU_CHECK(cuStreamWaitValue32(reinterpret_cast<CUstream>(resources.streams[0]),
                               resources.gateDevice(0), 1,
                               CU_STREAM_WAIT_VALUE_GEQ));
  require(tryMemcpyAsync(*context, resources.destinations[0], source.data(),
                         kBytes,
                         resources.streams[0]) == TransferStatus::Success,
          "destructor test could not admit work");

  std::thread releaser([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    resources.releaseFromHost();
  });
  const auto begin = std::chrono::steady_clock::now();
  context.reset();
  const auto end = std::chrono::steady_clock::now();
  releaser.join();

  CUDA_CHECK(cudaStreamSynchronize(resources.streams[0]));
  verify(resources.destinations[0], source);
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(end - begin).count();
  require(elapsed_ms >= 20.0, "context destructor returned before deliberately "
                              "blocked work was released");
  std::cout << "[PASS] context destructor waited " << elapsed_ms
            << " ms for in-flight work\n";
}

void testAdmissionOnEveryDevice(const std::vector<unsigned char> &source) {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  int original_device = 0;
  CUDA_CHECK(cudaGetDevice(&original_device));

  for (int device = 0; device < device_count; ++device) {
    CUDA_CHECK(cudaSetDevice(device));
    CU_CHECK(cuInit(0));
    cudaStream_t stream = nullptr;
    void *destination = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMalloc(&destination, kBytes));
    {
      AdmissionConfig config;
      config.device = device;
      config.staging_threads = 1;
      config.bundles = 1;
      config.pinned_slots = 2;
      config.chunk_bytes = kBytes;
      AdmissionContext context(config);
      require(tryMemcpyAsync(context, destination, source.data(), kBytes,
                             stream) == TransferStatus::Success,
              "per-device admission smoke test was rejected");
      CUDA_CHECK(cudaStreamSynchronize(stream));
      verify(destination, source);
    }
    CUDA_CHECK(cudaFree(destination));
    CUDA_CHECK(cudaStreamDestroy(stream));
  }
  CUDA_CHECK(cudaSetDevice(original_device));
  std::cout << "[PASS] admission H2D smoke test passed on all " << device_count
            << " visible device(s)\n";
}

int parseDevice(int argc, char **argv) {
  int device = 0;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--device" && index + 1 < argc) {
      device = std::stoi(argv[++index]);
    } else {
      throw std::invalid_argument(
          "usage: transfer_research_tests [--device N]");
    }
  }
  return device;
}

} // namespace
} // namespace transfer_lab

int main(int argc, char **argv) {
  using namespace transfer_lab;
  try {
    const int device = parseDevice(argc, argv);
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    require(device >= 0 && device < device_count,
            "requested CUDA device is out of range");
    CUDA_CHECK(cudaSetDevice(device));

    std::vector<unsigned char> source(kBytes);
    for (std::size_t i = 0; i < source.size(); ++i) {
      source[i] = static_cast<unsigned char>((i * 131u + 17u) & 0xffu);
    }

    reportDeviceCapabilities();
    testPerThreadDefaultStreamIdentity(device);
    testPerThreadDefaultStreamsUseDistinctBindings(source, device);
    for (std::size_t lanes = 1; lanes <= 4; ++lanes) {
      testFixedLaneDependencyCycle(source, device, lanes);
    }
    testAdmissionWithRealCudaFallback(source, device);
    testSameUserStreamAdmission(source, device);
    testConcurrentAdmission(source, device);
    testPreflightRejectionIsAtomic(source, device);
    testGraphCaptureRejection(source, device);
    testFixedLaneGraphCaptureRejection(source, device);
    testDestructorWaitsForInFlightWork(source, device);
    testAdmissionOnEveryDevice(source);
    std::cout << "All automated research tests passed.\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "[FAIL] " << error.what() << "\n";
    return EXIT_FAILURE;
  }
}
