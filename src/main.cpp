#include "admission_context.hpp"
#include "blocking_baseline.hpp"
#include "transfer_context.hpp"

#include "internal/cuda_check.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace transfer_lab {
namespace {

struct Options {
  int device = 0;
  std::size_t bytes = 256u << 20;
  std::size_t baseline_workers = 2;
  std::size_t baseline_slots = 4;
  std::size_t baseline_chunk_bytes = 2u << 20;
  std::size_t fixed_staging_threads = 2;
  std::size_t fixed_lanes = 2;
  std::size_t fixed_slots_per_lane = 4;
  std::size_t fixed_chunk_bytes = 2u << 20;
  std::size_t admission_staging_threads = 2;
  std::size_t admission_bundles = 2;
  std::size_t admission_slots_per_bundle = 4;
  std::size_t admission_chunk_bytes = 2u << 20;
  std::size_t batch_jobs = 0;
  int warmup = 1;
  int iterations = 5;
  bool self_tests = true;
  std::string backend = "all";
};

struct Samples {
  std::vector<double> api_return_ms;
  std::vector<double> completion_ms;
};

std::size_t parseUnsigned(const char *value, const char *name) {
  char *end = nullptr;
  const auto parsed = std::strtoull(value, &end, 10);
  if (!end || *end != '\0') {
    throw std::invalid_argument(std::string("invalid value for ") + name +
                                ": " + value);
  }
  return static_cast<std::size_t>(parsed);
}

Options parseOptions(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    auto requireValue = [&]() -> const char * {
      if (++i >= argc) {
        throw std::invalid_argument("missing value after " + std::string(arg));
      }
      return argv[i];
    };

    if (arg == "--device") {
      options.device =
          static_cast<int>(parseUnsigned(requireValue(), "--device"));
    } else if (arg == "--bytes-mib") {
      options.bytes = parseUnsigned(requireValue(), "--bytes-mib") << 20;
    } else if (arg == "--baseline-workers") {
      options.baseline_workers =
          parseUnsigned(requireValue(), "--baseline-workers");
    } else if (arg == "--baseline-slots") {
      options.baseline_slots =
          parseUnsigned(requireValue(), "--baseline-slots");
    } else if (arg == "--baseline-chunk-mib") {
      options.baseline_chunk_bytes =
          parseUnsigned(requireValue(), "--baseline-chunk-mib") << 20;
    } else if (arg == "--fixed-staging-threads") {
      options.fixed_staging_threads =
          parseUnsigned(requireValue(), "--fixed-staging-threads");
    } else if (arg == "--fixed-lanes") {
      options.fixed_lanes = parseUnsigned(requireValue(), "--fixed-lanes");
    } else if (arg == "--fixed-slots-per-lane") {
      options.fixed_slots_per_lane =
          parseUnsigned(requireValue(), "--fixed-slots-per-lane");
    } else if (arg == "--fixed-chunk-mib") {
      options.fixed_chunk_bytes =
          parseUnsigned(requireValue(), "--fixed-chunk-mib") << 20;
    } else if (arg == "--admission-staging-threads") {
      options.admission_staging_threads =
          parseUnsigned(requireValue(), "--admission-staging-threads");
    } else if (arg == "--admission-bundles") {
      options.admission_bundles =
          parseUnsigned(requireValue(), "--admission-bundles");
    } else if (arg == "--admission-slots-per-bundle") {
      options.admission_slots_per_bundle =
          parseUnsigned(requireValue(), "--admission-slots-per-bundle");
    } else if (arg == "--admission-chunk-mib") {
      options.admission_chunk_bytes =
          parseUnsigned(requireValue(), "--admission-chunk-mib") << 20;
    } else if (arg == "--batch-jobs") {
      options.batch_jobs = parseUnsigned(requireValue(), "--batch-jobs");
    } else if (arg == "--warmup") {
      options.warmup =
          static_cast<int>(parseUnsigned(requireValue(), "--warmup"));
    } else if (arg == "--iterations") {
      options.iterations =
          static_cast<int>(parseUnsigned(requireValue(), "--iterations"));
    } else if (arg == "--backend") {
      options.backend = requireValue();
    } else if (arg == "--skip-self-tests") {
      options.self_tests = false;
    } else if (arg == "--help" || arg == "-h") {
      std::cout
          << "Usage: transfer_bench [options]\n"
          << "  --device N                 CUDA device (default 0)\n"
          << "  --bytes-mib N              transfer size (default 256)\n"
          << "  --baseline-workers N       baseline CPU/stream workers "
             "(default 2)\n"
          << "  --baseline-slots N         pinned slots per baseline worker "
             "(default 4)\n"
          << "  --baseline-chunk-mib N     baseline chunk size (default 2)\n"
          << "  --fixed-staging-threads N  fixed-lane CPU staging threads "
             "(default 2)\n"
          << "  --fixed-lanes N            fixed copy lanes (default 2)\n"
          << "  --fixed-slots-per-lane N   pinned slots per fixed Lane "
             "(default 4)\n"
          << "  --fixed-chunk-mib N        fixed-lane chunk size (default 2)\n"
          << "  --admission-staging-threads N admission CPU staging threads "
             "(default 2)\n"
          << "  --admission-bundles N      admission bundles (default 2)\n"
          << "  --admission-slots-per-bundle N pinned slots per bundle "
             "(default 4)\n"
          << "  --admission-chunk-mib N    admission chunk size (default 2)\n"
          << "  --batch-jobs N             concurrent user streams (default 0: "
             "disabled)\n"
          << "  --warmup N                 warmup iterations (default 1)\n"
          << "  --iterations N             measured iterations (default 5)\n"
          << "  --backend all|baseline|fixed-lane|admission backend selection\n"
          << "  --skip-self-tests          run timed benchmarks only\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown option: " + std::string(arg));
    }
  }

  if (options.backend != "all" && options.backend != "baseline" &&
      options.backend != "fixed-lane" && options.backend != "admission") {
    throw std::invalid_argument(
        "--backend must be all, baseline, fixed-lane, or admission");
  }
  if (options.bytes == 0 || options.baseline_workers == 0 ||
      options.baseline_slots == 0 || options.baseline_chunk_bytes == 0 ||
      options.fixed_staging_threads == 0 || options.fixed_lanes == 0 ||
      options.fixed_slots_per_lane == 0 || options.fixed_chunk_bytes == 0 ||
      options.admission_staging_threads == 0 ||
      options.admission_bundles == 0 ||
      options.admission_slots_per_bundle == 0 ||
      options.admission_chunk_bytes == 0 ||
      options.iterations <= 0) {
    throw std::invalid_argument(
        "sizes, counts, and iterations must be positive");
  }
  return options;
}

unsigned char expectedByte(std::size_t index, unsigned int seed = 0) {
  return static_cast<unsigned char>((index * 131u + 17u + seed * 73u) & 0xffu);
}

double milliseconds(std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  if (values.size() % 2 != 0) {
    return values[middle];
  }
  return (values[middle - 1] + values[middle]) / 2.0;
}

void verify(void *device_dst, std::size_t bytes, cudaStream_t user_stream,
            unsigned int seed = 0) {
  // Validation is outside the timed region. D2H readback keeps the project
  // free of CUDA kernels and nvcc.
  std::vector<unsigned char> host_copy(bytes);
  CUDA_CHECK(cudaMemcpyAsync(host_copy.data(), device_dst, bytes,
                             cudaMemcpyDeviceToHost, user_stream));
  CUDA_CHECK(cudaStreamSynchronize(user_stream));

  for (std::size_t i = 0; i < bytes; ++i) {
    if (host_copy[i] != expectedByte(i, seed)) {
      throw std::runtime_error("verification failed at byte " +
                               std::to_string(i));
    }
  }
}

struct UpstreamMutation {
  unsigned char *src = nullptr;
  unsigned char value = 0;
};

void mutateSourceAfterDelay(void *opaque) {
  auto &mutation = *static_cast<UpstreamMutation *>(opaque);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  mutation.src[0] = mutation.value;
}

constexpr char kNoopPtx[] = R"ptx(
.version 7.0
.target sm_70
.address_size 64

.visible .entry transfer_lab_noop()
{
    ret;
}
)ptx";

void printResults(const Samples &samples, std::size_t bytes) {
  const double api_return_average =
      std::accumulate(samples.api_return_ms.begin(),
                      samples.api_return_ms.end(), 0.0) /
      static_cast<double>(samples.api_return_ms.size());
  const double completion_median = median(samples.completion_ms);
  const double completion_best = *std::min_element(
      samples.completion_ms.begin(), samples.completion_ms.end());
  const double bandwidth_best =
      static_cast<double>(bytes) / completion_best / 1.0e6;
  const double bandwidth_median =
      static_cast<double>(bytes) / completion_median / 1.0e6;

  std::cout << std::fixed << std::setprecision(3)
            << "  API return avg. : " << api_return_average << " ms\n"
            << "  completion med. : " << completion_median << " ms\n"
            << "  completion best : " << completion_best << " ms\n"
            << "  bandwidth best  : " << bandwidth_best << " GB/s\n"
            << "  bandwidth med.  : " << bandwidth_median << " GB/s\n"
            << "  verification    : PASS\n";
}

void benchmarkBaseline(BlockingBaseline &baseline, const Options &options,
                       void *host_src, void *device_dst,
                       cudaStream_t user_stream) {
  std::cout << "\n[BlockingBaseline::copyH2D — blocking]\n";

  if (options.self_tests) {
    const std::size_t self_test_bytes =
        std::min(options.bytes, std::size_t{8} << 20);
    auto *source_bytes = static_cast<unsigned char *>(host_src);
    const unsigned char original_first = source_bytes[0];
    const unsigned char mutated_first =
        static_cast<unsigned char>(original_first ^ 0xffu);
    UpstreamMutation mutation{source_bytes, mutated_first};
    CUDA_CHECK(
        cudaLaunchHostFunc(user_stream, &mutateSourceAfterDelay, &mutation));
    baseline.copyH2D(device_dst, host_src, self_test_bytes, user_stream);
    unsigned char actual_first = 0;
    CUDA_CHECK(
        cudaMemcpy(&actual_first, device_dst, 1, cudaMemcpyDeviceToHost));
    if (actual_first != mutated_first) {
      throw std::runtime_error(
          "baseline upstream verification failed: CPU staging read stale "
          "src");
    }
    source_bytes[0] = original_first;
    baseline.copyH2D(device_dst, host_src, self_test_bytes, user_stream);
    verify(device_dst, self_test_bytes, user_stream);
    std::cout << "  upstream-mutation path: PASS\n";
  }

  for (int i = 0; i < options.warmup; ++i) {
    baseline.copyH2D(device_dst, host_src, options.bytes, user_stream);
  }

  Samples samples;
  samples.api_return_ms.reserve(options.iterations);
  samples.completion_ms.reserve(options.iterations);
  for (int i = 0; i < options.iterations; ++i) {
    CUDA_CHECK(cudaStreamSynchronize(user_stream));
    const auto begin = std::chrono::steady_clock::now();
    baseline.copyH2D(device_dst, host_src, options.bytes, user_stream);
    const auto returned = std::chrono::steady_clock::now();

    const double elapsed = milliseconds(begin, returned);
    samples.api_return_ms.push_back(elapsed);
    samples.completion_ms.push_back(
        elapsed); // blocking API: return is completion
  }

  verify(device_dst, options.bytes, user_stream);
  printResults(samples, options.bytes);
}

TransferStatus submitAdmission(AdmissionContext &context, void *dst,
                               const void *src, std::size_t bytes,
                               cudaStream_t stream) {
  return tryMemcpyAsync(context, dst, src, bytes, stream);
}

void benchmarkAdmission(AdmissionContext &context, const Options &options,
                        const void *host_src, void *device_dst,
                        cudaStream_t user_stream) {
  std::cout << "\n[tryMemcpyAsync(context, ...) — explicit admission]\n";

  auto submitUntilAccepted = [&] {
    while (submitAdmission(context, device_dst, host_src, options.bytes,
                           user_stream) == TransferStatus::WouldBlock) {
      std::this_thread::yield();
    }
  };

  for (int i = 0; i < options.warmup; ++i) {
    submitUntilAccepted();
    CUDA_CHECK(cudaStreamSynchronize(user_stream));
  }

  Samples samples;
  samples.api_return_ms.reserve(options.iterations);
  samples.completion_ms.reserve(options.iterations);
  for (int i = 0; i < options.iterations; ++i) {
    CUDA_CHECK(cudaStreamSynchronize(user_stream));

    TransferStatus status = TransferStatus::WouldBlock;
    std::chrono::steady_clock::time_point begin;
    std::chrono::steady_clock::time_point returned;
    while (status == TransferStatus::WouldBlock) {
      begin = std::chrono::steady_clock::now();
      status = submitAdmission(context, device_dst, host_src, options.bytes,
                               user_stream);
      returned = std::chrono::steady_clock::now();
      if (status == TransferStatus::WouldBlock) {
        std::this_thread::yield();
      }
    }

    CUDA_CHECK(cudaStreamSynchronize(user_stream));
    const auto completed = std::chrono::steady_clock::now();
    samples.api_return_ms.push_back(milliseconds(begin, returned));
    samples.completion_ms.push_back(milliseconds(begin, completed));
  }

  verify(device_dst, options.bytes, user_stream);
  printResults(samples, options.bytes);
  std::cout << "  saturation behavior: see transfer_research_tests "
               "(WouldBlock leaves the stream unchanged)\n";
}

void benchmarkAsync(TransferContext &context, const Options &options,
                    void *host_src, void *device_dst,
                    cudaStream_t user_stream) {
  std::cout << "\n[memcpyAsync(context, ...) — asynchronous free function]\n";

  if (options.self_tests) {
    // Correctness checks use a bounded transfer size. Scaling the queued-submit
    // test with the benchmark size can fill the driver's finite command queue
    // while the stream is deliberately gated, turning a smoke test into a
    // driver-backpressure experiment.
    const std::size_t self_test_bytes =
        std::min(options.bytes, std::size_t{8} << 20);

    // A queued job must never wait in the calling thread for the preceding
    // transfer. The mapped gate holds the first upstream indefinitely until
    // all three calls return; the old job_cv_ implementation would deadlock.
    void *submit_gate_allocation = nullptr;
    CUDA_CHECK(cudaHostAlloc(&submit_gate_allocation, sizeof(std::uint32_t),
                             cudaHostAllocMapped));
    auto *submit_gate =
        static_cast<volatile std::uint32_t *>(submit_gate_allocation);
    *submit_gate = 0;
    void *submit_gate_device_pointer = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&submit_gate_device_pointer,
                                        submit_gate_allocation, 0));
    CU_CHECK(cuStreamWaitValue32(
        reinterpret_cast<CUstream>(user_stream),
        reinterpret_cast<CUdeviceptr>(submit_gate_device_pointer), 1,
        CU_STREAM_WAIT_VALUE_GEQ));
    const auto batch_submit_begin = std::chrono::steady_clock::now();
    for (int i = 0; i < 3; ++i) {
      memcpyAsync(context, device_dst, host_src, self_test_bytes, user_stream);
    }
    const auto batch_submit_end = std::chrono::steady_clock::now();
    const double batch_submit_ms =
        milliseconds(batch_submit_begin, batch_submit_end);
    if (batch_submit_ms >= 100.0) {
      throw std::runtime_error("queued-submit verification failed: memcpyAsync "
                               "waited for an earlier job");
    }
    std::atomic_thread_fence(std::memory_order_release);
    *submit_gate = 1;
    CUDA_CHECK(cudaStreamSynchronize(user_stream));
    verify(device_dst, self_test_bytes, user_stream);
    CUDA_CHECK(cudaFreeHost(submit_gate_allocation));
    std::cout << "  queued-submit path: PASS (3 calls returned in "
              << std::fixed << std::setprecision(3) << batch_submit_ms
              << " ms)\n";

    // With at least two lanes, an unrelated ready stream must finish while a
    // different lane is stalled on a long upstream dependency.
    if (options.fixed_lanes >= 2) {
      const std::size_t isolation_bytes = self_test_bytes;
      void *delayed_dst = nullptr;
      void *ready_dst = nullptr;
      cudaStream_t delayed_stream = nullptr;
      cudaStream_t ready_stream = nullptr;
      cudaEvent_t delayed_done = nullptr;
      void *isolation_gate_allocation = nullptr;
      CUDA_CHECK(cudaMalloc(&delayed_dst, isolation_bytes));
      CUDA_CHECK(cudaMalloc(&ready_dst, isolation_bytes));
      CUDA_CHECK(
          cudaStreamCreateWithFlags(&delayed_stream, cudaStreamNonBlocking));
      CUDA_CHECK(
          cudaStreamCreateWithFlags(&ready_stream, cudaStreamNonBlocking));
      CUDA_CHECK(
          cudaEventCreateWithFlags(&delayed_done, cudaEventDisableTiming));
      CUDA_CHECK(cudaHostAlloc(&isolation_gate_allocation,
                               sizeof(std::uint32_t), cudaHostAllocMapped));
      auto *isolation_gate =
          static_cast<volatile std::uint32_t *>(isolation_gate_allocation);
      *isolation_gate = 0;
      void *isolation_gate_device_pointer = nullptr;
      CUDA_CHECK(cudaHostGetDevicePointer(&isolation_gate_device_pointer,
                                          isolation_gate_allocation, 0));

      CU_CHECK(cuStreamWaitValue32(
          reinterpret_cast<CUstream>(delayed_stream),
          reinterpret_cast<CUdeviceptr>(isolation_gate_device_pointer), 1,
          CU_STREAM_WAIT_VALUE_GEQ));
      memcpyAsync(context, delayed_dst, host_src, isolation_bytes,
                  delayed_stream);
      CUDA_CHECK(cudaEventRecord(delayed_done, delayed_stream));
      memcpyAsync(context, ready_dst, host_src, isolation_bytes, ready_stream);

      CUDA_CHECK(cudaStreamSynchronize(ready_stream));
      const cudaError_t delayed_status = cudaEventQuery(delayed_done);
      if (delayed_status != cudaErrorNotReady) {
        if (delayed_status != cudaSuccess) {
          CUDA_CHECK(delayed_status);
        }
        throw std::runtime_error("lane-isolation verification failed: ready "
                                 "job did not bypass delayed lane");
      }

      std::atomic_thread_fence(std::memory_order_release);
      *isolation_gate = 1;
      CUDA_CHECK(cudaStreamSynchronize(delayed_stream));
      verify(delayed_dst, isolation_bytes, delayed_stream);
      verify(ready_dst, isolation_bytes, ready_stream);
      CUDA_CHECK(cudaEventDestroy(delayed_done));
      CUDA_CHECK(cudaFreeHost(isolation_gate_allocation));
      CUDA_CHECK(cudaStreamDestroy(delayed_stream));
      CUDA_CHECK(cudaStreamDestroy(ready_stream));
      CUDA_CHECK(cudaFree(delayed_dst));
      CUDA_CHECK(cudaFree(ready_dst));
      std::cout << "  lane-isolation path: PASS\n";
    }

    // Concurrent host callers use distinct source patterns and destinations.
    // Completion and lifetime are expressed only by each user stream; callers
    // do not need to retain a separate transfer object.
    {
      constexpr std::size_t concurrent_jobs = 4;
      const std::size_t pattern_bytes =
          std::min(options.bytes, (std::size_t{3} << 20) + 123);
      std::vector<std::vector<unsigned char>> sources(
          concurrent_jobs, std::vector<unsigned char>(pattern_bytes));
      std::vector<void *> destinations(concurrent_jobs, nullptr);
      std::vector<cudaStream_t> streams(concurrent_jobs, nullptr);
      std::vector<std::exception_ptr> errors(concurrent_jobs);

      for (std::size_t job_index = 0; job_index < concurrent_jobs;
           ++job_index) {
        const unsigned int seed = static_cast<unsigned int>(job_index + 1);
        for (std::size_t byte_index = 0; byte_index < pattern_bytes;
             ++byte_index) {
          sources[job_index][byte_index] = expectedByte(byte_index, seed);
        }
        CUDA_CHECK(cudaMalloc(&destinations[job_index], pattern_bytes));
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[job_index],
                                             cudaStreamNonBlocking));
      }

      std::atomic<std::size_t> callers_ready{0};
      std::atomic<bool> start_callers{false};
      std::vector<std::thread> callers;
      callers.reserve(concurrent_jobs);
      for (std::size_t job_index = 0; job_index < concurrent_jobs;
           ++job_index) {
        callers.emplace_back([&, job_index] {
          callers_ready.fetch_add(1, std::memory_order_release);
          while (!start_callers.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }
          try {
            memcpyAsync(context, destinations[job_index],
                        sources[job_index].data(), pattern_bytes,
                        streams[job_index]);
          } catch (...) {
            errors[job_index] = std::current_exception();
          }
        });
      }
      while (callers_ready.load(std::memory_order_acquire) != concurrent_jobs) {
        std::this_thread::yield();
      }
      start_callers.store(true, std::memory_order_release);
      for (auto &caller : callers) {
        caller.join();
      }

      for (const auto &error : errors) {
        if (error) {
          std::rethrow_exception(error);
        }
      }
      for (std::size_t job_index = 0; job_index < concurrent_jobs;
           ++job_index) {
        CUDA_CHECK(cudaStreamSynchronize(streams[job_index]));
        verify(destinations[job_index], pattern_bytes, streams[job_index],
               static_cast<unsigned int>(job_index + 1));
        CUDA_CHECK(cudaStreamDestroy(streams[job_index]));
        CUDA_CHECK(cudaFree(destinations[job_index]));
      }
      std::cout << "  concurrent-pattern path: PASS\n";
    }

    // The upstream callback changes src after a delay. Staging must not capture
    // the old byte, and a downstream D2H is submitted immediately without a
    // host wait. One test therefore covers both sides of stream ordering.
    auto *source_bytes = static_cast<unsigned char *>(host_src);
    const unsigned char original_first = source_bytes[0];
    const unsigned char mutated_first =
        static_cast<unsigned char>(original_first ^ 0xffu);
    UpstreamMutation mutation{source_bytes, mutated_first};
    unsigned char *downstream_byte = nullptr;
    CUDA_CHECK(cudaMallocHost(&downstream_byte, 1));
    CUDA_CHECK(
        cudaLaunchHostFunc(user_stream, &mutateSourceAfterDelay, &mutation));
    memcpyAsync(context, device_dst, host_src, self_test_bytes, user_stream);
    CUDA_CHECK(cudaMemcpyAsync(downstream_byte, device_dst, 1,
                               cudaMemcpyDeviceToHost, user_stream));
    CUDA_CHECK(cudaStreamSynchronize(user_stream));
    if (*downstream_byte != mutated_first) {
      throw std::runtime_error(
          "stream-order verification failed: downstream observed stale src");
    }
    CUDA_CHECK(cudaFreeHost(downstream_byte));
    source_bytes[0] = original_first;
    std::cout << "  stream-order path: PASS\n";

    // Load and launch a previously unseen module only after memcpyAsync has
    // installed the user-stream gate. The transfer must be able to complete
    // without any staging thread making a later CUDA call.
    memcpyAsync(context, device_dst, host_src, self_test_bytes, user_stream);
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    CU_CHECK(cuModuleLoadData(&module, kNoopPtx));
    CU_CHECK(cuModuleGetFunction(&function, module, "transfer_lab_noop"));
    CU_CHECK(cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0,
                            reinterpret_cast<CUstream>(user_stream), nullptr,
                            nullptr));
    CUDA_CHECK(cudaStreamSynchronize(user_stream));
    CU_CHECK(cuModuleUnload(module));
    verify(device_dst, self_test_bytes, user_stream);
    std::cout << "  lazy-load path   : PASS\n";
  }

  for (int i = 0; i < options.warmup; ++i) {
    memcpyAsync(context, device_dst, host_src, options.bytes, user_stream);
    CUDA_CHECK(cudaStreamSynchronize(user_stream));
  }

  Samples samples;
  samples.api_return_ms.reserve(options.iterations);
  samples.completion_ms.reserve(options.iterations);
  for (int i = 0; i < options.iterations; ++i) {
    CUDA_CHECK(cudaStreamSynchronize(user_stream));
    const auto begin = std::chrono::steady_clock::now();
    memcpyAsync(context, device_dst, host_src, options.bytes, user_stream);
    const auto returned = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamSynchronize(user_stream));
    const auto completed = std::chrono::steady_clock::now();

    samples.api_return_ms.push_back(milliseconds(begin, returned));
    samples.completion_ms.push_back(milliseconds(begin, completed));
  }

  verify(device_dst, options.bytes, user_stream);
  printResults(samples, options.bytes);
}

void benchmarkAsyncBatch(TransferContext &context, const Options &options,
                         const void *host_src) {
  if (options.batch_jobs == 0) {
    return;
  }

  std::cout << "\n[memcpyAsync concurrent batch — " << options.batch_jobs
            << " user streams]\n";

  std::vector<cudaStream_t> streams(options.batch_jobs, nullptr);
  std::vector<void *> destinations(options.batch_jobs, nullptr);
  for (std::size_t i = 0; i < options.batch_jobs; ++i) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
    CUDA_CHECK(cudaMalloc(&destinations[i], options.bytes));
  }

  auto submitBatch = [&] {
    for (std::size_t i = 0; i < options.batch_jobs; ++i) {
      memcpyAsync(context, destinations[i], host_src, options.bytes,
                  streams[i]);
    }
  };

  for (int iteration = 0; iteration < options.warmup; ++iteration) {
    submitBatch();
    for (cudaStream_t stream : streams) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  }

  Samples samples;
  samples.api_return_ms.reserve(options.iterations);
  samples.completion_ms.reserve(options.iterations);
  for (int iteration = 0; iteration < options.iterations; ++iteration) {
    for (cudaStream_t stream : streams) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const auto begin = std::chrono::steady_clock::now();
    submitBatch();
    const auto returned = std::chrono::steady_clock::now();
    for (cudaStream_t stream : streams) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    const auto completed = std::chrono::steady_clock::now();

    samples.api_return_ms.push_back(milliseconds(begin, returned));
    samples.completion_ms.push_back(milliseconds(begin, completed));
  }

  for (std::size_t i = 0; i < options.batch_jobs; ++i) {
    verify(destinations[i], options.bytes, streams[i]);
  }

  std::cout << "  API metric covers the whole batch; bandwidth is aggregate.\n";
  printResults(samples, options.bytes * options.batch_jobs);

  for (std::size_t i = 0; i < options.batch_jobs; ++i) {
    CUDA_CHECK(cudaStreamDestroy(streams[i]));
    CUDA_CHECK(cudaFree(destinations[i]));
  }
}

} // namespace
} // namespace transfer_lab

int main(int argc, char **argv) {
  using namespace transfer_lab;
  try {
    const Options options = parseOptions(argc, argv);
    CUDA_CHECK(cudaSetDevice(options.device));
    BlockingBaselineConfig baseline_config;
    baseline_config.device = options.device;
    baseline_config.worker_threads = options.baseline_workers;
    baseline_config.slots_per_worker = options.baseline_slots;
    baseline_config.chunk_bytes = options.baseline_chunk_bytes;

    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, options.device));
    std::cout << "Direction          : pageable host -> device only\n"
              << "Device             : " << properties.name << "\n"
              << "Transfer bytes     : " << (options.bytes >> 20) << " MiB\n"
              << "Baseline workers   : " << baseline_config.worker_threads
              << "\n"
              << "Baseline slots     : " << baseline_config.slots_per_worker
              << " per worker\n"
              << "Baseline chunk     : " << (baseline_config.chunk_bytes >> 10)
              << " KiB\n"
              << "Baseline pinned    : "
              << ((baseline_config.worker_threads *
                   baseline_config.slots_per_worker *
                   baseline_config.chunk_bytes) >>
                  20)
              << " MiB\n"
              << "Fixed staging thr. : " << options.fixed_staging_threads
              << "\n"
              << "Fixed lanes        : " << options.fixed_lanes << "\n"
              << "Fixed slots        : " << options.fixed_slots_per_lane
              << " per Lane\n"
              << "Fixed chunk        : " << (options.fixed_chunk_bytes >> 20)
              << " MiB\n"
              << "Fixed pinned       : "
              << ((options.fixed_lanes * options.fixed_slots_per_lane *
                   options.fixed_chunk_bytes) >>
                  20)
              << " MiB\n"
              << "Admission stage thr: " << options.admission_staging_threads
              << "\n"
              << "Admission bundles  : " << options.admission_bundles << "\n"
              << "Admission slots    : "
              << options.admission_slots_per_bundle << " per bundle\n"
              << "Admission chunk    : "
              << (options.admission_chunk_bytes >> 20) << " MiB\n"
              << "Admission pinned   : "
              << ((options.admission_bundles *
                   options.admission_slots_per_bundle *
                   options.admission_chunk_bytes) >>
                  20)
              << " MiB\n";

    std::vector<unsigned char> host_source(options.bytes);
    for (std::size_t i = 0; i < host_source.size(); ++i) {
      host_source[i] = expectedByte(i);
    }

    void *device_destination = nullptr;
    CUDA_CHECK(cudaMalloc(&device_destination, options.bytes));
    cudaStream_t user_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&user_stream, cudaStreamNonBlocking));

    if (options.backend == "all" || options.backend == "baseline") {
      BlockingBaseline baseline(baseline_config);
      benchmarkBaseline(baseline, options, host_source.data(),
                        device_destination, user_stream);
    }

    if (options.backend == "all" || options.backend == "fixed-lane") {
      TransferConfig config;
      config.device = options.device;
      config.staging_threads = options.fixed_staging_threads;
      config.copy_lanes = options.fixed_lanes;
      config.pinned_slots = options.fixed_slots_per_lane;
      config.chunk_bytes = options.fixed_chunk_bytes;
      TransferContext context(config);
      benchmarkAsync(context, options, host_source.data(), device_destination,
                     user_stream);
      benchmarkAsyncBatch(context, options, host_source.data());
    }

    if (options.backend == "all" || options.backend == "admission") {
      AdmissionConfig config;
      config.device = options.device;
      config.staging_threads = options.admission_staging_threads;
      config.bundles = options.admission_bundles;
      config.pinned_slots = options.admission_slots_per_bundle;
      config.chunk_bytes = options.admission_chunk_bytes;
      AdmissionContext context(config);
      benchmarkAdmission(context, options, host_source.data(),
                         device_destination, user_stream);
    }

    CUDA_CHECK(cudaStreamDestroy(user_stream));
    CUDA_CHECK(cudaFree(device_destination));
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
