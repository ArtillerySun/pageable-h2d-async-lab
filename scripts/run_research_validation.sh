#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${BUILD_DIR:-${project_dir}/build}"
runs="${RUNS:-5}"
device="${DEVICE:-0}"
timeout_seconds="${TIMEOUT_SECONDS:-45}"
run_bench="${RUN_BENCH:-1}"

if ! [[ "${runs}" =~ ^[1-9][0-9]*$ ]]; then
    echo "RUNS must be a positive integer" >&2
    exit 2
fi

cmake -S "${project_dir}" -B "${build_dir}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${build_dir}" -j"${BUILD_JOBS:-4}"

for ((run = 1; run <= runs; ++run)); do
    echo "=== research validation ${run}/${runs} ==="
    timeout "${timeout_seconds}s" "${build_dir}/transfer_research_tests" --device "${device}"
done

if [[ "${run_bench}" == "1" ]]; then
    echo "=== benchmark self-check ==="
    timeout "${timeout_seconds}s" "${build_dir}/transfer_bench" \
        --device "${device}" \
        --backend all \
        --bytes-mib "${BENCH_MIB:-64}" \
        --warmup 1 \
        --iterations 2
fi

echo "All requested validation runs passed."
