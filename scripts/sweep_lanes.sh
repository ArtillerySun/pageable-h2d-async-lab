#!/usr/bin/env bash

set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${MODE:-local}"
runs="${RUNS:-3}"
device="${DEVICE:-0}"
bytes_mib="${BYTES_MIB:-64}"
pool_threads="${POOL_THREADS:-2}"
pool_slots="${POOL_SLOTS:-4}"
pool_chunk_mib="${POOL_CHUNK_MIB:-2}"
batch_jobs="${BATCH_JOBS:-4}"
warmup="${WARMUP:-3}"
iterations="${ITERATIONS:-10}"

build="${BUILD:-1}"
for lanes in 1 2 3 4; do
    echo
    echo "######## copy lanes: ${lanes} ########"
    MODE="${mode}" RUNS="${runs}" DEVICE="${device}" BUILD="${build}" \
        "${project_dir}/scripts/run_repro.sh" \
        --backend pool \
        --bytes-mib "${bytes_mib}" \
        --pool-threads "${pool_threads}" \
        --pool-lanes "${lanes}" \
        --pool-slots "${pool_slots}" \
        --pool-chunk-mib "${pool_chunk_mib}" \
        --batch-jobs "${batch_jobs}" \
        --warmup "${warmup}" \
        --iterations "${iterations}"
    build=0
done
