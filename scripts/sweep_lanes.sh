#!/usr/bin/env bash

set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${MODE:-local}"
runs="${RUNS:-3}"
device="${DEVICE:-0}"
bytes_mib="${BYTES_MIB:-64}"
fixed_staging_threads="${FIXED_STAGING_THREADS:-2}"
fixed_slots_per_lane="${FIXED_SLOTS_PER_LANE:-4}"
fixed_chunk_mib="${FIXED_CHUNK_MIB:-2}"
batch_jobs="${BATCH_JOBS:-4}"
warmup="${WARMUP:-3}"
iterations="${ITERATIONS:-10}"

build="${BUILD:-1}"
for lanes in 1 2 3 4; do
    echo
    echo "######## copy lanes: ${lanes} ########"
    MODE="${mode}" RUNS="${runs}" DEVICE="${device}" BUILD="${build}" \
        "${project_dir}/scripts/run_repro.sh" \
        --backend fixed-lane \
        --bytes-mib "${bytes_mib}" \
        --fixed-staging-threads "${fixed_staging_threads}" \
        --fixed-lanes "${lanes}" \
        --fixed-slots-per-lane "${fixed_slots_per_lane}" \
        --fixed-chunk-mib "${fixed_chunk_mib}" \
        --batch-jobs "${batch_jobs}" \
        --warmup "${warmup}" \
        --iterations "${iterations}"
    build=0
done
