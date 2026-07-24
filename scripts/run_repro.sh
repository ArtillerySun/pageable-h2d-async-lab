#!/usr/bin/env bash

set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${BUILD_DIR:-${project_dir}/build}"
mode="${MODE:-natural}"
runs="${RUNS:-3}"
device="${DEVICE:-0}"
cpu_count="${CPU_COUNT:-8}"
build_project="${BUILD:-1}"
bytes_mib=256
baseline_workers=2
baseline_slots=4
baseline_chunk_mib=2
fixed_staging_threads=2
fixed_lanes=2
fixed_slots_per_lane=4
fixed_chunk_mib=2
admission_staging_threads=2
admission_bundles=2
admission_slots_per_bundle=4
admission_chunk_mib=2
warmup=3
iterations=10
batch_jobs=0
backend=all

usage() {
    cat <<'EOF'
Usage: scripts/run_repro.sh [transfer_bench options]

Environment:
  MODE=both|natural|local   scheduling modes to run (default: natural)
  RUNS=N                   repeated processes per mode (default: 3)
  DEVICE=N                 CUDA device (default: 0; --device overrides it)
  CPU_COUNT=N              physical CPUs used by local mode (default: 8)
  BUILD=0|1                configure and build first (default: 1)
  BUILD_DIR=path           build directory (default: <project>/build)

Benchmark options:
  --device N
  --bytes-mib N
  --baseline-workers N
  --baseline-slots N
  --baseline-chunk-mib N
  --fixed-staging-threads N
  --fixed-lanes N
  --fixed-slots-per-lane N
  --fixed-chunk-mib N
  --admission-staging-threads N
  --admission-bundles N
  --admission-slots-per-bundle N
  --admission-chunk-mib N
  --batch-jobs N
  --warmup N
  --iterations N
  --backend all|baseline|fixed-lane|admission
EOF
}

while (( $# > 0 )); do
    option="$1"
    case "${option}" in
        -h|--help)
            usage
            exit 0
            ;;
        --device|--bytes-mib|--baseline-workers|--baseline-slots|--baseline-chunk-mib|--fixed-staging-threads|--fixed-lanes|--fixed-slots-per-lane|--fixed-chunk-mib|--admission-staging-threads|--admission-bundles|--admission-slots-per-bundle|--admission-chunk-mib|--batch-jobs|--warmup|--iterations|--backend)
            if (( $# < 2 )); then
                echo "missing value after ${option}" >&2
                exit 2
            fi
            value="$2"
            shift 2
            case "${option}" in
                --device) device="${value}" ;;
                --bytes-mib) bytes_mib="${value}" ;;
                --baseline-workers) baseline_workers="${value}" ;;
                --baseline-slots) baseline_slots="${value}" ;;
                --baseline-chunk-mib) baseline_chunk_mib="${value}" ;;
                --fixed-staging-threads) fixed_staging_threads="${value}" ;;
                --fixed-lanes) fixed_lanes="${value}" ;;
                --fixed-slots-per-lane) fixed_slots_per_lane="${value}" ;;
                --fixed-chunk-mib) fixed_chunk_mib="${value}" ;;
                --admission-staging-threads) admission_staging_threads="${value}" ;;
                --admission-bundles) admission_bundles="${value}" ;;
                --admission-slots-per-bundle) admission_slots_per_bundle="${value}" ;;
                --admission-chunk-mib) admission_chunk_mib="${value}" ;;
                --batch-jobs) batch_jobs="${value}" ;;
                --warmup) warmup="${value}" ;;
                --iterations) iterations="${value}" ;;
                --backend) backend="${value}" ;;
            esac
            ;;
        *)
            echo "unknown option: ${option}" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "${mode}" in
    natural|local|both) ;;
    *)
        echo "MODE must be natural, local, or both" >&2
        exit 2
        ;;
esac

if ! [[ "${runs}" =~ ^[1-9][0-9]*$ ]]; then
    echo "RUNS must be a positive integer" >&2
    exit 2
fi

if ! [[ "${device}" =~ ^[0-9]+$ ]]; then
    echo "DEVICE must be a non-negative integer" >&2
    exit 2
fi

if ! [[ "${cpu_count}" =~ ^[1-9][0-9]*$ ]]; then
    echo "CPU_COUNT must be a positive integer" >&2
    exit 2
fi

required_commands=()
if [[ "${build_project}" == "1" ]]; then
    required_commands+=(cmake)
fi
if [[ "${mode}" == "local" || "${mode}" == "both" ]]; then
    required_commands+=(nvidia-smi numactl lscpu awk paste)
fi

for command_name in "${required_commands[@]}"; do
    if ! command -v "${command_name}" >/dev/null 2>&1; then
        echo "required command not found: ${command_name}" >&2
        exit 1
    fi
done

if [[ "${build_project}" == "1" ]]; then
    cmake -S "${project_dir}" -B "${build_dir}" -DCMAKE_BUILD_TYPE=Release
    cmake --build "${build_dir}" -j
fi

benchmark="${build_dir}/transfer_bench"
if [[ ! -x "${benchmark}" ]]; then
    echo "benchmark executable not found: ${benchmark}" >&2
    exit 1
fi

benchmark_args=(
    --device "${device}"
    --bytes-mib "${bytes_mib}"
    --baseline-workers "${baseline_workers}"
    --baseline-slots "${baseline_slots}"
    --baseline-chunk-mib "${baseline_chunk_mib}"
    --fixed-staging-threads "${fixed_staging_threads}"
    --fixed-lanes "${fixed_lanes}"
    --fixed-slots-per-lane "${fixed_slots_per_lane}"
    --fixed-chunk-mib "${fixed_chunk_mib}"
    --admission-staging-threads "${admission_staging_threads}"
    --admission-bundles "${admission_bundles}"
    --admission-slots-per-bundle "${admission_slots_per_bundle}"
    --admission-chunk-mib "${admission_chunk_mib}"
    --batch-jobs "${batch_jobs}"
    --warmup "${warmup}"
    --iterations "${iterations}"
    --backend "${backend}"
)

run_series() {
    local label="$1"
    shift

    echo
    echo "===== ${label} ====="
    for ((run = 1; run <= runs; ++run)); do
        echo
        echo "----- run ${run}/${runs} -----"
        "$@" "${benchmark_args[@]}"
    done
}

echo "Project       : ${project_dir}"
echo "Mode          : ${mode}"
echo "Repeated runs : ${runs}"
echo "CUDA device   : ${device}"
printf 'Benchmark args:'
printf ' %q' "${benchmark_args[@]}"
printf '\n'

if [[ "${mode}" == "natural" || "${mode}" == "both" ]]; then
    run_series "natural scheduling (uncontrolled-observation mode)" "${benchmark}"
fi

if [[ "${mode}" == "local" || "${mode}" == "both" ]]; then
    pci_bus_id="$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "${device}" | tr -d '[:space:]')"
    pci_bus_id="${pci_bus_id#0000}"
    pci_bus_id="${pci_bus_id,,}"
    numa_file="/sys/bus/pci/devices/${pci_bus_id}/numa_node"

    if [[ ! -r "${numa_file}" ]]; then
        echo "cannot determine NUMA node from ${numa_file}" >&2
        exit 1
    fi

    numa_node="$(<"${numa_file}")"
    if [[ "${numa_node}" == "-1" ]]; then
        echo "GPU ${device} does not report a local NUMA node" >&2
        exit 1
    fi

    local_cpus="$(
        lscpu -p=CPU,NODE,CORE |
            awk -F, -v node="${numa_node}" -v limit="${cpu_count}" '
                $1 !~ /^#/ && $2 == node && !seen[$3]++ {
                    print $1
                    if (++count == limit) exit
                }
            ' |
            paste -sd, -
    )"

    selected_count="$(awk -F, '{ print NF }' <<<"${local_cpus}")"
    if [[ -z "${local_cpus}" || "${selected_count}" -lt "${cpu_count}" ]]; then
        echo "NUMA node ${numa_node} has fewer than ${cpu_count} selectable physical cores" >&2
        exit 1
    fi

    echo "GPU PCI bus   : ${pci_bus_id}"
    echo "GPU NUMA node : ${numa_node}"
    echo "Bound CPUs    : ${local_cpus} (one logical CPU per physical core)"

    run_series \
        "GPU-local NUMA and fixed-CPU scheduling (controlled-baseline mode)" \
        numactl --physcpubind="${local_cpus}" --membind="${numa_node}" "${benchmark}"
fi
