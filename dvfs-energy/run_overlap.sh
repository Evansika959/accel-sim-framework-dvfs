#!/usr/bin/env bash
# run_overlap.sh -- compile, trace, and SIMULATE GEMM || COMM CONCURRENTLY on the A100 model.
#
# The two things that make it PARALLEL (not serial):
#   (1) overlap.cu launches GEMM and COMM on TWO different CUDA streams.
#   (2) accel-sim is given  -config concurrent.config  ==  -gpgpu_concurrent_kernel_sm 1.
# Both are needed. This script also runs the SERIAL case for an A/B proof.
#
# Run this ON AN A100 box: the tracer emits native Ampere v86 traces, so no v90->v86
# retag is needed (that step only existed to run H100/Hopper traces on the Ampere model).
#
# Usage:
#   ./run_overlap.sh                 # defaults: GEMM N=128, COMM 8 blocks x 1500 iters
#   ./run_overlap.sh 256 8 3000      # bigger GEMM / longer COMM
set -uo pipefail

# ---------- params ----------
N=${1:-128}; CBLOCKS=${2:-8}; CITERS=${3:-1500}

# ---------- paths (derived from this script's location -> portable) ----------
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # dvfs-energy/
AW=$(cd "$ROOT/.." && pwd)                            # accel-sim-framework fork root
ACCEL=$AW/gpu-simulator/bin/release/accel-sim.out
LIBDIR=$(echo "$AW"/gpu-simulator/gpgpu-sim/lib/*/cuda-*/release | awk '{print $1}')
TRACER=$AW/util/tracer_nvbit/tracer_tool/tracer_tool.so
POST=$AW/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing
SRC=$ROOT/src/overlap.cu; BIN=$ROOT/bin/overlap
CFG=$ROOT/config_a100
TRACE_ROOT=$ROOT/trace_overlap
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda}
export PATH=$CUDA_INSTALL_PATH/bin:$PATH
export LD_LIBRARY_PATH=$LIBDIR:${LD_LIBRARY_PATH:-}

TS=$(date +%Y%m%d_%H%M%S); OUT=$ROOT/runs/overlap_${TS}; mkdir -p "$OUT"
echo "=== overlap sim: GEMM(N=$N) || COMM($CBLOCKS blk x $CITERS it)   ->  $OUT ==="

# ---------- 1) compile for A100 (sm_80) ----------
echo "[1/5] compile (sm_80 = A100)"
mkdir -p "$(dirname "$BIN")"
nvcc -arch=sm_80 -O3 -lineinfo -o "$BIN" "$SRC" || { echo "compile failed"; exit 1; }

# ---------- 2) run on the A100 under the NVBit tracer ----------
echo "[2/5] trace"
rm -rf "$TRACE_ROOT"; mkdir -p "$TRACE_ROOT"
( cd "$TRACE_ROOT"
  export CUDA_VERSION=12.6 CUDA_VISIBLE_DEVICES=0 TRACES_FOLDER="$TRACE_ROOT" TRACE_FILE_COMPRESS=0 TOOL_COMPRESS=0
  CUDA_INJECTION64_PATH=$TRACER "$BIN" "$N" "$CBLOCKS" "$CITERS" >/dev/null 2>&1
  "$POST" "$TRACE_ROOT/traces" >/dev/null 2>&1 )
echo "  two kernels, stream ids:"
for f in "$TRACE_ROOT"/traces/*.traceg; do
  echo "    $(grep -m1 'kernel name' "$f" | sed 's/.*= //')  <-  $(grep -m1 'cuda stream id' "$f")"; done

# ---------- 3) write the one-line concurrency switch ----------
echo "[3/5] concurrent.config"
echo '-gpgpu_concurrent_kernel_sm 1' > "$CFG/concurrent.config"

TR=$TRACE_ROOT/traces/kernelslist.g
cd "$CFG"
run() {  # $1=label  $2=extra-config-or-empty
  local extra=""; [ -n "$2" ] && extra="-config ./$2"
  timeout 900 "$ACCEL" -trace "$TR" -config ./gpgpusim.config -config ./trace.config $extra \
    > "$OUT/$1.log" 2>&1
  grep -E "^gpu_tot_sim_cycle =" "$OUT/$1.log" | tail -1 | awk '{print $3}'
}

# ---------- 4) SERIAL (proof baseline)  &  5) CONCURRENT (the goal) ----------
echo "[4/5] run SERIAL   (no concurrent.config)"
SER=$(run serial "")
echo "[5/5] run CONCURRENT (+concurrent.config = -gpgpu_concurrent_kernel_sm 1)"
CON=$(run concurrent "concurrent.config")
cp -f "$CFG/accelwattch_power_report.log" "$OUT/concurrent_power_report.log" 2>/dev/null

# ---------- report ----------
echo
echo "================= RESULT ================="
printf "  serial     total cycles : %s\n" "$SER"
printf "  concurrent total cycles : %s\n" "$CON"
awk -v s="$SER" -v c="$CON" 'BEGIN{ if(s>0) printf "  overlap saved           : %.1f%%  (%s)\n", (s-c)/s*100, (c<s?"PARALLEL confirmed":"still serial?") }'
echo "  logs + combined power report in: $OUT"
echo "=========================================="
