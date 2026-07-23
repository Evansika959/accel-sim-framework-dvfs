#!/usr/bin/env bash
# run_a100.sh -- one-shot AccelWattch A100 simulation, with full logging.
#
# Usage:
#   ./run_a100.sh            # run at whatever SM clock is currently in the config
#   ./run_a100.sh 900        # run at 900 MHz SM clock (DRAM held fixed), then restore config
#
# Every run writes a fresh timestamped folder under accelwattch/runs/ -- nothing is overwritten.

set -uo pipefail

# ---------- paths (derived from this script's location -> portable) ----------
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # dvfs-energy/
AW=$(cd "$ROOT/.." && pwd)                            # accel-sim-framework fork root
ACCEL=$AW/gpu-simulator/bin/release/accel-sim.out
LIBDIR=$(echo "$AW"/gpu-simulator/gpgpu-sim/lib/*/cuda-*/release | awk '{print $1}')
CFG=$ROOT/config_a100
CFGFILE=$CFG/gpgpusim.config
TRACE=$ROOT/trace_main/traces/kernelslist.g
DRAM_MHZ=1512.0
TIMEOUT=1800   # seconds; guard against a hung sim

# ---------- env (gpgpu-sim cudart shim + CUDA) ----------
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda}
export LD_LIBRARY_PATH=$LIBDIR:${LD_LIBRARY_PATH:-}

# ---------- optional SM-clock override (restored on exit) ----------
CLK="${1:-}"
RESTORE=""
if [[ -n "$CLK" ]]; then
  RESTORE=$(grep -E '^-gpgpu_clock_domains ' "$CFGFILE")
  sed -i -E "s|^-gpgpu_clock_domains .*|-gpgpu_clock_domains ${CLK}:${CLK}:${CLK}:${DRAM_MHZ}|" "$CFGFILE"
fi
cleanup() { [[ -n "$RESTORE" ]] && sed -i -E "s|^-gpgpu_clock_domains .*|${RESTORE}|" "$CFGFILE"; }
trap cleanup EXIT

# ---------- timestamped output dir ----------
TS=$(date +%Y%m%d_%H%M%S)
TAG="a100${CLK:+_${CLK}MHz}"
OUT=$ROOT/runs/${TAG}_${TS}
mkdir -p "$OUT"
LOG=$OUT/sim.log
CLKLINE=$(grep -E '^-gpgpu_clock_domains ' "$CFGFILE")

echo "=== AccelWattch A100 run ==="
echo "clock: $CLKLINE"
echo "log  : $LOG"

# ---------- run (MUST cd into config dir so relative -accelwattch_xml_file resolves) ----------
cd "$CFG"
rm -f "$CFG/accelwattch_power_report.log"
{
  echo "# started        : $(date)"
  echo "# clock_domains  : $CLKLINE"
  echo "# trace          : $TRACE"
  echo "# config         : $CFGFILE + trace.config"
  echo "# ---------------------------------------------------------------"
  timeout "$TIMEOUT" "$ACCEL" -trace "$TRACE" \
      -config ./gpgpusim.config -config ./trace.config
  rc=$?
  echo "# ---------------------------------------------------------------"
  echo "# finished       : $(date)  (exit=$rc)"
} > "$LOG" 2>&1
RC=$(grep -oE 'exit=[0-9]+' "$LOG" | tail -1 | cut -d= -f2)

# ---------- save the power report (overwritten in-place each run) ----------
if [[ -s "$CFG/accelwattch_power_report.log" ]]; then
  cp -f "$CFG/accelwattch_power_report.log" "$OUT/accelwattch_power_report.log"
fi

# ---------- summary to terminal + file ----------
SUMM=$OUT/summary.txt
{
  echo "=== summary: $TAG ($TS)  exit=$RC ==="
  echo "$CLKLINE"
  if [[ -s "$OUT/accelwattch_power_report.log" ]]; then
    paste <(grep 'kernel_name'      "$OUT/accelwattch_power_report.log") \
          <(grep 'kernel_avg_power' "$OUT/accelwattch_power_report.log")
    echo "-- cycles --"
    grep -E '^gpu_sim_cycle =' "$LOG" || true
  else
    echo "!! no power report produced -- check $LOG"
  fi
} | tee "$SUMM"

echo
echo "outputs in: $OUT"
echo "  sim.log                       full simulator stdout/stderr"
echo "  accelwattch_power_report.log  per-kernel power breakdown"
echo "  summary.txt                   the summary above"
