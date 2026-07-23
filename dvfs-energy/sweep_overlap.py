#!/usr/bin/env python3
"""Sweep GEMM || COMM overlap configurations on the A100 model.

For each (matmul N, comm blocks, comm iters) kernel-size config: trace once on the local
GPU (A100 -> native Ampere v86, no retag needed), then for each SM clock run SERIAL
(baseline) and CONCURRENT (-gpgpu_concurrent_kernel_sm 1) and record overlap savings +
combined power.

The trace depends only on kernel SIZE, not clock, so we trace once per size config and
reuse it across clocks.

Usage:
  python3 sweep_overlap.py                                  # default 2x2 size grid @ 1410 MHz
  python3 sweep_overlap.py --configs 128,8,1500 256,16,4000 # custom "N,commBlocks,commIters"
  python3 sweep_overlap.py --configs 256,8,1500 --clocks 1410 900 500   # + DVFS on top
"""
import argparse, json, os, re, subprocess
from glob import glob

# Paths derive from this script's location so the repo is portable.
#   ROOT = this dir (dvfs-energy/, holds src/, config_a100/, results/, trace_overlap/, bin/)
#   AW   = the accel-sim-framework fork root (one level up)
ROOT   = os.path.dirname(os.path.abspath(__file__))
AW     = os.path.dirname(ROOT)
ACCEL  = f"{AW}/gpu-simulator/bin/release/accel-sim.out"
_libs  = glob(f"{AW}/gpu-simulator/gpgpu-sim/lib/*/cuda-*/release")   # gcc/cuda version-agnostic
LIBDIR = _libs[0] if _libs else f"{AW}/gpu-simulator/gpgpu-sim/lib"
TRACER = f"{AW}/util/tracer_nvbit/tracer_tool/tracer_tool.so"
POST   = f"{AW}/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing"
AMP    = f"{AW}/gpu-simulator/ISA_Def/ampere_opcode.h"
SRC    = f"{ROOT}/src/overlap.cu"; BIN = f"{ROOT}/bin/overlap"
CFG    = f"{ROOT}/config_a100";    CONFIG = f"{CFG}/gpgpusim.config"
TRDIR  = f"{ROOT}/trace_overlap"
CUDA   = os.environ.get("CUDA_INSTALL_PATH", "/usr/local/cuda")
DRAM   = 1512.0

ENV_B  = dict(os.environ, CUDA_INSTALL_PATH=CUDA,
              PATH=f"{CUDA}/bin:" + os.environ.get("PATH", ""))
ENV_S  = dict(ENV_B, LD_LIBRARY_PATH=LIBDIR + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
AMP_OPS = set(re.findall(r'"([A-Z0-9_]+)"', open(AMP).read()))

def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, **kw)

def compile_bin():
    os.makedirs(os.path.dirname(BIN), exist_ok=True)
    r = sh(f"nvcc -arch=sm_80 -O3 -lineinfo -o {BIN} {SRC}", env=ENV_B)   # sm_80 = A100
    if r.returncode: raise SystemExit("compile failed:\n" + r.stderr)

def trace(N, B, I):
    """Trace overlap(N,B,I) on the local A100, post-process. Returns (kernelslist, missing_opcodes).
    A100 emits native Ampere v86 traces, so no v90->v86 retag is needed; we still verify no
    opcode falls outside the Ampere table as a safety net."""
    sh(f"rm -rf {TRDIR} && mkdir -p {TRDIR}")
    tenv = dict(ENV_B, CUDA_VERSION="12.6", CUDA_VISIBLE_DEVICES="0", TRACES_FOLDER=TRDIR,
                TRACE_FILE_COMPRESS="0", TOOL_COMPRESS="0", CUDA_INJECTION64_PATH=TRACER)
    sh(f"{BIN} {N} {B} {I}", cwd=TRDIR, env=tenv)
    sh(f"{POST} {TRDIR}/traces", env=ENV_B)
    miss = set()
    for f in glob(f"{TRDIR}/traces/*.traceg"):
        txt = open(f).read()
        for ln in txt.splitlines():
            p = ln.split()
            if len(p) >= 5 and re.fullmatch(r"[0-9a-fA-F]{4}", p[0]):
                oc = p[3 + int(p[2])].split(".")[0]
                if oc and oc not in AMP_OPS and not re.fullmatch(r"R\d+|RZ|PT|P\d+", oc):
                    miss.add(oc)
    return f"{TRDIR}/traces/kernelslist.g", miss

def set_clock(mhz):
    txt = re.sub(r"^-gpgpu_clock_domains .*$",
                 f"-gpgpu_clock_domains {mhz}:{mhz}:{mhz}:{DRAM}", open(CONFIG).read(), flags=re.M)
    open(CONFIG, "w").write(txt)

def run_sim(trace_path, concurrent):
    rep = f"{CFG}/accelwattch_power_report.log"
    if os.path.exists(rep): os.remove(rep)
    extra = ["-config", "./concurrent.config"] if concurrent else []
    out = subprocess.run([ACCEL, "-trace", trace_path, "-config", "./gpgpusim.config",
                          "-config", "./trace.config"] + extra,
                         cwd=CFG, env=ENV_S, capture_output=True, text=True, timeout=3600).stdout
    per = [int(x) for x in re.findall(r"^gpu_sim_cycle = (\d+)", out, re.M)]
    tot = [int(x) for x in re.findall(r"^gpu_tot_sim_cycle = (\d+)", out, re.M)]
    pw  = [float(x) for x in re.findall(r"kernel_avg_power = ([\d.eE+-]+)", open(rep).read())] \
          if os.path.exists(rep) else []
    return per, (tot[-1] if tot else 0), pw

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["128,8,1500", "128,8,4000",
                                                     "256,8,1500", "256,8,4000"],
                    help='"N,commBlocks,commIters" tuples')
    ap.add_argument("--clocks", type=int, nargs="+", default=[1410])
    ap.add_argument("--tag", default="overlap_sweep")
    args = ap.parse_args()
    cfgs = [tuple(int(x) for x in c.split(",")) for c in args.configs]

    open(f"{CFG}/concurrent.config", "w").write("-gpgpu_concurrent_kernel_sm 1\n")
    compile_bin()
    print(f"{'N':>4} {'cBlk':>4} {'cIt':>5} {'clk':>5} {'gemm':>6} {'comm':>6} "
          f"{'serial':>7} {'concur':>7} {'saved%':>6} {'ovlpEff%':>8} {'combW':>6} {'lat_us':>7}")
    rows = []
    try:
        for (N, B, I) in cfgs:
            trace_path, miss = trace(N, B, I)
            if miss:
                print(f"{N:>4} {B:>4} {I:>5}  SKIP: Hopper-only opcode(s) {sorted(miss)} not in Ampere table")
                continue
            for clk in args.clocks:
                set_clock(clk)
                scyc, stot, _   = run_sim(trace_path, concurrent=False)
                _,    ctot, cpw = run_sim(trace_path, concurrent=True)
                gemm = scyc[0] if len(scyc) > 0 else 0
                comm = scyc[1] if len(scyc) > 1 else 0
                saved = (stot - ctot) / stot * 100 if stot else 0
                eff   = (stot - ctot) / min(gemm, comm) * 100 if gemm and comm else 0
                peakW = max(cpw) if cpw else 0
                lat   = ctot / (clk * 1e6) * 1e6
                rows.append(dict(N=N, comm_blocks=B, comm_iters=I, clock_mhz=clk,
                                 gemm_cyc=gemm, comm_cyc=comm, serial_cyc=stot, concurrent_cyc=ctot,
                                 saved_pct=saved, overlap_eff_pct=eff, combined_power_w=peakW,
                                 latency_us=lat))
                print(f"{N:>4} {B:>4} {I:>5} {clk:>5} {gemm:>6} {comm:>6} {stot:>7} {ctot:>7} "
                      f"{saved:>6.1f} {eff:>8.1f} {peakW:>6.1f} {lat:>7.1f}")
    finally:
        set_clock(1410)
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    out = f"{ROOT}/results/{args.tag}.json"
    json.dump({"configs": args.configs, "clocks": args.clocks, "rows": rows}, open(out, "w"), indent=2)
    print(f"\nwrote {out}")

if __name__ == "__main__":
    main()
