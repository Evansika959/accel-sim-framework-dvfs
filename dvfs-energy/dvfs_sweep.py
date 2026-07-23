#!/usr/bin/env python3
"""AccelWattch DVFS sweep on an Ampere timing model (default: SM80_A100; --config-dir to switch).

For each SM/core clock, rewrite -gpgpu_clock_domains (core=icnt=L2 scale together,
DRAM held fixed -> "SM-clock DVFS"), re-run accel-sim.out on the SAME trace, and
record per-kernel AccelWattch average power + simulated cycles. Runtime and energy
are derived (runtime = cycles / core_freq; energy = power * runtime).

SASS-SIM mode => voltage ratio is fixed at 1 in AccelWattch, so this captures the
FREQUENCY half of DVFS (dynamic power ~ f, static/const flat). A modeled V(f) overlay
is added in analysis to show what voltage-scaled DVFS would add.
"""
import argparse, json, os, re, subprocess, sys
from glob import glob

# Paths derive from this script's location so the repo is portable.
ROOT  = os.path.dirname(os.path.abspath(__file__))          # dvfs-energy/
AW    = os.path.dirname(ROOT)                               # accel-sim-framework fork root
ACCEL = f"{AW}/gpu-simulator/bin/release/accel-sim.out"
_libs = glob(f"{AW}/gpu-simulator/gpgpu-sim/lib/*/cuda-*/release")
LIBDIR= _libs[0] if _libs else f"{AW}/gpu-simulator/gpgpu-sim/lib"
OUTDIR= f"{ROOT}/results"
CUDA  = os.environ.get("CUDA_INSTALL_PATH", "/usr/local/cuda")

# Defaults target A100 (SM80). Override --config-dir/--dram/--nominal for another GPU.
ap = argparse.ArgumentParser()
ap.add_argument("--config-dir", default=f"{ROOT}/config_a100")
ap.add_argument("--trace", default=f"{ROOT}/trace_main/traces/kernelslist.g")
ap.add_argument("--dram", type=float, default=1512.0, help="fixed DRAM clock (MHz)")
ap.add_argument("--nominal", type=int, default=1410, help="clock to restore after sweep")
ap.add_argument("--clocks", type=int, nargs="+", default=[1410, 1200, 900, 700, 500, 300])
ap.add_argument("--tag", default="a100")
args = ap.parse_args()

CFG    = args.config_dir
CONFIG = f"{CFG}/gpgpusim.config"
TRACE  = args.trace
DRAM_MHZ = args.dram
CLOCKS   = args.clocks

os.makedirs(OUTDIR, exist_ok=True)

def set_core_clock(mhz):
    with open(CONFIG) as fh:
        txt = fh.read()
    line = f"-gpgpu_clock_domains {mhz}:{mhz}:{mhz}:{DRAM_MHZ}"
    txt = re.sub(r"^-gpgpu_clock_domains .*$", line, txt, flags=re.M)
    with open(CONFIG, "w") as fh:
        fh.write(txt)

def run_once(mhz):
    env = dict(os.environ, CUDA_INSTALL_PATH=CUDA,
               LD_LIBRARY_PATH=LIBDIR + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    rep = f"{CFG}/accelwattch_power_report.log"
    if os.path.exists(rep):
        os.remove(rep)
    log = subprocess.run([ACCEL, "-trace", TRACE, "-config", "./gpgpusim.config",
                          "-config", "./trace.config"],
                         cwd=CFG, env=env, capture_output=True, text=True, timeout=1800).stdout
    # per-kernel avg power (report lists kernels in launch order)
    powers = [float(x) for x in re.findall(r"kernel_avg_power = ([\d.eE+-]+)", open(rep).read())]
    knames = re.findall(r"kernel_name = (\S+)", open(rep).read())
    # per-kernel simulated cycles (stdout, in launch order)
    cycles = [int(x) for x in re.findall(r"^gpu_sim_cycle = (\d+)", log, flags=re.M)]
    # achieved core clock echoed by the sim (sanity)
    m = re.search(r"clock freqs: ([\d.]+):", log)
    achieved = float(m.group(1))/1e6 if m else mhz
    return knames, powers, cycles, achieved

def main():
    results = {}
    print(f"{'clkMHz':>7} {'kernel':>16} {'power_W':>8} {'cycles':>8} "
          f"{'time_us':>8} {'energy_mJ':>10}")
    for mhz in CLOCKS:
        set_core_clock(mhz)
        knames, powers, cycles, ach = run_once(mhz)
        for kn, p, c in zip(knames, powers, cycles):
            short = "compute" if "compute" in kn else ("memory" if "memory" in kn else kn)
            t_us = c / (mhz * 1e6) * 1e6              # cycles / (MHz*1e6 Hz) -> s -> us
            e_mj = p * (c / (mhz * 1e6)) * 1e3        # W * s -> J -> mJ
            results.setdefault(short, []).append(
                {"clock_mhz": mhz, "achieved_mhz": ach, "power_w": p,
                 "cycles": c, "time_us": t_us, "energy_mj": e_mj})
            print(f"{mhz:>7} {short:>16} {p:>8.2f} {c:>8} {t_us:>8.2f} {e_mj:>10.4f}")
    # restore nominal clock
    set_core_clock(args.nominal)
    out = f"{OUTDIR}/accelwattch_dvfs_sweep_{args.tag}.json"
    with open(out, "w") as fh:
        json.dump({"dram_mhz": DRAM_MHZ, "clocks_mhz": CLOCKS, "tag": args.tag,
                   "config": f"{args.tag} timing + GV100 AccelWattch XML (SASS SIM)",
                   "results": results}, fh, indent=2)
    print(f"\nwrote {out}")

if __name__ == "__main__":
    main()
