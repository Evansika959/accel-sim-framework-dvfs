#!/usr/bin/env python3
"""Power-Frequency-Latency plot for the A100 GEMM DVFS sweep (AccelWattch SASS-SIM).

Reads results/accelwattch_dvfs_sweep_a100_gemm.json (single sgemm kernel) and renders
power(f), latency(f), energy(f). Adds the modeled voltage-scaled overlay (SASS-SIM pins
voltage=1; static/const is frequency-flat so we split P = A + B*f and apply an illustrative
Ampere V(f): static*(V/Vref), dynamic*(V/Vref)^2).
"""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
J   = f"{RES}/accelwattch_dvfs_sweep_a100_gemm.json"
PNG = f"{RES}/accelwattch_gemm_a100_PFL.png"
FREF = 1410.0
def volt(f): return np.maximum(0.65, 0.70 + (f - 300.0) / 1110.0 * 0.30)
VREF = float(volt(FREF))

d = json.load(open(J))["results"]
rows = sorted(next(iter(d.values())), key=lambda r: r["clock_mhz"])   # single kernel
f   = np.array([r["clock_mhz"] for r in rows], float)
p   = np.array([r["power_w"]   for r in rows], float)
cyc = np.array([r["cycles"]    for r in rows], float)
t_us = cyc / (f * 1e6) * 1e6
B, A = np.polyfit(f, p, 1)
vr = volt(f) / VREF
p_vf = A * vr + (B * f) * vr * vr
e_freq = p    * (t_us / 1e6) * 1e3      # mJ
e_vf   = p_vf * (t_us / 1e6) * 1e3

print(f"A100 GEMM (N=256, tiled SGEMM):  static/const floor A={A:.1f} W, dyn slope B={B*1000:.2f} mW/MHz")
print(f"{'MHz':>5} {'P_W':>7} {'P_V+f':>7} {'cyc':>7} {'lat_us':>7} {'E_mJ':>7} {'E_V+f':>7}")
for k in range(len(f)):
    print(f"{f[k]:>5.0f} {p[k]:>7.1f} {p_vf[k]:>7.1f} {cyc[k]:>7.0f} {t_us[k]:>7.1f} {e_freq[k]:>7.3f} {e_vf[k]:>7.3f}")
print(f"energy-optimal clock: freq-only -> {f[np.argmin(e_freq)]:.0f} MHz | voltage+freq -> {f[np.argmin(e_vf)]:.0f} MHz")

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
G = "#059669"
def panel(a, title, yl): a.set_title(title, fontsize=10, loc="left"); a.set_xlabel("SM/core clock (MHz)"); a.set_ylabel(yl)

panel(ax[0], "GEMM · POWER vs frequency", "avg power (W)")
ax[0].plot(f, p,    "o-",  color=G, label="freq-only (AccelWattch)")
ax[0].plot(f, p_vf, "s--", color=G, alpha=.55, label="+voltage scaling (modeled)")
ax[0].axhline(A, color="gray", ls=":", lw=1); ax[0].annotate("static+const floor", (330, A+1), color="gray", fontsize=7)
ax[0].legend(fontsize=7)

panel(ax[1], "GEMM · LATENCY vs frequency", "kernel latency (µs)")
ax[1].plot(f, t_us, "o-", color=G)
# 1/f reference through the nominal point
ref = t_us[np.argmax(f)] * f.max() / f
ax[1].plot(f, ref, ":", color="#888", label="ideal ∝ 1/f")
ax[1].legend(fontsize=7)

panel(ax[2], "GEMM · ENERGY per launch", "energy (mJ)")
ax[2].plot(f, e_freq, "o-",  color=G, label="freq-only")
ax[2].plot(f, e_vf,  "s--", color=G, alpha=.55, label="+voltage")
km = int(np.argmin(e_vf)); ax[2].scatter([f[km]], [e_vf[km]], s=90, facecolors="none", edgecolors="k", zorder=5)
ax[2].legend(fontsize=7)

fig.suptitle("A100 tiled SGEMM (N=256) — AccelWattch DVFS: Power · Frequency · Latency  "
             "(SM80_A100 timing + GV100 power XML, SASS-SIM; DRAM fixed 1512 MHz)", fontsize=10.5, y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(PNG, bbox_inches="tight")
print(f"wrote {PNG}")
