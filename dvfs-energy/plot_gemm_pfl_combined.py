#!/usr/bin/env python3
"""A100 GEMM DVFS -- single combined plot, per request:
   x = SM/core frequency,  y = power,  dot color = latency,  bars = energy.

Design notes (dataviz):
 - latency is a MAGNITUDE -> single-hue sequential colormap (light=fast, dark=slow).
 - energy needs a 2nd scale vs power; the "one-axis" rule is knowingly relaxed because
   the request wants both on one plot -> bars are recessive (background, low alpha) with
   direct value labels so the secondary axis is never read by tick-guessing.
"""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
J   = f"{RES}/accelwattch_dvfs_sweep_a100_gemm.json"
PNG = f"{RES}/accelwattch_gemm_a100_combined.png"

rows = sorted(next(iter(json.load(open(J))["results"].values())), key=lambda r: r["clock_mhz"])
f   = np.array([r["clock_mhz"] for r in rows], float)
p   = np.array([r["power_w"]   for r in rows], float)
cyc = np.array([r["cycles"]    for r in rows], float)
lat = cyc / (f * 1e6) * 1e6          # latency (us)
en  = p * (cyc / (f * 1e6)) * 1e3    # energy (mJ)

plt.rcParams.update({"figure.dpi": 140, "font.size": 10,
                     "axes.spines.top": False})
fig, axP = plt.subplots(figsize=(9.6, 5.6))
axE = axP.twinx()                    # secondary scale: energy bars (background)

# ---- energy bars (recessive background) ----
axE.bar(f, en, width=70, color="#b8c4d6", alpha=0.55, zorder=1, edgecolor="none")
for xi, ei in zip(f, en):
    axE.annotate(f"{ei:.2f}", (xi, ei), textcoords="offset points", xytext=(0, 3),
                 ha="center", fontsize=8, color="#5b6b82")
axE.set_ylabel("energy per launch (mJ)  —  bars", color="#5b6b82")
axE.tick_params(axis="y", colors="#5b6b82")
axE.set_ylim(0, en.max() * 1.28)
axE.set_zorder(1); axE.grid(False)

# ---- power dots, colored by latency (single-hue sequential) ----
norm = Normalize(vmin=lat.min(), vmax=lat.max())
cmap = plt.get_cmap("YlGnBu")        # single-hue-ish sequential: light=fast, dark=slow
axP.plot(f, p, "-", color="#c2c9d1", lw=1.6, zorder=3)          # recessive trend line
sc = axP.scatter(f, p, c=lat, cmap=cmap, norm=norm, s=430, zorder=5,
                 edgecolor="#20303f", linewidth=1.0)
for xi, pi in zip(f, p):
    axP.annotate(f"{pi:.0f} W", (xi, pi), textcoords="offset points", xytext=(0, 15),
                 ha="center", fontsize=8.5, color="#20303f", zorder=6)
axP.set_xlabel("SM / core clock (MHz)")
axP.set_ylabel("avg power (W)  —  dots")
axP.set_ylim(p.min() - 8, p.max() + 8)
axP.set_xlim(f.min() - 130, f.max() + 130)
axP.set_xticks(f); axP.set_xticklabels([f"{x:.0f}" for x in f])
axP.grid(axis="y", alpha=0.25)
axP.set_axisbelow(True)
axP.set_zorder(2); axP.patch.set_visible(False)   # draw dots above the bars

# ---- latency colorbar (horizontal, on top -> no collision with right axis) ----
cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axP,
                    orientation="horizontal", location="top", fraction=0.045, pad=0.02)
cbar.set_label("kernel latency (µs)  —  dot color   (light = fast, dark = slow)")

fig.suptitle("A100 tiled SGEMM (N=256) · AccelWattch DVFS  —  power vs SM clock, "
             "colored by latency, energy as bars", y=1.02, fontsize=11)
fig.tight_layout()
fig.savefig(PNG, bbox_inches="tight")
print("wrote", PNG)
print(f"{'MHz':>5}{'power_W':>9}{'lat_us':>8}{'energy_mJ':>10}")
for i in range(len(f)):
    print(f"{f[i]:>5.0f}{p[i]:>9.1f}{lat[i]:>8.1f}{en[i]:>10.2f}")
