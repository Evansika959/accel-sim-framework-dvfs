#!/usr/bin/env python3
"""Analyze AccelWattch DVFS sweeps (RTX3070 + A100) and render figures.

Two DVFS regimes are compared:
  (1) FREQUENCY-ONLY  -- exactly what AccelWattch SASS-SIM produces (voltage ratio
      pinned to 1). Dynamic power ~ f; static+const is a large flat floor.
  (2) VOLTAGE+FREQ    -- the realistic case. Decompose measured power into a flat
      static/const term A and a dynamic term B*f (least-squares P = A + B*f, valid
      because AccelWattch's CONSTP/STATICP are frequency-independent), then apply an
      illustrative Ampere V(f): static scales by (V/Vref), dynamic by (V/Vref)^2 --
      the same rule AccelWattch uses in its -dvfs_enabled HW mode.

Usage: python3 analyze_dvfs.py            # both GPUs + comparison
"""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# illustrative Ampere-class V(f): linear in the DVFS band with a ~0.65 V floor (same for both GPUs).
def volt(f): return np.maximum(0.65, 0.70 + (f - 300.0) / 1100.0 * 0.30)

GPUS = {
    "rtx3070": dict(json=f"{RES}/accelwattch_dvfs_sweep_rtx3070.json", nominal=1132,
                    label="RTX 3070 (46 SM, GDDR6)"),
    "a100":    dict(json=f"{RES}/accelwattch_dvfs_sweep_a100.json",    nominal=1410,
                    label="A100 (108 SM, 40× HBM)"),
}

def analyze(rows, fref):
    rows = sorted(rows, key=lambda r: r["clock_mhz"])
    f   = np.array([r["clock_mhz"] for r in rows], float)
    p   = np.array([r["power_w"]   for r in rows], float)
    cyc = np.array([r["cycles"]    for r in rows], float)
    t   = cyc / (f * 1e6)                        # seconds
    B, A = np.polyfit(f, p, 1)                   # P = A(flat static/const) + B*f(dynamic)
    dyn = B * f
    vref = float(volt(fref)); vr = volt(f) / vref
    p_vf = A * vr + dyn * vr * vr
    return dict(f=f, p=p, cyc=cyc, t=t, A=A, B=B, p_vf=p_vf, V=volt(f),
                e_freq=(p * t) * 1e3, e_vf=(p_vf * t) * 1e3)   # mJ

def summarize(name, d, fref):
    print(f"\n=== {name} ===")
    print(f"  static/const floor A = {d['A']:.1f} W ; dynamic slope B = {d['B']*1000:.2f} mW/MHz")
    print(f"  {'MHz':>5} {'V':>5} {'P_fOnly':>8} {'P_V+f':>7} {'cyc':>7} {'t_us':>7} {'E_fOnly':>8} {'E_V+f':>7}")
    for k in range(len(d["f"])):
        print(f"  {d['f'][k]:>5.0f} {d['V'][k]:>5.2f} {d['p'][k]:>8.1f} {d['p_vf'][k]:>7.1f} "
              f"{d['cyc'][k]:>7.0f} {d['t'][k]*1e6:>7.1f} {d['e_freq'][k]:>8.3f} {d['e_vf'][k]:>7.3f}")
    print(f"  energy-optimal clock:  freq-only -> {d['f'][np.argmin(d['e_freq'])]:.0f} MHz | "
          f"voltage+freq -> {d['f'][np.argmin(d['e_vf'])]:.0f} MHz")

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})

def per_gpu_figure(tag, meta, comp, mem):
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    CC = "#2563eb"
    def panel(a, title, ylabel): a.set_title(title, fontsize=10, loc="left"); a.set_xlabel("SM/core clock (MHz)"); a.set_ylabel(ylabel)
    for row, (kind, d, col) in enumerate([("compute-bound", comp, "#2563eb"), ("memory-bound", mem, "#dc2626")]):
        panel(ax[row,0], f"{kind} · power", "avg power (W)")
        ax[row,0].plot(d["f"], d["p"],    "o-",  color=col, label="freq-only (AccelWattch)")
        ax[row,0].plot(d["f"], d["p_vf"], "s--", color=col, alpha=.55, label="+voltage scaling (modeled)")
        ax[row,0].axhline(d["A"], color="gray", ls=":", lw=1); ax[row,0].legend(fontsize=7)
        panel(ax[row,1], f"{kind} · runtime & cycles", "runtime (µs)")
        ax[row,1].plot(d["f"], d["t"]*1e6, "o-", color=col, label="runtime")
        axb = ax[row,1].twinx(); axb.plot(d["f"], d["cyc"], "^:", color="#7c3aed"); axb.grid(False)
        axb.set_ylabel("sim cycles", color="#7c3aed"); axb.set_ylim(0, d["cyc"].max()*1.4)
        panel(ax[row,2], f"{kind} · ENERGY per launch", "energy (mJ)")
        ax[row,2].plot(d["f"], d["e_freq"], "o-",  color=col, label="freq-only")
        ax[row,2].plot(d["f"], d["e_vf"],  "s--", color=col, alpha=.55, label="+voltage")
        km = int(np.argmin(d["e_vf"]))
        ax[row,2].scatter([d["f"][km]], [d["e_vf"][km]], s=90, facecolors="none", edgecolors="k", zorder=5)
        ax[row,2].legend(fontsize=7)
    fig.suptitle(f"AccelWattch DVFS — {meta['label']}  (SM8x timing + GV100 power XML, SASS-SIM)  ·  DRAM clock fixed",
                 fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = f"{RES}/accelwattch_dvfs_{tag}.png"; fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")

store = {}
for tag, meta in GPUS.items():
    data = json.load(open(meta["json"]))["results"]
    comp = analyze(data["compute"], meta["nominal"])
    mem  = analyze(data["memory"],  meta["nominal"])
    summarize(f"{meta['label']} · compute", comp, meta["nominal"])
    summarize(f"{meta['label']} · memory",  mem,  meta["nominal"])
    per_gpu_figure(tag, meta, comp, mem)
    store[tag] = (meta, comp, mem)

# ---------- comparison figure: voltage-scaled energy, normalized to each GPU's max-clock ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
styles = {"rtx3070": ("#2563eb", "o-"), "a100": ("#059669", "s-")}
for j, (kind, idx) in enumerate([("compute-bound", 1), ("memory-bound", 2)]):
    for tag, (meta, comp, mem) in store.items():
        d = comp if idx == 1 else mem
        col, st = styles[tag]
        e = d["e_vf"] / d["e_vf"][np.argmax(d["f"])]      # normalize to max-clock energy
        ax[j].plot(d["f"], e, st, color=col, label=meta["label"])
        km = int(np.argmin(d["e_vf"]))
        ax[j].scatter([d["f"][km]], [e[km]], s=110, facecolors="none", edgecolors="k", zorder=5)
    ax[j].axhline(1.0, color="gray", ls=":", lw=1)
    ax[j].set_title(f"{kind} · voltage-scaled energy", fontsize=10, loc="left")
    ax[j].set_xlabel("SM/core clock (MHz)"); ax[j].set_ylabel("energy / energy@max-clock")
    ax[j].legend(fontsize=8)
ax[0].annotate("compute → race-to-idle\n(min at max clock)", (0.05, 0.05), xycoords="axes fraction", fontsize=8, color="#555")
ax[1].annotate("memory → energy knee\n(min at intermediate clock, ○)", (0.30, 0.75), xycoords="axes fraction", fontsize=8, color="#555")
fig.suptitle("AccelWattch DVFS: A100 vs RTX 3070 — voltage-scaled energy vs SM clock", fontsize=11, y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = f"{RES}/accelwattch_dvfs_compare.png"; fig.savefig(out, bbox_inches="tight"); plt.close(fig)
print(f"\nwrote {out}")
