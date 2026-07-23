#!/usr/bin/env python3
"""Visualize the GEMM || COMM overlap size-sweep (results/overlap_sweep.json).

Per config: SERIAL bar = GEMM + COMM stacked (they run back-to-back);
            CONCURRENT bar = the overlapped total. The concurrent bar sitting at ~the
            COMM height shows GEMM was hidden underneath -> overlap efficiency ~100%.
All bars are cycles (one axis). saved% and combined power annotated.
"""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
J = f"{RES}/overlap_sweep.json"
PNG = f"{RES}/overlap_sweep.png"
rows = json.load(open(J))["rows"]

labels = [f"GEMM N={r['N']}\nCOMM {r['comm_iters']} it" for r in rows]
gemm = np.array([r["gemm_cyc"] for r in rows]) / 1000.0
comm = np.array([r["comm_cyc"] for r in rows]) / 1000.0
conc = np.array([r["concurrent_cyc"] for r in rows]) / 1000.0
saved = [r["saved_pct"] for r in rows]
powr  = [r["combined_power_w"] for r in rows]

x = np.arange(len(rows)); w = 0.36
C_G, C_C, C_X = "#2563eb", "#dc2626", "#059669"

plt.rcParams.update({"figure.dpi": 140, "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(10, 5.4))

# serial (left bar of each pair): GEMM + COMM stacked
ax.bar(x - w/2, gemm, w, color=C_G, label="GEMM (serial)")
ax.bar(x - w/2, comm, w, bottom=gemm, color=C_C, label="COMM (serial)")
# concurrent (right bar): single overlapped total
ax.bar(x + w/2, conc, w, color=C_X, label="concurrent total")

for i in range(len(rows)):
    ax.text(x[i]-w/2, gemm[i]+comm[i]+2, f"{(gemm[i]+comm[i]):.0f}k", ha="center", fontsize=8, color="#444")
    ax.text(x[i]+w/2, conc[i]+2, f"{conc[i]:.0f}k", ha="center", fontsize=8, color=C_X, fontweight="bold")
    # savings bracket
    ax.annotate("", xy=(x[i]+w/2, conc[i]), xytext=(x[i]+w/2, gemm[i]+comm[i]),
                arrowprops=dict(arrowstyle="<->", color="#666", lw=1))
    ax.text(x[i]+w/2+0.16, (conc[i]+gemm[i]+comm[i])/2, f"−{saved[i]:.0f}%",
            fontsize=8.5, color="#333", va="center")
    ax.text(x[i], -8, f"{powr[i]:.0f} W", ha="center", fontsize=8.5, color="#7c3aed", fontweight="bold")

ax.text(-0.75, -8, "combined\npower:", ha="right", fontsize=8, color="#7c3aed")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("cycles (thousands)")
ax.set_ylim(-14, max(gemm+comm)*1.12)
ax.set_title("GEMM ‖ COMM overlap (A100, FMA-comm) — serial (stacked) vs concurrent\n"
             "concurrent bar ≈ COMM height ⇒ GEMM hidden underneath (overlap eff ~100%, no contention)",
             fontsize=10.5, loc="left")
ax.legend(fontsize=8.5, loc="upper left", ncol=3, frameon=False)
ax.axhline(0, color="#999", lw=0.8)
fig.tight_layout()
fig.savefig(PNG, bbox_inches="tight")
print("wrote", PNG)
