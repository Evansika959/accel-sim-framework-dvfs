#!/usr/bin/env python3
"""Timeline proof that Accel-Sim runs GEMM || COMM in PARALLEL, not serial.

Cycles measured from the A/B runs (A100 config, same trace):
  serial  (-gpgpu_concurrent_kernel_sm 0): GEMM then COMM back-to-back  -> 54152 cyc
  concur  (-gpgpu_concurrent_kernel_sm 1): GEMM hidden under COMM       -> 39280 cyc
"""
import os, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
GEMM, COMM = "#2563eb", "#dc2626"
SER_GEMM_END, SER_TOTAL = 14854, 54152      # serial: gemm end, run end
CON_GEMM_END, CON_TOTAL = 14885, 39280      # concurrent: gemm end, run end

fig, ax = plt.subplots(figsize=(11, 3.4))

def seg(y, x0, x1, color, label, h=0.55):
    ax.barh(y, x1 - x0, left=x0, height=h, color=color, edgecolor="white")
    ax.text((x0 + x1) / 2, y, label, ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")

# SERIAL lane: GEMM then COMM, back-to-back (one lane)
seg(2.1, 0, SER_GEMM_END, GEMM, "GEMM")
seg(2.1, SER_GEMM_END, SER_TOTAL, COMM, "COMM")
# CONCURRENT: two sub-lanes overlapping from t=0
seg(1.05, 0, CON_GEMM_END, GEMM, "GEMM")
seg(0.55, 0, CON_TOTAL, COMM, "COMM")

ax.axvline(SER_TOTAL, color=GEMM, ls=":", lw=1.3)
ax.axvline(CON_TOTAL, color="#059669", ls=":", lw=1.3)
ax.annotate("", xy=(CON_TOTAL, 1.6), xytext=(SER_TOTAL, 1.6),
            arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.6))
ax.text((CON_TOTAL + SER_TOTAL) / 2, 1.72, "−27% cycles\n(overlap saved)",
        color="#059669", fontsize=9, ha="center", fontweight="bold")
ax.text(SER_TOTAL, 2.55, f"serial end\n{SER_TOTAL}", color=GEMM, fontsize=8.5, ha="center")
ax.text(CON_TOTAL, 0.05, f"concurrent end {CON_TOTAL}", color="#059669", fontsize=8.5, ha="center")

ax.set_yticks([2.1, 0.8]); ax.set_yticklabels(["SERIAL\nflag=0", "CONCURRENT\nflag=1"], fontsize=9)
ax.set_xlabel("simulated cycle"); ax.set_xlim(0, 58000); ax.set_ylim(0.1, 2.85)
ax.set_title("Accel-Sim on A100: GEMM ‖ COMM — serial vs concurrent "
             "( -gpgpu_concurrent_kernel_sm )", fontsize=11, loc="left")
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f"{RES}/overlap_serial_vs_concurrent.png",
            bbox_inches="tight", dpi=140)
print("wrote results/overlap_serial_vs_concurrent.png")
