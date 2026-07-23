#!/usr/bin/env python3
"""Big GEMM || bandwidth-COMM: show CONTENTION (overlap efficiency < 100%).

concurrent total sits BETWEEN 'ideal overlap' (=max(gemm,comm)) and 'serial' (=gemm+comm):
the gap above ideal is the contention penalty (GEMM couldn't fully hide under COMM).
"""
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
r = json.load(open(f"{RES}/overlap_bw.json"))["rows"][0]
gemm, comm = r["gemm_cyc"]/1000, r["comm_cyc"]/1000
serial, conc = r["serial_cyc"]/1000, r["concurrent_cyc"]/1000
ideal = max(gemm, comm)                       # perfect overlap = longer kernel alone
penalty = conc - ideal                        # exposed due to contention
benefit = serial - conc                       # time saved by overlapping

fig, ax = plt.subplots(figsize=(9.5, 4.6))
G, C, X = "#2563eb", "#dc2626", "#059669"
y = [2, 1, 0]

# serial: gemm + comm stacked
ax.barh(y[0], gemm, color=G, edgecolor="white"); ax.text(gemm/2, y[0], "GEMM", ha="center", va="center", color="white", fontweight="bold")
ax.barh(y[0], comm, left=gemm, color=C, edgecolor="white"); ax.text(gemm+comm/2, y[0], "COMM", ha="center", va="center", color="white", fontweight="bold")
# concurrent actual
ax.barh(y[1], conc, color=X, edgecolor="white"); ax.text(conc/2, y[1], "concurrent (actual)", ha="center", va="center", color="white", fontweight="bold")
# ideal overlap (= comm alone)
ax.barh(y[2], ideal, color=X, alpha=0.35, edgecolor=X, hatch="//"); ax.text(ideal/2, y[2], "ideal overlap = max(GEMM,COMM)", ha="center", va="center", color="#0a5", fontsize=9, fontweight="bold")

# markers
for xv, lab, col in [(serial,"serial\n%.0fk"%serial,G),(conc,"concurrent\n%.0fk"%conc,X),(ideal,"ideal\n%.0fk"%ideal,"#0a5")]:
    ax.axvline(xv, color=col, ls=":", lw=1.2, ymax=0.92)
# contention penalty bracket (ideal -> concurrent)
ax.annotate("", xy=(ideal, 1.55), xytext=(conc, 1.55), arrowprops=dict(arrowstyle="<->", color="#b00", lw=1.8))
ax.text((ideal+conc)/2, 1.68, f"contention penalty\n+{penalty:.0f}k (GEMM not fully hidden)", ha="center", color="#b00", fontsize=8.5, fontweight="bold")
# overlap benefit bracket (concurrent -> serial)
ax.annotate("", xy=(conc, 0.45), xytext=(serial, 0.45), arrowprops=dict(arrowstyle="<->", color="#0a5", lw=1.8))
ax.text((conc+serial)/2, 0.30, f"overlap saved −{benefit:.0f}k", ha="center", color="#0a5", fontsize=8.5, fontweight="bold")

ax.set_yticks(y); ax.set_yticklabels(["SERIAL", "CONCURRENT", "IDEAL (no contention)"])
ax.set_xlabel("cycles (thousands)"); ax.set_xlim(0, serial*1.08); ax.set_ylim(-0.6, 2.7)
ax.set_title(f"Big GEMM (N=384, fills 108 SMs) ‖ bandwidth-COMM on A100 — CONTENTION\n"
             f"concurrent ({conc:.0f}k) sits between ideal ({ideal:.0f}k) and serial ({serial:.0f}k) "
             f"⇒ overlap efficiency {r['overlap_eff_pct']:.0f}% (was ~100% with small GEMM)",
             fontsize=10.5, loc="left")
for s in ("top","right","left"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f"{RES}/overlap_contention.png", bbox_inches="tight", dpi=140)
print("wrote results/overlap_contention.png")
print(f"gemm={gemm:.0f}k comm={comm:.0f}k serial={serial:.0f}k concurrent={conc:.0f}k ideal(max)={ideal:.0f}k")
print(f"contention penalty = +{penalty:.0f}k ({penalty/gemm*100:.0f}% of GEMM exposed) ; overlap eff = {r['overlap_eff_pct']:.1f}%")
