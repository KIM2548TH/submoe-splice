#!/usr/bin/env python3
"""Generate publication-grade vector figure (SVG + PDF) for Exp 18-21 Dual-Skip NF3-ALS."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(REPO_ROOT, "assets"), exist_ok=True)
os.makedirs(os.path.join(REPO_ROOT, "paper"), exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#CCCCCC",
    "grid.color": "#E2E6EC",
    "grid.linewidth": 0.7,
    "figure.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), dpi=300)
fig.subplots_adjust(wspace=0.27, left=0.065, right=0.985, top=0.86, bottom=0.14)

# ---------------------------------------------------------------------------
# Panel A: Quality (Thai 16K PPL) vs Effective Read Bandwidth (eff bpw)
# ---------------------------------------------------------------------------
# Baselines
ax1.scatter([4.33], [17.267], s=85, marker="s", color="#475569", zorder=5, label="Dense Q4_K_S (4.33b)")
ax1.scatter([2.50], [18.108], s=95, marker="D", color="#0284C7", zorder=5, label="Dense IQ2_S (2.50b, 192h GSQ)")
ax1.scatter([2.74], [17.520], s=115, marker="*", color="#059669", zorder=6, label="v2.6 SubMoE-T_SKIP (2.74b)")

# Exp 18 2-bit Post-Hoc Collapse (NO-GO)
ax1.scatter([2.40, 2.65], [24.100, 20.887], s=68, marker="x", linewidths=2.0, color="#DC2626", zorder=5,
            label="Exp 18: 2-bit Col W_down (NO-GO)")

# Exp 19/21 3-bit NF3-ALS Dual-Skip (0-Training)
# Exp 21 Single-Path Real-GGUF V3-3B-IQ2 curve: 0% (2.83), 21.7% (2.40), 34.5% (2.14)
bpw_e21 = [2.833, 2.400, 2.143]
th_e21  = [18.470, 18.501, 18.563]
ax1.plot(bpw_e21, th_e21, "-o", color="#7C3AED", linewidth=2.0, markersize=6.5, zorder=6,
         label="Exp 21: Single-Path NF3-ALS (0-train)")

# Exp 19 V3-3B-T2 (35.2%, 2.52b) and Hot128 (34.2%, 2.63b)
ax1.scatter([2.52, 2.63], [18.262, 17.915], s=72, marker="^", color="#D97706", zorder=6,
            label="Exp 19: T2 / Hot128 + NF3 (35% skip)")

# Reference vertical line at IQ2_S 2.50 bpw
ax1.axvline(2.50, color="#0284C7", linestyle="--", linewidth=1.0, alpha=0.55)
ax1.text(2.47, 23.25, "IQ2_S 2.50 bpw\nRAM-read wall", color="#0369A1", fontsize=7.8, ha="right", va="top")

# Clean callouts (zero overlap with legend!)
ax1.annotate("V3-3B-IQ2 34.5%\n(2.14b, -14.3% RAM)", xy=(2.143, 18.563), xytext=(1.96, 19.85),
             fontsize=7.5, color="#5B21B6", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.0))
ax1.annotate("Hot128-NF3\n(17.92, beats IQ2_S)", xy=(2.63, 17.915), xytext=(2.92, 19.15),
             fontsize=7.5, color="#B45309",
             arrowprops=dict(arrowstyle="->", color="#D97706", lw=0.9))
ax1.annotate("v2.6 T_SKIP\n(17.52, best B=1)", xy=(2.74, 17.520), xytext=(3.18, 17.85),
             fontsize=7.5, color="#047857", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9))
ax1.annotate("2-bit post-hoc\nThai collapse", xy=(2.65, 20.887), xytext=(3.05, 20.55),
             fontsize=7.5, color="#B91C1C", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#DC2626", lw=0.9))

ax1.set_title("A. Quality vs. Effective Read Bandwidth (57K Held-Out)")
ax1.set_xlabel("Effective MoE Read Bandwidth per Token (eff bpw, lower is better)")
ax1.set_ylabel("Thai Wikipedia 16K Perplexity (lower is better)")
ax1.set_xlim(1.90, 4.55)
ax1.set_ylim(16.9, 25.4)
ax1.grid(True, linestyle="-", alpha=0.8)
ax1.legend(loc="upper right", ncol=1, fontsize=7.6, framealpha=0.96, markerscale=0.85)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# ---------------------------------------------------------------------------
# Panel B: Exp 21 Single-Path Real-GGUF L4 Batch Scaling (Speedup vs Real IQ2_S)
# ---------------------------------------------------------------------------
batches = ["B=1", "B=4", "B=8", "B=16", "B=32"]
x = np.arange(len(batches))
w = 0.26

# Exact Exp 21 Layer-10 real vecdotq.cuh latencies (us)
iq2_us   = np.array([47.34, 120.10, 313.17, 672.97, 1270.05])
q4_us    = np.array([47.34,  96.19, 215.65, 500.75, 1072.98])
wup35_us = np.array([48.42, 115.54, 294.06, 574.40, 1136.28])
nf3_35   = np.array([64.51, 126.38, 234.68, 447.16,  969.76])

sp_q4    = iq2_us / q4_us
sp_wup35 = iq2_us / wup35_us
sp_nf3   = iq2_us / nf3_35

b1 = ax2.bar(x - w, sp_q4, width=w * 0.92, color="#64748B", label="Real Q4_K_S (vecdotq.cuh)")
b2 = ax2.bar(x,     sp_wup35, width=w * 0.92, color="#059669", label="Real W_up-Only IQ2 (35% skip)")
b3 = ax2.bar(x + w, sp_nf3, width=w * 0.92, color="#7C3AED", label="v3.0 Single-Path NF3-ALS (34.5% Dual-Skip)")

ax2.axhline(1.0, color="#0284C7", linestyle="--", linewidth=1.1, label="Real Dense IQ2_S Baseline (1.00x)")

for bars, col, bold in [(b1, "#334155", False), (b2, "#047857", False), (b3, "#5B21B6", True)]:
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}x",
                 ha="center", va="bottom", fontsize=6.9, color=col,
                 fontweight="bold" if bold else "normal")

ax2.set_title("B. Single-Path Real-GGUF Speedup on L4 (Exp 21, L10)")
ax2.set_xlabel("Batch Size (B=1 decode; B=4-32 MTP / prefill / serving)")
ax2.set_ylabel("Speedup vs. Real Dense IQ2_S (higher is better)")
ax2.set_xticks(x)
ax2.set_xticklabels(batches)
ax2.set_ylim(0.0, 2.08)
ax2.grid(True, axis="y", linestyle="-", alpha=0.8)
ax2.legend(loc="upper center", ncol=2, fontsize=7.3, framealpha=0.96)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("SubMoE-Splice v3.1: Training-Free 3-bit NF3-ALS Column-Major Dual-Skip (Qwen4-35B-A3B)",
             fontsize=11.5, fontweight="bold", y=0.97)

svg_path = os.path.join(REPO_ROOT, "assets", "dualskip_nf3_e2e.svg")
pdf_path = os.path.join(REPO_ROOT, "paper", "fig_dualskip_nf3.pdf")
fig.savefig(svg_path, format="svg")
fig.savefig(pdf_path, format="pdf")
print(f"Saved {svg_path} and {pdf_path}")
