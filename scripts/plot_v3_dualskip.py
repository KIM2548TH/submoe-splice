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

# Exp 25 Single-Path Real-GGUF V3-3B-T2 curve: 0% (3.155b), 21.6% (2.695b), 34.5% (2.421b)
bpw_t2 = [3.155, 2.695, 2.421]
th_t2  = [18.026, 17.984, 18.129]
ax1.plot(bpw_t2, th_t2, "-^", color="#D97706", linewidth=2.0, markersize=6.8, zorder=7,
         label="Exp 25: Single-Path V3-3B-T2 (beats IQ2 EN+TH)")

# Reference vertical line at IQ2_S 2.50 bpw
ax1.axvline(2.50, color="#0284C7", linestyle="--", linewidth=1.0, alpha=0.55)
ax1.text(2.47, 23.25, "IQ2_S 2.50 bpw\nRAM-read wall", color="#0369A1", fontsize=7.8, ha="right", va="top")

# Clean callouts (zero overlap with legend!)
ax1.annotate("V3-3B-IQ2 34.5%\n(2.14b, -14.3% RAM)", xy=(2.143, 18.563), xytext=(1.94, 20.05),
             fontsize=7.4, color="#5B21B6", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.0))
ax1.annotate("V3-3B-T2 21.6%\n(2.70b, TH 17.98 < IQ2)", xy=(2.695, 17.984), xytext=(2.95, 19.30),
             fontsize=7.4, color="#B45309", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#D97706", lw=0.9))
ax1.annotate("v2.6 T_SKIP\n(17.52, quality best)", xy=(2.74, 17.520), xytext=(3.32, 17.75),
             fontsize=7.4, color="#047857", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9))
ax1.annotate("2-bit post-hoc\nThai collapse", xy=(2.65, 20.887), xytext=(3.05, 20.70),
             fontsize=7.4, color="#B91C1C", fontweight="bold",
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
# Panel B: Exp 25b v3.2 Zero-Memset Dynamic-SplitN Speedup vs Real Dense Q4_K_S
# (All methods with fair pre-allocated workspaces; Cold-L2 40L at B=1 + L10 B=4..32)
# ---------------------------------------------------------------------------
batches = ["B=1\n(40L)", "B=1\n(L10)", "B=4", "B=8", "B=16", "B=32"]
x = np.arange(len(batches))
w = 0.25

# Exact Exp 25b fair pre-allocated workspace latencies (ms for 40L, us for L10)
q4_t    = np.array([2.612, 32.32, 186.16, 448.54, 866.65, 1931.63])
iq2_t   = np.array([2.126, 39.44, 160.42, 379.04, 848.55, 1615.07])
wup35_t = np.array([2.198, 37.57, 152.93, 356.74, 785.66, 1493.91])
# Best v3.2 NF3 35%: 40L sp16=2.075ms (sp8=2.101ms); L10 B=1 sp8=30.78us; B=4..32 V3-3B-T2 dynamic Split-N
v32_t   = np.array([2.075, 30.78, 114.26, 290.03, 712.50, 1360.77])

sp_iq2   = q4_t / iq2_t
sp_wup35 = q4_t / wup35_t
sp_v32   = q4_t / v32_t

b1 = ax2.bar(x - w, sp_iq2, width=w * 0.92, color="#0284C7", label="Real Dense IQ2_S (_ws)")
b2 = ax2.bar(x,     sp_wup35, width=w * 0.92, color="#059669", label="Real W_up-Only 35% (_ws)")
b3 = ax2.bar(x + w, sp_v32, width=w * 0.92, color="#7C3AED", label="v3.2 NF3 Dynamic-SplitN 35% (_ws)")

ax2.axhline(1.0, color="#475569", linestyle="--", linewidth=1.1, label="Real Dense Q4_K_S Baseline (1.00x)")

for bars, col, bold in [(b1, "#0369A1", False), (b2, "#047857", False), (b3, "#5B21B6", True)]:
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}x",
                 ha="center", va="bottom", fontsize=6.6, color=col,
                 fontweight="bold" if bold else "normal")

ax2.set_title("B. v3.2 Fair-Workspace Speedup vs. Real Q4_K_S (Exp 25b)")
ax2.set_xlabel("Batch Size (B<=32 Dual-Skip; B>32 auto-dispatches Dense GEMM)")
ax2.set_ylabel("Speedup vs. Real Dense Q4_K_S (higher is better)")
ax2.set_xticks(x)
ax2.set_xticklabels(batches)
ax2.set_ylim(0.0, 2.08)
ax2.grid(True, axis="y", linestyle="-", alpha=0.8)
ax2.legend(loc="upper center", ncol=2, fontsize=7.1, framealpha=0.96)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("SubMoE-Splice v3.2: Training-Free 3-bit NF3-ALS Dual-Skip Winning from B=1 to B=32 (L4)",
             fontsize=11.3, fontweight="bold", y=0.97)

svg_path = os.path.join(REPO_ROOT, "assets", "dualskip_nf3_e2e.svg")
pdf_path = os.path.join(REPO_ROOT, "paper", "fig_dualskip_nf3.pdf")
fig.savefig(svg_path, format="svg")
fig.savefig(pdf_path, format="pdf")
print(f"Saved {svg_path} and {pdf_path}")
