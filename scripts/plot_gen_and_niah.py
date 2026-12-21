#!/usr/bin/env python3
"""Generate publication-grade 2-panel vector figure (SVG + PDF) for Exp 23 (124K NIAH) & Exp 24/24b (Qwen3-30B-A3B)."""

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
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.6,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#CCCCCC",
    "grid.color": "#E2E6EC",
    "grid.linewidth": 0.7,
    "figure.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), dpi=300)
fig.subplots_adjust(wspace=0.25, left=0.065, right=0.985, top=0.85, bottom=0.16)

# ---------------------------------------------------------------------------
# Panel A: Exp 24 + 24b Cross-Architecture Generalization on Qwen3-30B-A3B (48L x 128E)
# ---------------------------------------------------------------------------
labels_a = [
    "Q4_K_S\n(4.54b)",
    "T_SKIP\n(2.82b)",
    "Hyb-22%\n(2.65b)",
    "Hyb-35%\n(2.36b)",
    "A3 Row\n(2.80b)",
    "IQ2_XXS\n(2.58b)",
    "Q2_K\n(2.90b)",
]
en_ppls = [10.571, 10.648, 10.771, 10.823, 11.048, 11.441, 11.446]
colors_a = ["#475569", "#059669", "#7C3AED", "#9333EA", "#D97706", "#0284C7", "#64748B"]

xa = np.arange(len(labels_a))
bars_a = ax1.bar(xa, en_ppls, width=0.62, color=colors_a, edgecolor="#1E293B", linewidth=0.5)
ax1.axhline(10.396, color="#0F172A", linestyle=":", linewidth=1.1, label="BF16 Ground Truth (10.396)")
ax1.axhline(11.441, color="#0284C7", linestyle="--", linewidth=1.0, alpha=0.65, label="Official UD-IQ2_XXS (11.441)")

for bar, val, idx in zip(bars_a, en_ppls, range(len(en_ppls))):
    bold = idx in (1, 2, 3)
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.035, f"{val:.2f}",
             ha="center", va="bottom", fontsize=7.6,
             fontweight="bold" if bold else "normal",
             color="#1E293B")

ax1.annotate("91.1% gap closed\nvs IQ2_XXS -> Q4", xy=(1, 10.648), xytext=(1.35, 11.66),
             fontsize=7.3, color="#047857", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9))
ax1.annotate("Top-8 outlier Col-Q4_0\nrescues naive NF3 (333 -> 10.77)", xy=(2.5, 10.823), xytext=(3.15, 11.78),
             fontsize=7.1, color="#5B21B6", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=0.9))

ax1.set_title("A. Second MoE Family: Qwen3-30B-A3B (Exp 24/24b)")
ax1.set_ylabel("EN WikiText-2 24K Perplexity (lower is better)")
ax1.set_xticks(xa)
ax1.set_xticklabels(labels_a, fontsize=7.5)
ax1.set_ylim(10.1, 12.15)
ax1.grid(True, axis="y", linestyle="-", alpha=0.8)
ax1.legend(loc="upper left", fontsize=7.3, framealpha=0.95)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# ---------------------------------------------------------------------------
# Panel B: Exp 23 Bilingual 124K Needle-in-a-Haystack Recall (Qwen4-35B-A3B)
# ---------------------------------------------------------------------------
ctx_labels = ["32K Context", "64K Context", "124K Context", "Overall\n(9 Probes)"]
xb = np.arange(len(ctx_labels))
w = 0.165

q4_niah   = [100.0, 100.0,  66.7,  88.9]
iq2_niah  = [ 66.7,  66.7,  16.7,  50.0]
tskp_niah = [100.0, 100.0,  33.3,  77.8]
nf22_niah = [100.0,  83.3, 100.0,  94.4]
nf35_niah = [100.0, 100.0, 100.0, 100.0]

m0 = ax2.bar(xb - 2 * w, q4_niah,   width=w * 0.92, color="#475569", label="Q4_K_S (4.33b, Macro 75.3%)")
m1 = ax2.bar(xb - 1 * w, iq2_niah,  width=w * 0.92, color="#0284C7", label="IQ2_S (2.50b, p=0.027 vs Q4)")
m2 = ax2.bar(xb + 0 * w, tskp_niah, width=w * 0.92, color="#059669", label="v2.6 T_SKIP (2.76b, p=0.023)")
m3 = ax2.bar(xb + 1 * w, nf22_niah, width=w * 0.92, color="#D97706", label="v3.2 NF3 22% (2.70b, p=0.117 ns)")
m4 = ax2.bar(xb + 2 * w, nf35_niah, width=w * 0.92, color="#7C3AED", label="v3.2 NF3 35% (2.42b, p=0.061 ns)")

for bars, col, bold in [
    (m0, "#334155", False),
    (m1, "#0369A1", False),
    (m2, "#047857", False),
    (m3, "#B45309", True),
    (m4, "#5B21B6", True),
]:
    for bar in bars:
        h = bar.get_height()
        lbl = f"{h:.0f}%" if h in (100.0, 50.0) else f"{h:.1f}%"
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, lbl,
                 ha="center", va="bottom", fontsize=6.0, color=col,
                 fontweight="bold" if bold else "normal", rotation=90)

ax2.set_title("B. Bilingual EN+Thai 124K NIAH Recall (Exp 23)")
ax2.set_ylabel("Exact Bilingual Recall % (higher is better)")
ax2.set_xticks(xb)
ax2.set_xticklabels(ctx_labels, fontsize=8.3)
ax2.set_ylim(0, 146)
ax2.grid(True, axis="y", linestyle="-", alpha=0.8)
ax2.legend(loc="upper center", ncol=2, fontsize=6.6, framealpha=0.96)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("SubMoE-Splice v3.3: Cross-Architecture Generalization (Qwen3-30B-A3B) & 124K Bilingual NIAH (Qwen4-35B-A3B)",
             fontsize=10.8, fontweight="bold", y=0.97)

svg_path = os.path.join(REPO_ROOT, "assets", "generalization_and_124k_niah.svg")
pdf_path = os.path.join(REPO_ROOT, "paper", "fig_gen_niah.pdf")
fig.savefig(svg_path, format="svg")
fig.savefig(pdf_path, format="pdf")
print(f"Saved {svg_path} and {pdf_path}")
