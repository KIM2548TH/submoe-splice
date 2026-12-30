#!/usr/bin/env python3
"""Generate publication-grade, zero-overlap v2 figures for SubMoE-Inkling v2 paper."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.4,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
})

# =====================================================================
# Figure 6: v2 Sparse-Gate Engram Progression (Full 1,505) & Real 4 GB Laptop
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.1), gridspec_kw={"width_ratios": [1.38, 1.0]})
fig.subplots_adjust(wspace=0.28)

metrics = ["Thai Exam\n(250)", "Thai Agent\n(50)", "BFCL v3\n(300)", "GSM8K\n(200)", "HumanEval+\n(164)", "IFEval\n(541)"]
x = np.arange(len(metrics))
w = 0.19

off_vals  = [73.20, 96.00, 89.00, 96.50, 87.80, 81.52]
v1_vals   = [68.00, 92.00, 89.67, 95.50, 87.20, 79.48]
t0_vals   = [72.80, 92.00, 86.33, 94.50, 87.80, 74.68]
v2_vals   = [74.00, 98.00, 89.00, 96.00, 88.41, 74.12]

ax1.bar(x - 1.5*w, off_vals, width=w, label="Standalone OFF (7.98 GB)", color="#546E7A")
ax1.bar(x - 0.5*w, v1_vals,  width=w, label="v1 Scratch Engram (+2.17 GB)", color="#B0BEC5")
ax1.bar(x + 0.5*w, t0_vals,  width=w, label="v2 Qwen4-Graft KL (τ=0.00)", color="#4DB6AC")
ax1.bar(x + 1.5*w, v2_vals,  width=w, label="v2 Flagship + Soft-Thresh (τ*=0.25)", color="#00695C", edgecolor="#003D33", linewidth=0.7)

# Teacher Qwen4 reference marker on Thai Exam 250 (80.0%)
ax1.hlines(80.0, -0.44, 0.44, colors="#BF360C", linestyles="--", linewidth=1.7, label="Qwen4-35B Q4_K_S (20.9 GB) Ref")

for xi, v in zip(x + 1.5*w, v2_vals):
    ax1.text(xi, v + 0.65, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#004D40")

ax1.annotate("+6.0 pp vs v1\n(+0.8 vs OFF)", xy=(0 + 1.5*w, 76.2), xytext=(0.25, 86.5),
             fontsize=7.3, fontweight="bold", color="#004D40", ha="center",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#E0F2F1", edgecolor="#00695C", alpha=0.96),
             arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.0))
ax1.annotate("98.0% (#1! Beats Qwen4)", xy=(1 + 1.5*w, 100.3), xytext=(1.45, 105.5),
             fontsize=7.3, fontweight="bold", color="#004D40", ha="center",
             arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.0))
ax1.annotate("p=1.0 tie OFF\n(+2.7 vs τ=0)", xy=(2 + 1.5*w, 91.2), xytext=(2.48, 100.8),
             fontsize=7.2, fontweight="bold", color="#0D47A1", ha="center",
             arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1.0))
ax1.annotate("Honest gap:\n-7.4 pp vs OFF", xy=(5 + 1.5*w, 76.2), xytext=(5.05, 92.5),
             fontsize=7.2, fontweight="bold", color="#B71C1C", ha="center",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFEBEE", edgecolor="#C62828", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.0))

ax1.set_xticks(x)
ax1.set_xticklabels(metrics, fontsize=8.3)
ax1.set_xlim(-0.58, 5.62)
ax1.set_ylim(60, 110)
ax1.set_ylabel("Official Deterministic Accuracy / Pass@1 (%)")
ax1.set_title("(a) Full 1,505-Item Progression: v1 → v2 KL → τ*=0.25")
ax1.legend(loc="lower left", fontsize=7.1, ncol=2, frameon=True, framealpha=0.95)
ax1.grid(axis="y", linestyle="--", alpha=0.35)

# Panel (b): Real 4 GB Consumer Laptop (RTX 3050 Ti CUDA0 P0 6000 MHz ~59.3W)
ctxs = ["16K Context\n(cache 1750 MiB)", "64K Context\n(cache 1200 MiB)"]
xc = np.arange(len(ctxs))
wb = 0.27
gap = 0.03
tg_off = [31.41, 28.76]
tg_v2  = [30.52, 27.87]
vram_off = [3666, 3834]
vram_v2  = [3676, 3844]

ax2.bar(xc - wb/2 - gap, tg_off, width=wb, label="Standalone OFF (7.98 GB)", color="#1565C0")
ax2.bar(xc + wb/2 + gap, tg_v2,  width=wb, label="+ v2 Engram 2.17 GB RAM (τ*=0.25)", color="#00897B")

for i in range(2):
    ax2.text(xc[i] - wb/2 - gap - 0.02, tg_off[i] + 0.6, f"{tg_off[i]:.2f} t/s\n({vram_off[i]} MiB)",
             ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0D47A1")
    diff_pct = (tg_v2[i] - tg_off[i]) / tg_off[i] * 100.0
    ax2.text(xc[i] + wb/2 + gap + 0.04, tg_v2[i] + 0.6, f"{tg_v2[i]:.2f} t/s\n({vram_v2[i]} MiB)\n[{diff_pct:.1f}%, +10 MiB]",
             ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#004D40")

ax2.set_xticks(xc)
ax2.set_xticklabels(ctxs, fontsize=8.8)
ax2.set_xlim(-0.55, 1.58)
ax2.set_ylim(0, 44.0)
ax2.set_ylabel("Steady Decode Throughput (tok/s, CUDA P0)")
ax2.set_title("(b) Real 4 GB Laptop (RTX 3050 Ti, CUDA b13385)")
ax2.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.95)
ax2.grid(axis="y", linestyle="--", alpha=0.35)

ax2.text(0.51, 40.6, "0 MiB GPU Table VRAM · +10 MiB Q-Gate · -2.8% to -3.1% Latency\nMultilingual ZH/JA/EU PPL drift: +0.08% / -0.07% / -0.15%",
         ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1B5E20",
         bbox=dict(boxstyle="round,pad=0.30", facecolor="#E8F5E9", edgecolor="#2E7D32", alpha=0.95))

fig.suptitle("SubMoE-Inkling v2: Cross-Tokenizer Qwen4-FP8 Engram + 2-Op GGML Soft-Thresholding (τ*=0.25)",
             fontsize=11.3, fontweight="bold", y=1.02)
fig.savefig(os.path.join(OUT, "fig6_v2_sparse_gate_and_thai.png"))
plt.close(fig)

# =====================================================================
# Figure 7: Arithmetic Clique Collapse & Looped Sigmoid-Router KD (Quick 220)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.05, 1.35]})
fig.subplots_adjust(wspace=0.26)

# Panel (a): Controlled Ablation of Arithmetic Clique Collapse
arms_m = ["Unpruned\nQ2XL+S2Attn\n(K=128)", "5P No-Math\nK=108\n(-15.6%)", "5P No-Math\nK=104\n(-18.8%)", "6P Fix\nK=108\n(-15.6%)", "6P + RKD\nK=104\n(-18.8%)"]
xm = np.arange(len(arms_m))
gsm_vals = [96.88, 37.50, 50.00, 100.00, 100.00]
pt_arith = [100.0, 0.0, 0.0, 100.0, 100.0]

wm = 0.34
ax1.bar(xm - wm/2, gsm_vals, width=wm, label="Real llama-server GSM32 (%)", color=["#546E7A", "#C62828", "#E53935", "#2E7D32", "#1565C0"])
ax1.bar(xm + wm/2, pt_arith, width=wm, label="Pure FP16 PyTorch Arith 8/8 (%)", color="#FFB300", alpha=0.88, edgecolor="#E65100", linewidth=0.7)

for i in range(len(arms_m)):
    ax1.text(xm[i] - wm/2 - 0.03, gsm_vals[i] + 1.4, f"{gsm_vals[i]:.0f}%" if gsm_vals[i] == 100.0 else f"{gsm_vals[i]:.1f}%",
             ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.text(xm[i] + wm/2 + 0.04, pt_arith[i] + 1.4, f"{int(pt_arith[i]/12.5)}/8",
             ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#BF360C")

ax1.annotate("45–50% single-layer\nmath routing mass\ndeleted (0/8 arith!)",
             xy=(1.5, 52), xytext=(1.55, 76),
             fontsize=7.4, fontweight="bold", color="#B71C1C", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFEBEE", edgecolor="#C62828", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.1))
ax1.text(3.48, 113.0, "Full GSM8K-200 = 97.50%\n(beats OFF 96.5% & Qwen4 97.0%!)",
         ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1B5E20",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F5E9", edgecolor="#2E7D32", alpha=0.95))

ax1.set_xticks(xm)
ax1.set_xticklabels(arms_m, fontsize=7.9)
ax1.set_ylim(0, 122)
ax1.set_ylabel("Accuracy (%)")
ax1.set_title("(a) Discovery & Cure of Arithmetic Clique Collapse")
ax1.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.95)
ax1.grid(axis="y", linestyle="--", alpha=0.35)

# Panel (b): Size vs Quick 220 Macro5 — Looped Sigmoid-Router KD Breakthrough
ax2.axvspan(6.8, 8.0, color="#E8F5E9", alpha=0.72, zorder=0)
ax2.axvline(8.0, color="#2E7D32", linestyle="--", linewidth=1.4, zorder=1)
ax2.text(7.20, 92.70, "8 GB GPU Zone\n(< 8.0 GB GGUF)", fontsize=7.7, fontweight="bold", color="#1B5E20", ha="center",
         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#2E7D32", alpha=0.94))

pts = [
    ("v2-Lite-K104-RouterKD (OFF)\n7.65 GB · 7,413 MiB · 91.87%\n(Stock llama.cpp, -18.8% exp!)", 7.654, 91.87, "#1565C0", "*", 320, (8.20, 92.45), "left", True),
    ("v2-UltraLite-K96-RouterKD (OFF)\n7.16 GB · 6,941 MiB · 90.17%\n(-25% exp, IF48 89.6%!)", 7.160, 90.17, "#00897B", "D", 115, (6.89, 87.25), "left", True),
    ("V2-Flagship + Engram τ*=0.25\n7.98+2.17G · 91.75% (Th48 83.3%)", 7.978, 91.75, "#00695C", "^", 105, (8.22, 91.55), "left", False),
    ("Standalone v1 (OFF)\n7.98 GB · 91.25%", 7.978, 91.25, "#37474F", "o", 95, (8.22, 90.85), "left", False),
    ("OneShot K108 (ON τ*=0.25)\n7.90+2.17G · 90.04%", 7.902, 90.04, "#6A1B9A", "s", 85, (8.22, 90.02), "left", False),
    ("K104-RouterKD (ON τ*=0.25)\n7.65+2.17G · 89.37% (Th48 81.3%)", 7.654, 89.37, "#0277BD", "s", 82, (8.22, 88.95), "left", False),
    ("OneShot K108 (OFF, No RKD)\n7.90 GB · 87.46%", 7.902, 87.46, "#C62828", "x", 95, (8.20, 87.46), "left", False),
    ("Inkling Base UD-Q2_K_XL\n9.14 GB · 89.50%", 9.139, 89.50, "#757575", "P", 95, (8.80, 86.65), "center", False),
]

# Clean curved arrow bowing cleanly to the left of x=7.902 -> x=7.654 without touching K96 text
ax2.annotate("", xy=(7.654, 91.74), xytext=(7.902, 87.62),
             arrowprops=dict(arrowstyle="->", color="#1565C0", lw=2.0, connectionstyle="arc3,rad=-0.22"), zorder=3)
ax2.text(7.57, 90.95, "+4.41 pp via\nSigmoid\nRouter KD\n(16 steps!)", fontsize=7.4, fontweight="bold", color="#0D47A1", ha="right",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#E3F2FD", edgecolor="#1565C0", alpha=0.96))

for lbl, x0, y0, col, mk, sz, (tx, ty), ha, bold in pts:
    if mk == "x":
        ax2.scatter(x0, y0, c=col, marker=mk, s=sz, linewidths=2.2, zorder=5)
    else:
        ax2.scatter(x0, y0, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.8, zorder=5)
    ax2.annotate(
        lbl, xy=(x0, y0), xytext=(tx, ty), ha=ha, va="center",
        fontsize=7.3, fontweight="bold" if bold else "normal",
        color="#0D47A1" if "K104-RouterKD (OFF)" in lbl else ("#004D40" if "K96-RouterKD (OFF)" in lbl else "#222222"),
        arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.75, shrinkA=2, shrinkB=5),
    )

ax2.set_xlim(6.85, 9.52)
ax2.set_ylim(86.1, 93.25)
ax2.set_xlabel("Model GGUF Size (GB)")
ax2.set_ylabel("Stratified Quick-220 Macro5 Avg (%)")
ax2.set_title("(b) Looped Sigmoid-Router KD Rescues Standalone Pruned MoEs")
ax2.grid(True, linestyle="--", alpha=0.35)

fig.suptitle("Engram-Conditioned Redundancy Pruning (ECRP): Arithmetic Clique Discovery & Looped Sigmoid-Router KD",
             fontsize=11.3, fontweight="bold", y=1.02)
fig.savefig(os.path.join(OUT, "fig7_ecrp_math_clique_and_router_kd.png"))
plt.close(fig)
print("Regenerated clean fig6 and fig7!")
