#!/usr/bin/env python3
"""Generate 5 publication-grade, zero-overlap figures for SubMoE-Loop + Native Engram + W_deq QAT paper."""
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
    "font.size": 9.8,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
})

# =====================================================================
# Figure 1: Model Size (GB) vs Official 5-Task 1,255-Item Macro Avg (%)
# =====================================================================
fig, ax = plt.subplots(figsize=(9.8, 5.4))

ax.axvspan(5.4, 8.0, color="#E8F5E9", alpha=0.85, zorder=0)
ax.axvline(8.0, color="#2E7D32", linestyle="--", linewidth=1.6, zorder=1)
ax.text(6.65, 92.42, "8 GB GPU Fit Zone\n(< 8.00 GB GGUF)", color="#1B5E20",
        fontsize=8.6, fontweight="bold", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#2E7D32", alpha=0.94))

# (label, x, y, color, marker, size, xytext, ha)
points = [
    ("SubMoE-Loop <8 GB Flagship\n7.98 GB · 91.87% (@unlim 92.06%)\n#1 Micro: 88.21% / 88.61%", 7.978, 91.87, "#1565C0", "*", 330, (8.85, 92.22), "left"),
    ("Stage 3 BF16 @ 0.7\n7.98 + 2.17 GB RAM\n90.37% (@unlim 90.74%)", 7.978, 90.37, "#00897B", "s", 88, (8.95, 90.46), "left"),
    ("Stage 4 W_deq @ 1.0 (Winner Engram)\n7.98 + 2.17 GB RAM · 89.99% Macro\n#1 BFCL 89.67% · val_th -2.16%", 7.978, 89.99, "#00695C", "D", 115, (8.95, 89.88), "left"),
    ("S2v3-final 9.14 GB\nOFF (91.35%)", 9.139, 91.35, "#5C6BC0", "^", 98, (10.05, 91.50), "left"),
    ("Inkling-2-Mini Base\n9.14 GB (91.01%)", 9.139, 91.01, "#757575", "o", 92, (10.05, 90.96), "left"),
    ("Qwen4 IQ2_S\n13.39 GB (91.52%)", 13.39, 91.52, "#FB8C00", "o", 88, (13.65, 90.96), "center"),
    ("Qwen4 T2-Fast-v2\n15.28 GB (91.87%)", 15.28, 91.87, "#EF6C00", "o", 105, (15.65, 92.26), "center"),
    ("Qwen4 Q4_K_S (2.62x)\n20.92 GB · 91.87% (@unlim 92.13%)", 20.92, 91.87, "#BF360C", "P", 138, (19.55, 91.28), "center"),
]

# Horizontal tie line at 91.87%
ax.plot([7.978, 15.28, 20.92], [91.87, 91.87, 91.87],
        color="#1565C0", linestyle=":", linewidth=1.5, alpha=0.72, zorder=2)

# Clean arrow from Base -> Flagship
ax.annotate("", xy=(8.02, 91.82), xytext=(9.06, 91.06),
            arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1.7, connectionstyle="arc3,rad=0.22"),
            zorder=3)
ax.text(7.72, 91.25, "+0.86 pp Macro\n+7.33 pp BFCL\n-1.16 GB", color="#0D47A1",
        fontsize=7.9, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#90CAF9", alpha=0.88))

for lbl, x, y, col, mk, sz, (tx, ty), ha in points:
    ax.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.8, zorder=4)
    bold = ("Flagship" in lbl) or ("Q4_K_S" in lbl) or ("Stage 4" in lbl)
    color = "#0D47A1" if "Flagship" in lbl else ("#004D40" if "Stage 4" in lbl else "#222222")
    ax.annotate(
        lbl, xy=(x, y), xytext=(tx, ty), ha=ha, va="center",
        fontsize=8.0, fontweight="bold" if bold else "normal",
        color=color,
        arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.75, shrinkA=2, shrinkB=5),
    )

ax.set_xlim(5.4, 22.9)
ax.set_ylim(89.55, 92.60)
ax.set_xlabel("Model GGUF File Size (GB)")
ax.set_ylabel("Official 5-Task Macro Avg (%, 1,255 items @ budget=768)\n(BFCL 300 + IFEval 541 + HumanEval 164 + GSM8K 200 + Thai 50)")
ax.set_title("SubMoE-Loop (< 8 GB) Ties 2.62x Larger Qwen4 Q4_K_S on Official 1,255-Item Eval", pad=10)
ax.grid(True, linestyle="--", alpha=0.35)
fig.savefig(os.path.join(OUT, "fig1_pareto_size_vs_agent.png"))
plt.close(fig)

# =====================================================================
# Figure 2: Engram Progression on < 8 GB (K2 -> S3 BF16 -> S4 W_deq)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))
fig.subplots_adjust(wspace=0.30)

arms = [
    "OFF\n(Base)",
    "S1 K2\nL2+L5 @0.5",
    "S3 BF16\nL2+L5 @0.7",
    "S4 W_deq\nL2+L5 @1.0",
    "S1 ALL3\n3.26 GB",
]
x = np.arange(len(arms))

th16k = [0.0, -1.851, -2.559, -2.540, -3.718]
val_th = [0.0, -1.590, -1.897, -2.160, -2.705]
val_en = [0.0, -0.861, -1.491, -1.993, -1.594]

w = 0.25
ax1.bar(x - w, th16k, width=w, label="Thai 16K PPL Δ%", color="#00695C")
ax1.bar(x,     val_th, width=w, label="Wiki TH Val PPL Δ%", color="#26A69A")
ax1.bar(x + w, val_en, width=w, label="Wiki EN Val PPL Δ%", color="#80CBC4")
ax1.axhline(0, color="#444444", linewidth=0.8)
for xi, v in zip(x - w, th16k):
    if v != 0:
        ax1.text(xi, v - 0.10, f"{v:.2f}%", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#004D40")
ax1.text(3 + w + 0.06, -2.10, "-1.99%\n(#1 EN)", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#00695C")
ax1.set_xticks(x)
ax1.set_xticklabels(arms, fontsize=8.3)
ax1.set_ylim(-4.35, 0.45)
ax1.set_ylabel("Perplexity Change vs Engram OFF (%) — Lower is Better")
ax1.set_title("(a) < 8 GB Conditional Memory Knowledge Gain (PPL)")
ax1.legend(loc="lower left", fontsize=8.1, frameon=True)
ax1.grid(axis="y", linestyle="--", alpha=0.35)

# Right panel: 4 arms with full 514 + 1,255 benchmark metrics
arms_b = [
    "Standalone\n(OFF)",
    "Stage 1 K2\n(L2+L5 @0.5)",
    "Stage 3 BF16\n(L2+L5 @0.7)",
    "Stage 4 W_deq\n(L2+L5 @1.0)",
]
xb = np.arange(len(arms_b))
bfcl = [89.00, 86.67, 88.00, 89.67]
pooled514 = [92.02, 89.88, 90.86, 91.05]
micro1255 = [88.21, 85.98, 86.45, 86.77]
gsm8k = [96.50, 94.00, 96.00, 95.50]

ax2.plot(xb, bfcl, marker="o", markersize=7, linewidth=2.3, label="BFCL v3 (300)", color="#1565C0")
ax2.plot(xb, pooled514, marker="*", markersize=10, linewidth=2.4, linestyle="--", label="Pooled 514 (Agent+Code)", color="#00695C")
ax2.plot(xb, micro1255, marker="s", markersize=6.5, linewidth=2.0, label="Pooled 1,255 Micro (@768)", color="#7B1FA2")
ax2.plot(xb, gsm8k, marker="^", markersize=6.5, linewidth=1.9, label="GSM8K (200)", color="#E65100")
ax2.axhline(89.33, color="#BF360C", linestyle=":", linewidth=1.3, alpha=0.85, label="Qwen4 20.9 GB BFCL (89.33%)")

ax2.annotate("89.67% (#1 ALL-TIME!)\nBeats OFF & Qwen4 21GB",
             xy=(3, 89.67), xytext=(1.25, 92.65),
             fontsize=7.8, fontweight="bold", color="#0D47A1",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#E3F2FD", edgecolor="#1565C0", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1.2, connectionstyle="arc3,rad=-0.12"))
ax2.annotate("91.05% (#1 Engram)", xy=(3, 91.05), xytext=(2.05, 94.45),
             fontsize=7.9, fontweight="bold", color="#004D40",
             arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.1))
ax2.annotate("86.77% (#1 Engram @768)", xy=(3, 86.77), xytext=(1.45, 84.45),
             fontsize=7.7, fontweight="bold", color="#4A148C",
             arrowprops=dict(arrowstyle="->", color="#7B1FA2", lw=1.1))

ax2.set_xticks(xb)
ax2.set_xticklabels(arms_b, fontsize=8.4)
ax2.set_ylim(83.5, 100.3)
ax2.set_ylabel("Accuracy / Pass@1 (%)")
ax2.set_title("(b) < 8 GB Downstream Recovery via Gate Alignment & W_deq QAT")
ax2.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True)
ax2.grid(True, linestyle="--", alpha=0.35)

fig.suptitle("Engram Evolution on < 8 GB SubMoE-Loop: Post-Quantization W_deq Calibration Unlocks #1 BFCL (89.67%)",
             fontsize=11.5, fontweight="bold", y=1.01)
fig.savefig(os.path.join(OUT, "fig2_engram_layer_ablation.png"))
plt.close(fig)

# =====================================================================
# Figure 3: Single-GPU Active VRAM (MiB) & Steady Decode Speed (tok/s)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
fig.subplots_adjust(wspace=0.34)

cfgs = [
    "9.14 GB\nS2v3 OFF",
    "<8 GB\nOFF",
    "<8 GB +\nS4 W_deq",
    "<8 GB +\nALL3",
    "<8 GB +\ndspark",
]
vram = [8832, 7724, 7737, 7744, 8799]
speed_code = [86.98, 90.57, 88.13, 86.57, 102.31]
colors = ["#90A4AE", "#1565C0", "#00695C", "#26A69A", "#E65100"]
idx = np.arange(len(cfgs))

bars1 = ax1.bar(idx, vram, color=colors, width=0.56, edgecolor="white")
ax1.axhline(8192, color="#D32F2F", linestyle="--", linewidth=1.8, label="8 GB GPU Limit (8,192 MiB)")
for b, v in zip(bars1, vram):
    ax1.text(b.get_x() + b.get_width() / 2, v + 85, f"{v:,}\nMiB", ha="center", va="bottom",
             fontsize=8.2, fontweight="bold" if v < 8192 else "normal")
ax1.set_xticks(idx)
ax1.set_xticklabels(cfgs, fontsize=8.8)
ax1.set_ylim(6800, 9600)
ax1.set_ylabel("Active 1-GPU VRAM (MiB, -c 4096 Q4_0 KV)")
ax1.set_title("(a) RAM Engram Fits 8 GB (+13 MiB) vs dspark (+1.07 GiB)", pad=8)
ax1.legend(loc="upper center", fontsize=8.2, frameon=True)
ax1.grid(axis="y", linestyle="--", alpha=0.35)

bars2 = ax2.bar(idx, speed_code, color=colors, width=0.56, edgecolor="white")
for b, s in zip(bars2, speed_code):
    ax2.text(b.get_x() + b.get_width() / 2, s + 0.8, f"{s:.1f}\ntok/s", ha="center", va="bottom",
             fontsize=8.3, fontweight="bold")
ax2.text(4, 78.5, "Thai:\n85.7 t/s\n(-5.3%)", ha="center", va="center", fontsize=7.6,
         color="white", fontweight="bold")
ax2.set_xticks(idx)
ax2.set_xticklabels(cfgs, fontsize=8.8)
ax2.set_ylim(72, 109.5)
ax2.set_ylabel("Steady Code Decode Speed (tok/s, RX 9070 XT)")
ax2.set_title("(b) Engram Overhead 2.1%–3.8% vs dspark Tradeoff", pad=8)
ax2.grid(axis="y", linestyle="--", alpha=0.35)

fig.suptitle("Single-GPU Consumer Hardware Footprint: SubMoE-Loop (< 8 GB), W_deq RAM Engram & dspark",
             fontsize=11.6, fontweight="bold", y=1.01)
fig.savefig(os.path.join(OUT, "fig3_vram_and_speed_8gb.png"))
plt.close(fig)

# =====================================================================
# Figure 4: Smoking-Gun Proof — Stage 4 W_deq QAT vs BF16 Quantization Shift
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
fig.subplots_adjust(wspace=0.28)

steps = [0, 30, 60, 90, 120]
box_b_val = [0.4038, 0.4032, 0.4024, 0.4022, 0.4019]
wdeq_off = 0.4033

ax1.axhline(wdeq_off, color="#D32F2F", linestyle="--", linewidth=1.8, label="W_deq OFF Baseline (0.4033)")
ax1.axhspan(0.4013, wdeq_off, color="#E8F5E9", alpha=0.55, zorder=0)
ax1.axhspan(wdeq_off, 0.4044, color="#FFEBEE", alpha=0.55, zorder=0)
ax1.plot(steps, box_b_val, marker="o", markersize=8, linewidth=2.6, color="#00695C",
         label="Stage 4 W_deq QAT (10 MB Gate Only)", zorder=3)

ax1.annotate("BF16-trained S3 Gate:\n+0.0005 WORSE than OFF!\n(Quantization Shift Inversion)",
             xy=(0, 0.4038), xytext=(12, 0.40392),
             fontsize=7.8, fontweight="bold", color="#B71C1C",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#D32F2F", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#D32F2F", lw=1.2))
ax1.annotate("Step 120 ($2.80 H200):\n0.4019 (-0.0014 vs OFF!)\nth -4.25% · en -2.18% · th_qa -1.59%",
             xy=(120, 0.4019), xytext=(22, 0.40152),
             fontsize=7.8, fontweight="bold", color="#004D40",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#00695C", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.2))

ax1.text(23, 0.40292, "0.4032", fontsize=7.9, color="#004D40", fontweight="bold", ha="right")
ax1.text(63, 0.40252, "0.4024", fontsize=7.9, color="#004D40", fontweight="bold", ha="left")
ax1.text(93, 0.40232, "0.4022", fontsize=7.9, color="#004D40", fontweight="bold", ha="left")

ax1.set_xlim(-6, 128)
ax1.set_ylim(0.4013, 0.4044)
ax1.set_xticks(steps)
ax1.set_xlabel("Stage 4 W_deq Calibration Steps (194/194 Dequantized <8 GB Tensors)")
ax1.set_ylabel("Held-Out Box B Val NLL on W_deq (Lower is Better)")
ax1.set_title("(a) Direct Quantization-Shift Proof & Monotonic Recovery")
ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.8, frameon=True)
ax1.grid(True, linestyle="--", alpha=0.35)

# Right panel: Scale-Optimality Symmetry Proof (Stage 3 BF16 vs Stage 4 W_deq on real <8 GB llama.cpp)
labels = ["Stage 3 BF16\n@ scale=1.0", "Stage 3 BF16\n@ scale=0.7", "Stage 4 W_deq\n@ scale=1.0", "Stage 4 W_deq\n@ scale=0.7"]
x2 = np.arange(len(labels))
bfcl_s = [87.67, 88.00, 89.67, 88.00]
p514_s = [90.47, 90.86, 91.05, 90.27]

w2 = 0.34
b1 = ax2.bar(x2 - w2 / 2, bfcl_s, width=w2, label="BFCL v3 (300)", color=["#64B5F6", "#1976D2", "#0D47A1", "#90CAF9"])
b2 = ax2.bar(x2 + w2 / 2, p514_s, width=w2, label="Pooled 514 (Agent+Code)", color=["#80CBC4", "#26A69A", "#00695C", "#B2DFDB"])
ax2.axhline(89.00, color="#1565C0", linestyle=":", linewidth=1.3, label="Standalone <8 GB BFCL (89.00%)")
ax2.axvline(1.5, color="#888888", linestyle="--", linewidth=1.1, alpha=0.7)

for i, b in enumerate(b1):
    h = b.get_height()
    ax2.text(b.get_x() + b.get_width() / 2 - (0.04 if i == 2 else 0), h + 0.14, f"{h:.2f}%", ha="center", va="bottom",
             fontsize=7.3, fontweight="bold")
for b in b2:
    h = b.get_height()
    ax2.text(b.get_x() + b.get_width() / 2 + 0.02, h + 0.14, f"{h:.2f}%", ha="center", va="bottom",
             fontsize=7.3, fontweight="bold")

ax2.text(0.5, 92.60, "BF16 Gate:\nNeeds 0.7x Damping", ha="center", va="top", fontsize=8.1,
         fontweight="bold", color="#37474F",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECEFF1", edgecolor="#90A4AE"))
ax2.text(2.5, 92.60, "W_deq QAT Gate:\nNatively Peaks at 1.0x!", ha="center", va="top", fontsize=8.1,
         fontweight="bold", color="#004D40",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#E0F2F1", edgecolor="#00695C"))

ax2.set_xticks(x2)
ax2.set_xticklabels(labels, fontsize=8.3)
ax2.set_ylim(85.5, 93.2)
ax2.set_ylabel("Real < 8 GB llama.cpp Accuracy (%)")
ax2.set_title("(b) Symmetric Scale-Optimality Proof on 7.98 GB GGUF")
ax2.legend(loc="lower center", ncol=2, fontsize=7.6, frameon=True)
ax2.grid(axis="y", linestyle="--", alpha=0.35)

fig.suptitle("Post-Quantization W_deq Engram Gate Calibration Eliminates Quantization Scale Shift ($3.10 Total)",
             fontsize=11.4, fontweight="bold", y=1.01)
fig.savefig(os.path.join(OUT, "fig4_wdeq_qat_calibration.png"))
plt.close(fig)

# =====================================================================
# Figure 5: Real Filled-Context 4K-124K E2E Speed & 8 GB Loop-Aware Offload
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.22]})
fig.subplots_adjust(wspace=0.26)

# Panel (a): Real filled-context decode throughput across 4K -> 124K
ctx_labels = ["4K\n(0.8K tok)", "16K\n(15K tok)", "32K\n(30K tok)", "64K\n(60K tok)", "124K\n(118.5K tok)"]
xc = np.arange(len(ctx_labels))

tg_full_vk = [85.9, 84.2, 80.8, 76.3, 67.8]   # 12-16 GB RX 9070 XT Vulkan (-ub 512/1024, 100% GPU)
tg_8gb_vk  = [85.9, 84.2, 77.3, 62.5, 34.4]   # Strict <=8 GB RX 9070 XT Vulkan (Linux 8GB winners, outer-only)
tg_8gb_cu  = [66.4, 61.8, 51.3, 37.3, 28.5]   # Strict <=8 GB 2018 RTX 2080 Ti CUDA (Xeon DDR4, outer-only)

ax1.plot(xc, tg_full_vk, marker="o", markersize=7.5, linewidth=2.5, color="#1565C0",
         label="12–16 GB Full-GPU (RX 9070 XT VK, -ub 1024)")
ax1.plot(xc, tg_8gb_vk, marker="s", markersize=7.2, linewidth=2.4, color="#00695C",
         label="Strict ≤8 GB (RX 9070 XT VK + DDR5, Outer-Only)")
ax1.plot(xc, tg_8gb_cu, marker="^", markersize=7.5, linewidth=2.2, color="#E65100",
         label="Strict ≤8 GB (2018 RTX 2080 Ti CUDA + DDR4)")

# Highlight Windows WDDM 64K -ub 512 sweet spot (7,875 MiB, 53.5 t/s, 1,090 pp)
ax1.scatter([3], [53.5], marker="D", s=65, color="#26A69A", edgecolors="white", zorder=5)
ax1.annotate("WDDM 64K -ub 512:\n53.5 t/s · 1,090 pp\n(7,875 MiB)",
             xy=(2.94, 53.2), xytext=(0.45, 36.2),
             fontsize=7.4, fontweight="bold", color="#004D40",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#E0F2F1", edgecolor="#26A69A", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.1, connectionstyle="arc3,rad=0.14"))

# Key value labels (positioned with zero collisions)
for xi, v in zip(xc, tg_full_vk):
    ax1.text(xi, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0D47A1")
ax1.text(2, 77.3 - 3.0, "77.3", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#004D40")
ax1.text(3, 62.5 + 2.0, "62.5", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#004D40")
ax1.text(4.06, 36.8, "34.4\n(33.2 Eng.)", ha="left", va="bottom", fontsize=7.3, fontweight="bold", color="#004D40")
for xi, v in zip(xc, tg_8gb_cu):
    if xi == 2:
        ax1.text(xi, v + 2.1, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#BF360C")
    else:
        dy = -3.2 if xi < 4 else -3.8
        ax1.text(xi, v + dy, f"{v:.1f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#BF360C")

ax1.annotate("124K Full-GPU:\n67.8 t/s · 1,346 pp\n(10.5 GiB, Engram 66.7)",
             xy=(4, 67.8), xytext=(1.95, 92.2),
             fontsize=7.5, fontweight="bold", color="#0D47A1",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#E3F2FD", edgecolor="#1565C0", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1.1, connectionstyle="arc3,rad=-0.12"))

ax1.set_xticks(xc)
ax1.set_xticklabels(ctx_labels, fontsize=8.3)
ax1.set_xlim(-0.35, 4.65)
ax1.set_ylim(16, 105)
ax1.set_ylabel("Real Filled-Context Decode Speed (tok/s, Q4_0 KV)")
ax1.set_title("(a) Filled Context Scaling (4K → 124K) on 16 GB & Strict ≤8 GB", pad=8)
ax1.legend(loc="lower left", fontsize=7.3, frameon=True)
ax1.grid(True, linestyle="--", alpha=0.35)

# Panel (b): 124K (118,509-token) 8 GB Ablation — Loop-Aware Outer-Only vs Naive & -ub 512 Boost
ab_labels = [
    "VK Naive\n-ngl 16\n(ub256)",
    "VK Naive\nLoop L6–11\n(8.24G OOM)",
    "VK Outer-9\nub256 WDDM\n(7.55 GiB)",
    "VK Outer-9\nub512 8GB\n(7.86 GiB)",
    "CU Naive\nLoop L6–11\n(2080 Ti)",
    "CU Outer-6\nub256 WDDM\n(7.72 GiB)",
    "CU Outer-6\nub512 8GB\n(7.94 GiB)",
]
pp_vals = [164.8, 321.2, 405.1, 620.8, 158.2, 291.5, 383.7]
tg_vals = [8.1,   28.9,  34.1,  34.4,  21.5,  27.6,  28.5]
bar_cols = ["#B0BEC5", "#EF9A9A", "#26A69A", "#00695C", "#FFCC80", "#FB8C00", "#E65100"]
xb = np.arange(len(ab_labels))

bars = ax2.bar(xb, pp_vals, color=bar_cols, width=0.62, edgecolor="white")
ax2.axvline(3.5, color="#777777", linestyle="--", linewidth=1.1, alpha=0.75)

for i, (b, pp, tg) in enumerate(zip(bars, pp_vals, tg_vals)):
    ax2.text(b.get_x() + b.get_width() / 2, pp + 13,
             f"{pp:.0f} pp\n({tg:.1f} t/s)",
             ha="center", va="bottom", fontsize=7.3,
             fontweight="bold" if i in (2, 3, 5, 6) else "normal",
             color="#004D40" if i in (2, 3) else ("#BF360C" if i in (5, 6) else "#333333"))

ax2.annotate("4.21× decode vs -ngl 16\n+53.2% pp (-ub 512 vs 256)!",
             xy=(2.70, 610), xytext=(-0.15, 720),
             fontsize=7.7, fontweight="bold", color="#004D40",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#E0F2F1", edgecolor="#00695C", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.2, connectionstyle="arc3,rad=-0.10"))
ax2.annotate("+84.3% pp & +28.1% tg\nvs equal 6 loop layers!\n(+143% pp w/ -ub 512)",
             xy=(5.90, 445), xytext=(3.78, 595),
             fontsize=7.5, fontweight="bold", color="#BF360C",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF3E0", edgecolor="#E65100", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#E65100", lw=1.2, connectionstyle="arc3,rad=0.10"))

ax2.text(1.5, 845, "RX 9070 XT Vulkan + 9950X DDR5", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#004D40")
ax2.text(5.0, 845, "2018 RTX 2080 Ti CUDA + Xeon DDR4", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#BF360C")

ax2.set_xticks(xb)
ax2.set_xticklabels(ab_labels, fontsize=7.6)
ax2.set_ylim(0, 875)
ax2.set_ylabel("Real 118,509-Token Prefill Speed (pp tok/s; decode in parens)")
ax2.set_title("(b) Filled 124K (8 GB): Loop-Aware Offload & -ub 512 Speedups", pad=8)
ax2.grid(axis="y", linestyle="--", alpha=0.35)

fig.suptitle("End-to-End Filled 4K–124K Speed & Strict ≤8 GB Loop-Aware Offload (4.21× vs Naive -ngl, +53% via -ub 512)",
             fontsize=11.4, fontweight="bold", y=1.01)
fig.savefig(os.path.join(OUT, "fig5_e2e_64k_124k_8gb_speed.png"))
plt.close(fig)

print("REGENERATED 5 FINAL FIGURES OK:", sorted(os.listdir(OUT)))
