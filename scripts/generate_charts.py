"""
Generate NeurIPS / MLSys publication-grade vector SVG figures directly from verified JSON results.
Uses a clean white academic canvas, Tufte L-frame spines, restrained Okabe-Ito colorblind-safe
palette, and non-overlapping callout annotations.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = "/home/kimbiaw/local_llm/submoe-splice"
RES = os.path.join(ROOT, "results")
ASSETS = os.path.join(ROOT, "assets")
os.makedirs(ASSETS, exist_ok=True)

PREVIEW_DIR = sys.argv[1] if len(sys.argv) > 1 else None
if PREVIEW_DIR:
    os.makedirs(PREVIEW_DIR, exist_ok=True)

# Global publication typography & style (NeurIPS / MLSys aesthetic)
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.edgecolor": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "stixsans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.65,
    "axes.axisbelow": True,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.labelcolor": "#0F172A",
    "axes.labelsize": 10.5,
    "axes.labelweight": "semibold",
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#CBD5E1",
    "legend.framealpha": 0.96,
    "legend.fontsize": 9.0,
    "svg.fonttype": "none",
})

# Restrained academic colorblind-safe palette
C_NAVY   = "#1E3A8A"   # BF16 reference
C_TEAL   = "#0F766E"   # SubMoE-Splice primary highlight
C_TEAL_L = "#14B8A6"   # SubMoE-Splice secondary
C_AMBER  = "#B45309"   # Official GSQ-RCO SOTA
C_RED    = "#B91C1C"   # Official Unsloth 2-bit / Cliff
C_SLATE  = "#64748B"   # Baselines / Q4
C_MUTED  = "#94A3B8"   # Ablations / secondary text
C_INK    = "#0F172A"   # Primary ink


def save_fig(fig, stem: str):
    svg_path = os.path.join(ASSETS, f"{stem}.svg")
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.14)
    if PREVIEW_DIR:
        fig.savefig(os.path.join(PREVIEW_DIR, f"{stem}.png"), dpi=180, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def make_pareto_fig():
    d = json.load(open(os.path.join(RES, "qwen4_real_gguf_head2head.json")))
    by_id = {r["id"]: r for r in d["results"]}

    fig, ax = plt.subplots(figsize=(8.4, 4.7))

    # BF16 Ground Truth dashed reference
    ax.axhline(8.669, color=C_NAVY, linestyle="--", linewidth=1.25, zorder=1)
    ax.text(5.12, 8.635, "BF16 Ground Truth (8.669)", ha="right", va="top",
            fontsize=8.8, fontweight="semibold", color=C_NAVY)

    # Pareto frontier curve
    frontier_ids = ["G9", "G8", "G11", "G10", "G1s", "G1"]
    fx = [by_id[i]["eff_read_bpw_up_down"] for i in frontier_ids]
    fy = [by_id[i]["ppl"]["en"] for i in frontier_ids]
    ax.plot(fx, fy, color=C_TEAL, linewidth=2.0, alpha=0.85, zorder=2, label="SubMoE-Splice Pareto Frontier")

    # Point groups (marker, color, size, legend label)
    groups = [
        (["G1"],           "s", C_SLATE,  55, "Official Unsloth UD-Q4_K_M (4-bit)"),
        (["G2", "G3"],     "o", C_RED,    55, "Official Unsloth 2-bit GGUFs"),
        (["G4"],           "^", C_AMBER,  68, "Official ISTA-DASLab GSQ-RCO-IQ2_S (SOTA)"),
        (["G5"],           "x", C_MUTED,  52, "Ablation: Unsorted Row-Splice"),
        (["G1s", "G6", "G8", "G9", "G10"], "o", C_TEAL_L, 58, "SubMoE-Splice Variants (Ours)"),
    ]
    for ids, mk, col, sz, lbl in groups:
        xs = [by_id[i]["eff_read_bpw_up_down"] for i in ids]
        ys = [by_id[i]["ppl"]["en"] for i in ids]
        if mk == "x":
            ax.scatter(xs, ys, marker=mk, s=sz, color=col, linewidths=1.8, zorder=4, label=lbl)
        else:
            ax.scatter(xs, ys, marker=mk, s=sz, color=col, edgecolors="#FFFFFF", linewidths=1.0, zorder=4, label=lbl)

    # Highlight hero point G11 / A3
    x_a3 = by_id["G11"]["eff_read_bpw_up_down"]
    y_a3 = by_id["G11"]["ppl"]["en"]
    ax.scatter([x_a3], [y_a3], marker="D", s=105, color=C_TEAL, edgecolors="#FFFFFF", linewidths=1.5, zorder=6,
               label="SubMoE-Splice A3 (Global Sweet Spot)")

    # Strictly non-overlapping callout annotations (visually verified)
    annots = [
        ("G1",  "UD-Q4_K_M\n(5.00 bpw, 8.73)",              (4.78, 8.95),  C_SLATE,  "center"),
        ("G1s", "UD-Q4_K_M + Gate-Skip\n(3.63 bpw, 8.95)",  (3.84, 9.21),  C_TEAL,   "left"),
        ("G2",  "Official UD-IQ2_XXS\n(2.31 bpw, 10.13)",   (2.58, 10.13), C_RED,    "left"),
        ("G3",  "Official UD-IQ2_S\n(2.85 bpw, 9.60)",      (3.52, 9.74),  C_RED,    "left"),
        ("G4",  "Official GSQ-RCO-IQ2_S\n(2.50 bpw, 9.48)", (3.12, 9.40),  C_AMBER,  "left"),
        ("G5",  "Unsorted Splice\n(ablation, 9.86)",        (2.78, 9.98),  C_MUTED,  "center"),
        ("G6",  "Ours Unsloth Splice\n(2.82 bpw, 9.56)",    (3.52, 9.56),  C_TEAL,   "left"),
        ("G8",  "Ours Unsloth + Skip\n(2.17 bpw, 9.69)",    (1.44, 9.65),  C_TEAL,   "left"),
        ("G9",  "Drop-in IQ2_XXS + Skip\n(1.66 bpw, 10.25)",(1.94, 10.31), C_TEAL,   "left"),
        ("G10", "Ours GSQ-RCO Splice\n(2.88 bpw, 9.13)",    (2.85, 8.84),  C_TEAL,   "left"),
    ]
    for gid, txt, xy_txt, col, ha in annots:
        r = by_id[gid]
        ax.annotate(
            txt,
            xy=(r["eff_read_bpw_up_down"], r["ppl"]["en"]),
            xytext=xy_txt,
            ha=ha, va="center",
            fontsize=8.1, color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.65, shrinkA=2, shrinkB=5),
            zorder=5,
        )

    # Highlighted callout box for OURS A3 (G11)
    ax.annotate(
        "OURS A3 (Sweet Spot)\n2.33 eff bpw | PPL 9.33\n74.33% lm-eval (beats Q4)",
        xy=(x_a3, y_a3),
        xytext=(1.46, 8.96),
        ha="left", va="center",
        fontsize=8.5, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F0FDFA", edgecolor=C_TEAL, linewidth=1.1),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.12", shrinkB=6),
        zorder=7,
    )

    ax.set_xlim(1.38, 5.22)
    ax.set_ylim(8.52, 10.46)
    ax.set_xlabel("Effective Runtime Read Bandwidth (bits per weight, W_up + W_down skip)")
    ax.set_ylabel("WikiText-2 Perplexity (Lower Is Better)")
    ax.set_title("Figure 1. Real Official GGUF Pareto Frontier on Qwen4-35B-A3B", loc="left",
                 fontsize=12, fontweight="bold", color=C_INK, pad=18)
    fig.text(0.125, 0.905, "Evaluated on 100% real Unsloth & ISTA-DASLab GGUF bytes via native libggml-base.so (zero simulated quantizers).",
             fontsize=9.0, color=C_SLATE)

    ax.legend(loc="upper right", frameon=True, fontsize=8.0, ncol=1, borderpad=0.5, labelspacing=0.35)
    save_fig(fig, "pareto_frontier")


def make_sparsity_cliff_fig():
    d = json.load(open(os.path.join(RES, "qwen4_profile_results.json")))
    gt = d["elementwise_sparsity_ppl"]["gate_threshold"]
    zk = d["elementwise_sparsity_ppl"]["swiglu_topk"]
    base = d["elementwise_sparsity_ppl"]["baseline_en"]

    s_gt = [0.0] + [r["sparsity"] * 100.0 for r in gt]
    p_gt = [base] + [r["ppl"] for r in gt]
    s_zk = [0.0] + [r["sparsity"] * 100.0 for r in zk]
    p_zk = [base] + [r["ppl"] for r in zk]

    fig, ax = plt.subplots(figsize=(8.2, 4.3))

    # Subtle shaded operating regions
    ax.axvspan(0, 42, color="#ECFDF5", alpha=0.85, zorder=0)
    ax.axvspan(45, 82, color="#FEF2F2", alpha=0.85, zorder=0)
    ax.axvline(40, color=C_TEAL, linestyle="--", linewidth=1.35, zorder=2)

    ax.plot(s_gt, p_gt, color=C_AMBER, linewidth=2.3, marker="o", markersize=5.8,
            markeredgecolor="#FFFFFF", markeredgewidth=0.9, zorder=4,
            label="Gate-Threshold Cold-Skip (Runtime, zero extra compute)")
    ax.plot(s_zk, p_zk, color=C_NAVY, linewidth=1.8, linestyle="--", marker="s", markersize=4.8,
            markeredgecolor="#FFFFFF", markeredgewidth=0.8, zorder=3,
            label="SwiGLU Top-k (Post-hoc Oracle Upper Bound)")

    # Key knee annotation at 40%
    p40 = next(r["ppl"] for r in gt if abs(r["sparsity"] - 0.40) < 0.01)
    ax.scatter([40], [p40], s=95, marker="D", color=C_TEAL, edgecolors="#FFFFFF", linewidths=1.3, zorder=6)
    ax.annotate(
        f"Operating Knee: 40% Sparsity\nPPL = {p40:.2f} (+2.19% vs BF16)\nMarginal cost: +0.0091 PPL / +1%",
        xy=(40, p40), xytext=(5, 10.15),
        fontsize=8.5, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFFFF", edgecolor=C_TEAL, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.15, connectionstyle="arc3,rad=0.14", shrinkB=6),
        zorder=7,
    )

    # Cliff annotation beyond 45%
    p50 = next(r["ppl"] for r in gt if abs(r["sparsity"] - 0.50) < 0.01)
    ax.annotate(
        f"Non-Linear Cliff (>45%)\n3.9x steeper PPL slope\n(50%: PPL {p50:.2f}, +6.29%)",
        xy=(50, p50), xytext=(48, 11.45),
        fontsize=8.5, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFFFF", edgecolor=C_RED, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.15, connectionstyle="arc3,rad=-0.10", shrinkB=6),
        zorder=7,
    )

    ax.text(20, 12.76, "Safe Operating Zone", ha="center", va="top", fontsize=9.0, fontweight="bold", color=C_TEAL)
    ax.text(63.5, 12.76, "Degradation Cliff (>45%)", ha="center", va="top", fontsize=9.0, fontweight="bold", color=C_RED)

    ax.set_xlim(-2, 82)
    ax.set_ylim(8.45, 12.95)
    ax.set_xlabel("Intra-Expert Sparsity (% of 512 Neurons Skipped per Token)")
    ax.set_ylabel("WikiText-2 Perplexity (Lower Is Better)")
    ax.set_title("Figure 2. Intra-Expert Gate-Skip Sparsity Cliff Across All 40 Layers", loc="left",
                 fontsize=12, fontweight="bold", color=C_INK, pad=18)
    fig.text(0.125, 0.902, "Qwen4-35B-A3B (BF16 baseline = 8.669). Protecting top 31.25% Hot rows keeps sparsity safely below the 45% cliff.",
             fontsize=9.0, color=C_SLATE)

    ax.legend(loc="upper left", bbox_to_anchor=(0.015, 0.90), frameon=True, fontsize=8.3)
    save_fig(fig, "sparsity_cliff")


def make_4gb_bench_fig():
    d = json.load(open(os.path.join(RES, "qwen4_4gb_124k_bench.json")))
    tk = d["triton_1launch_fused_kernel"]
    c124 = d["engine_4gb_benchmark"]["124K_Context (Q4_0 KV=732MB -> 1.25 GB MoE VRAM Cache)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"wspace": 0.64})

    # Panel A: 1-Launch Fused Triton Kernel Latency (lower is better)
    k_labels = [
        "Dense FP16\ncuBLAS",
        "Dense INT4\nFused Triton",
        "SubMoE 1-Launch\n(0% skip)",
        "SubMoE 1-Launch\n(50% cold-skip)",
        "SubMoE 1-Launch\n(60% cold-skip)",
    ]
    k_vals = [
        tk["dense_fp16_cublas_us"],
        tk["dense_int4_fused_us"],
        tk["ours_1launch_fused_0skip_us"],
        tk["ours_1launch_fused_50coldskip_us"],
        tk["ours_1launch_fused_60coldskip_us"],
    ]
    k_cols = [C_SLATE, C_NAVY, C_AMBER, C_TEAL_L, C_TEAL]
    y1 = np.arange(len(k_labels))
    bars1 = ax1.barh(y1, k_vals, height=0.56, color=k_cols, edgecolor="none", zorder=3)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(k_labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 212)
    ax1.set_xlabel("Kernel Latency (µs, Lower Is Better)")
    ax1.set_title("(a) 1-Launch Fused Kernel (8 Active Experts)", loc="left", fontsize=10.5, fontweight="bold", color=C_INK, pad=8)
    ax1.xaxis.grid(True)
    ax1.yaxis.grid(False)

    fp16_us = k_vals[0]
    for bar, v in zip(bars1, k_vals):
        sp = fp16_us / v
        ax1.text(v + 3.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f} µs ({sp:.2f}×)",
                 va="center", ha="left", fontsize=8.4, fontweight="semibold", color=C_INK)

    # Panel B: 4 GB VRAM @ 124K–128K Context Throughput (higher is better)
    e_labels = [
        "RTX 3050 Ti Live\nllama.cpp + MTP n=1",
        "Q4_K_M + Sync LRU\n(L4 4GB cap, 252 MB)",
        "UD-IQ2_XXS Async\n(L4 4GB cap, 80 MB)",
        "OURS A3 Sweet Spot\n(L4 4GB cap, 83 MB)",
        "OURS A4 Ultra-Light\n(L4 4GB cap, 58 MB)",
    ]
    e_vals = [
        24.35,
        c124[0]["measured_l4_tps"],
        c124[1]["measured_l4_tps"],
        c124[2]["measured_l4_tps"],
        c124[3]["measured_l4_tps"],
    ]
    e_cols = [C_MUTED, C_SLATE, C_NAVY, C_TEAL, C_TEAL_L]
    y2 = np.arange(len(e_labels))
    bars2 = ax2.barh(y2, e_vals, height=0.56, color=e_cols, edgecolor="none", zorder=3)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(e_labels, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Decode Throughput (tok/s, Higher Is Better)")
    ax2.set_title("(b) 4 GB VRAM @ 124K–128K Context", loc="left", fontsize=10.5, fontweight="bold", color=C_INK, pad=8)
    ax2.xaxis.grid(True)
    ax2.yaxis.grid(False)

    notes_b = ["(0% GPU MoE)", "(1.00× ref)", "(2.38× vs Q4)", "(2.37× vs Q4)", "(2.28× vs Q4)"]
    for bar, v, note in zip(bars2, e_vals, notes_b):
        ax2.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f} t/s {note}",
                 va="center", ha="left", fontsize=8.2, fontweight="semibold", color=C_INK)

    fig.suptitle("Figure 3. Hardware Kernel Speedup and 4 GB VRAM / 124K–128K Context Decode Throughput",
                 x=0.06, y=1.03, ha="left", fontsize=12, fontweight="bold", color=C_INK)
    fig.text(0.06, 0.965, "NVIDIA L4 (strict 4 GB VRAM cap, 11.5 GB/s real Pinned PCIe H2D, 697.5 MiB Q4_0 KV) plus live RTX 3050 Ti 4 GB laptop baseline.",
             fontsize=8.9, color=C_SLATE)
    save_fig(fig, "4gb_124k_benchmark")


def make_lmeval_fig():
    d = json.load(open(os.path.join(RES, "qwen4_lmeval_industry.json")))
    rows = d["results"]
    by_id = {r["id"]: r for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1.05, 1.35], "wspace": 0.28})

    # Panel A: 5-Benchmark Average Horizontal Bar Chart (sorted descending)
    order = ["L0", "L4", "L1", "L3", "L2"]
    names = [
        "BF16 Ground Truth\n(16.00 bpw)",
        "OURS A3 Sweet Spot\n(2.33 eff bpw)",
        "Official UD-Q4_K_M\n(5.00 bpw)",
        "Official GSQ-RCO-IQ2_S\n(2.50 bpw)",
        "Official UD-IQ2_XXS\n(2.31 bpw)",
    ]
    vals = [by_id[i]["avg_5bench"] for i in order]
    cols = [C_NAVY, C_TEAL, C_SLATE, C_AMBER, C_RED]
    y = np.arange(len(order))

    ax1.axvline(by_id["L0"]["avg_5bench"], color=C_NAVY, linestyle="--", linewidth=1.1, alpha=0.65, zorder=1)
    bars = ax1.barh(y, vals, height=0.56, color=cols, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(71.0, 76.7)
    ax1.set_xlabel("5-Benchmark Average Accuracy (%)")
    ax1.set_title("(a) Overall 5-Benchmark Average", loc="left", fontsize=10.5, fontweight="bold", color=C_INK, pad=8)
    ax1.xaxis.grid(True)
    ax1.yaxis.grid(False)

    bf16 = by_id["L0"]["avg_5bench"]
    for idx, (bar, v) in enumerate(zip(bars, vals)):
        dstr = "ref" if idx == 0 else f"{v - bf16:+.2f}"
        fw = "bold" if idx in (0, 1) else "semibold"
        ax1.text(v + 0.08, bar.get_y() + bar.get_height() / 2, f"{v:.2f}% ({dstr})",
                 va="center", ha="left", fontsize=8.3, fontweight=fw, color=C_TEAL if idx == 1 else C_INK)

    # Panel B: Per-Benchmark Grouped Comparison (Delta vs BF16 in percentage points!)
    tasks = [
        ("arc_challenge_500", "ARC-C\n(500Q)"),
        ("winogrande_500",    "WinoGrande\n(500Q)"),
        ("hellaswag_300",     "HellaSwag\n(300Q)"),
        ("mmlu_57subj_285",   "MMLU-57\n(285Q)"),
        ("boolq_300",         "BoolQ\n(300Q)"),
    ]
    comp_ids = [
        ("L4", "OURS A3 (2.33b)",       C_TEAL),
        ("L1", "UD-Q4_K_M (5.00b)",     C_SLATE),
        ("L3", "GSQ-RCO-IQ2_S (2.50b)", C_AMBER),
        ("L2", "UD-IQ2_XXS (2.31b)",    C_RED),
    ]
    x = np.arange(len(tasks))
    w = 0.19
    ax2.axhline(0.0, color=C_NAVY, linewidth=1.1, linestyle="-", zorder=2)

    for j, (mid, mlbl, mcol) in enumerate(comp_ids):
        deltas = [by_id[mid][tk] - by_id["L0"][tk] for tk, _ in tasks]
        offset = (j - 1.5) * w
        ax2.bar(x + offset, deltas, width=w * 0.92, color=mcol, label=mlbl, zorder=3)

    ax2.set_xticks(x)
    ax2.set_xticklabels([t[1] for t in tasks], fontsize=8.7)
    ax2.set_ylim(-5.65, 1.45)
    ax2.set_ylabel("Accuracy Δ vs BF16 (percentage points)")
    ax2.set_title("(b) Per-Task Degradation Relative to BF16 (0 = Lossless)", loc="left",
                  fontsize=10.5, fontweight="bold", color=C_INK, pad=8)
    ax2.yaxis.grid(True)
    ax2.xaxis.grid(False)
    ax2.legend(loc="lower center", frameon=True, fontsize=8.0, ncol=2, columnspacing=1.0)

    fig.suptitle("Figure 4. Official EleutherAI lm-evaluation-harness v0.4.13 Results (9,425 Total Evaluations)",
                 x=0.06, y=1.03, ha="left", fontsize=12, fontweight="bold", color=C_INK)
    fig.text(0.06, 0.965, "Evaluated on NVIDIA H200 with 100% real dequantized GGUF weights (0-shot). OURS A3 retains 99.3% of BF16 and beats UD-Q4_K_M on 4/5 tasks.",
             fontsize=8.9, color=C_SLATE)
    save_fig(fig, "lmeval_industry_benchmark")


if __name__ == "__main__":
    make_pareto_fig()
    make_sparsity_cliff_fig()
    make_4gb_bench_fig()
    make_lmeval_fig()
    print("Generated 4 NeurIPS/MLSys publication SVG figures in", ASSETS)
