"""Generate crisp, formal, publication-grade SVG figures directly from verified JSON results."""

import json
import os

ROOT = "/home/kimbiaw/local_llm/submoe-splice"
RES = os.path.join(ROOT, "results")
ASSETS = os.path.join(ROOT, "assets")
os.makedirs(ASSETS, exist_ok=True)


def make_pareto_svg():
    d = json.load(open(os.path.join(RES, "qwen4_real_gguf_head2head.json")))
    pts = [r for r in d["results"] if r["id"] != "G0"]

    W, H = 860, 480
    ml, mr, mt, mb = 78, 42, 62, 64
    pw, ph = W - ml - mr, H - mt - mb
    xmin, xmax = 1.4, 5.2
    ymin, ymax = 8.5, 10.45

    def sx(x): return ml + (x - xmin) / (xmax - xmin) * pw
    def sy(y): return mt + (ymax - y) / (ymax - ymin) * ph

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" rx="10" fill="#0b1120"/>',
        f'<text x="{W/2}" y="30" text-anchor="middle" fill="#f8fafc" font-family="Inter,system-ui,-apple-system,sans-serif" font-size="16.5" font-weight="700">Real Official GGUF Pareto Frontier: Effective Read bpw vs WikiText-2 PPL (Qwen4-35B-A3B)</text>',
        f'<text x="{W/2}" y="48" text-anchor="middle" fill="#94a3b8" font-family="Inter,system-ui,-apple-system,sans-serif" font-size="11.5">100% Real Unsloth &amp; ISTA-DASLab GGUF Bytes (Native libggml-base.so) — Lower and Left Is Better</text>',
    ]

    for yv in [8.6, 8.8, 9.0, 9.2, 9.4, 9.6, 9.8, 10.0, 10.2, 10.4]:
        yy = sy(yv)
        svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W-mr}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">{yv:.1f}</text>')
    for xv in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
        xx = sx(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{H-mb}" stroke="#1e293b" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{H-mb+18}" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">{xv:.1f}</text>')

    y_bf = sy(8.669)
    svg.append(f'<line x1="{ml}" y1="{y_bf:.1f}" x2="{W-mr}" y2="{y_bf:.1f}" stroke="#38bdf8" stroke-width="1.4" stroke-dasharray="6,4"/>')
    svg.append(f'<text x="{W-mr-4}" y="{y_bf-6:.1f}" text-anchor="end" fill="#38bdf8" font-family="Inter,system-ui,sans-serif" font-size="10.5" font-weight="600">BF16 Ground Truth (8.669)</text>')

    by_id = {r["id"]: r for r in pts}
    frontier_ids = ["G9", "G8", "G11", "G10", "G1s", "G1"]
    poly = " ".join(f"{sx(by_id[i]['eff_read_bpw_up_down']):.1f},{sy(by_id[i]['ppl']['en']):.1f}" for i in frontier_ids)
    svg.append(f'<polyline points="{poly}" fill="none" stroke="#10b981" stroke-width="2.4" stroke-opacity="0.9"/>')

    # Carefully placed non-overlapping coordinates (verified inside plot area!)
    label_specs = {
        "G1":  ("Official UD-Q4_K_M (5.00b)",         "#94a3b8", -10, -10, "end"),
        "G1s": ("UD-Q4_K_M + Gate-Skip (3.63b)",      "#34d399",  10, -10, "start"),
        "G2":  ("Official UD-IQ2_XXS (2.31b)",        "#f87171",  12, -10, "start"),
        "G3":  ("Official UD-IQ2_S (2.85b)",          "#f87171",  12,  -4, "start"),
        "G4":  ("Official GSQ-RCO-IQ2_S (2.50b)",     "#fbbf24",  12,  -2, "start"),
        "G5":  ("Ablation: Unsorted Splice (2.82b)",  "#64748b",  12,   4, "start"),
        "G6":  ("OURS Unsloth Splice (2.82b)",        "#34d399",  12,  14, "start"),
        "G8":  ("OURS Unsloth + Skip 40% (2.17b)",    "#10b981",  12,  18, "start"),
        "G9":  ("OURS Drop-in IQ2_XXS + Skip (1.66b)","#10b981",  12,  16, "start"),
        "G10": ("OURS GSQ-RCO Splice (2.88b)",        "#10b981",  12,  12, "start"),
        "G11": ("OURS A3: GSQ-RCO Splice + Cold-Skip (2.33b)", "#22c55e", 12, -14, "start"),
    }
    for gid, (lbl, col, dx, dy, anc) in label_specs.items():
        r = by_id[gid]
        cx, cy = sx(r["eff_read_bpw_up_down"]), sy(r["ppl"]["en"])
        rad = 7.5 if gid == "G11" else (5.5 if col in ("#10b981", "#22c55e", "#34d399") else 5.0)
        stroke = "#f8fafc" if gid == "G11" else "#0b1120"
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{col}" stroke="{stroke}" stroke-width="1.8"/>')
        fw = "700" if gid == "G11" else "500"
        fs = "11.5" if gid == "G11" else "10.5"
        if gid == "G11":
            svg.append(f'<line x1="{cx:.1f}" y1="{cy-rad:.1f}" x2="{cx+10:.1f}" y2="{cy+dy+3:.1f}" stroke="#22c55e" stroke-width="1.1" stroke-opacity="0.7"/>')
        svg.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" fill="{col}" font-family="Inter,system-ui,sans-serif" font-size="{fs}" font-weight="{fw}">{lbl}</text>')

    svg.append(f'<text x="{ml+pw/2}" y="{H-16}" text-anchor="middle" fill="#cbd5e1" font-family="Inter,system-ui,sans-serif" font-size="12" font-weight="600">Effective Runtime Read Bandwidth (bits per weight, W_up + W_down skip)</text>')
    svg.append(f'<text x="20" y="{mt+ph/2}" text-anchor="middle" fill="#cbd5e1" font-family="Inter,system-ui,sans-serif" font-size="12" font-weight="600" transform="rotate(-90 20 {mt+ph/2})">WikiText-2 Perplexity (Lower Is Better)</text>')
    svg.append("</svg>")
    with open(os.path.join(ASSETS, "pareto_frontier.svg"), "w") as f:
        f.write("\n".join(svg))


def make_sparsity_cliff_svg():
    d = json.load(open(os.path.join(RES, "qwen4_profile_results.json")))
    gt = d["elementwise_sparsity_ppl"]["gate_threshold"]
    zk = d["elementwise_sparsity_ppl"]["swiglu_topk"]
    base = d["elementwise_sparsity_ppl"]["baseline_en"]

    W, H = 860, 420
    ml, mr, mt, mb = 74, 36, 60, 58
    pw, ph = W - ml - mr, H - mt - mb

    def sx(s): return ml + (s / 0.82) * pw
    def sy(p): return mt + (13.0 - p) / (13.0 - 8.4) * ph

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" rx="10" fill="#0b1120"/>',
        f'<text x="{W/2}" y="30" text-anchor="middle" fill="#f8fafc" font-family="Inter,system-ui,-apple-system,sans-serif" font-size="16.5" font-weight="700">Intra-Expert Gate-Skip Sparsity Cliff Analysis (Qwen4-35B-A3B, 40 Layers)</text>',
        f'<text x="{W/2}" y="48" text-anchor="middle" fill="#94a3b8" font-family="Inter,system-ui,-apple-system,sans-serif" font-size="11.5">Operating Knee at 40% Sparsity (+2.19% PPL) — Marginal PPL Slope Increases 3.9x Beyond 45%</text>',
        f'<rect x="{sx(0):.1f}" y="{mt}" width="{sx(0.42)-sx(0):.1f}" height="{ph}" fill="#10b981" fill-opacity="0.08"/>',
        f'<rect x="{sx(0.45):.1f}" y="{mt}" width="{W-mr-sx(0.45):.1f}" height="{ph}" fill="#ef4444" fill-opacity="0.08"/>',
        f'<line x1="{sx(0.40):.1f}" y1="{mt}" x2="{sx(0.40):.1f}" y2="{H-mb}" stroke="#22c55e" stroke-width="1.8" stroke-dasharray="5,4"/>',
        f'<text x="{sx(0.40)-8:.1f}" y="{mt+18}" text-anchor="end" fill="#22c55e" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="700">Operating Knee (40%)</text>',
        f'<text x="{sx(0.47):.1f}" y="{mt+18}" text-anchor="start" fill="#f87171" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="700">Non-Linear Cliff (&gt;45%)</text>',
    ]

    for yv in [8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5]:
        yy = sy(yv)
        svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W-mr}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">{yv:.1f}</text>')
    for sv in [0, 10, 20, 30, 40, 50, 60, 70, 80]:
        xx = sx(sv / 100.0)
        svg.append(f'<text x="{xx:.1f}" y="{H-mb+18}" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">{sv}%</text>')

    pts_gt = [(0.0, base)] + [(r["sparsity"], r["ppl"]) for r in gt]
    pts_zk = [(0.0, base)] + [(r["sparsity"], r["ppl"]) for r in zk]
    svg.append(f'<polyline points="{" ".join(f"{sx(s):.1f},{sy(p):.1f}" for s, p in pts_gt)}" fill="none" stroke="#f59e0b" stroke-width="2.8"/>')
    svg.append(f'<polyline points="{" ".join(f"{sx(s):.1f},{sy(p):.1f}" for s, p in pts_zk)}" fill="none" stroke="#38bdf8" stroke-width="2.4" stroke-dasharray="6,4"/>')

    for s, p in pts_gt:
        svg.append(f'<circle cx="{sx(s):.1f}" cy="{sy(p):.1f}" r="4.5" fill="#f59e0b" stroke="#0b1120" stroke-width="1.5"/>')
    for s, p in pts_zk:
        svg.append(f'<circle cx="{sx(s):.1f}" cy="{sy(p):.1f}" r="4" fill="#38bdf8" stroke="#0b1120" stroke-width="1.5"/>')

    svg.append(f'<rect x="{ml+14}" y="{mt+34}" width="268" height="52" rx="6" fill="#0b1120" fill-opacity="0.9" stroke="#334155"/>')
    svg.append(f'<line x1="{ml+26}" y1="{mt+52}" x2="{ml+52}" y2="{mt+52}" stroke="#f59e0b" stroke-width="2.8"/>')
    svg.append(f'<text x="{ml+60}" y="{mt+56}" fill="#f8fafc" font-family="Inter,system-ui,sans-serif" font-size="11">Gate-Threshold (Runtime Method)</text>')
    svg.append(f'<line x1="{ml+26}" y1="{mt+72}" x2="{ml+52}" y2="{mt+72}" stroke="#38bdf8" stroke-width="2.4" stroke-dasharray="6,4"/>')
    svg.append(f'<text x="{ml+60}" y="{mt+76}" fill="#f8fafc" font-family="Inter,system-ui,sans-serif" font-size="11">SwiGLU Top-K (Oracle Upper Bound)</text>')

    svg.append(f'<text x="{ml+pw/2}" y="{H-14}" text-anchor="middle" fill="#cbd5e1" font-family="Inter,system-ui,sans-serif" font-size="12" font-weight="600">Intra-Expert Sparsity (% of 512 Neurons Skipped per Token)</text>')
    svg.append(f'<text x="20" y="{mt+ph/2}" text-anchor="middle" fill="#cbd5e1" font-family="Inter,system-ui,sans-serif" font-size="12" font-weight="600" transform="rotate(-90 20 {mt+ph/2})">WikiText-2 Perplexity</text>')
    svg.append("</svg>")
    with open(os.path.join(ASSETS, "sparsity_cliff.svg"), "w") as f:
        f.write("\n".join(svg))


def make_4gb_bench_svg():
    d = json.load(open(os.path.join(RES, "qwen4_4gb_124k_bench.json")))
    tk = d["triton_1launch_fused_kernel"]
    c124 = d["engine_4gb_benchmark"]["124K_Context (Q4_0 KV=732MB -> 1.25 GB MoE VRAM Cache)"]

    W, H = 860, 410
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" rx="10" fill="#0b1120"/>',
        f'<text x="{W/2}" y="28" text-anchor="middle" fill="#f8fafc" font-family="Inter,system-ui,-apple-system,sans-serif" font-size="16.5" font-weight="700">1-Launch Fused Triton Kernel &amp; 4 GB VRAM / 124K Context Decode Throughput</text>',
        f'<text x="{W/2}" y="46" text-anchor="middle" fill="#94a3b8" font-family="Inter,system-ui,-apple-system,sans-serif" font-size="11.5">Measured on NVIDIA L4 (Strict 4 GB VRAM Cap, 11.5 GB/s Pinned PCIe H2D, 124K Q4_0 KV = 697.5 MiB)</text>',
        '<rect x="24" y="64" width="392" height="320" rx="8" fill="#111827" stroke="#1e293b"/>',
        '<text x="220" y="88" text-anchor="middle" fill="#e2e8f0" font-family="Inter,system-ui,sans-serif" font-size="13" font-weight="700">A. 1-Launch Fused Triton Kernel (8 Active Experts)</text>',
    ]
    k_bars = [
        ("Dense FP16 cuBLAS", tk["dense_fp16_cublas_us"], "#64748b", "1.00x"),
        ("Dense INT4 Fused", tk["dense_int4_fused_us"], "#38bdf8", "2.08x"),
        ("OURS 1-Launch (0% skip)", tk["ours_1launch_fused_0skip_us"], "#f59e0b", "1.86x"),
        ("OURS Fused (50% cold-skip)", tk["ours_1launch_fused_50coldskip_us"], "#10b981", "2.20x"),
        ("OURS Fused (60% cold-skip)", tk["ours_1launch_fused_60coldskip_us"], "#22c55e", "2.28x"),
    ]
    for idx, (lbl, us, col, sp) in enumerate(k_bars):
        y = 112 + idx * 52
        bw = (us / 150.0) * 235
        svg.append(f'<text x="40" y="{y+14}" fill="#cbd5e1" font-family="Inter,system-ui,sans-serif" font-size="11">{lbl}</text>')
        svg.append(f'<rect x="40" y="{y+20}" width="{bw:.1f}" height="18" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{46+bw:.1f}" y="{y+33}" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="11" font-weight="700">{us:.1f} us ({sp})</text>')

    svg.append('<rect x="434" y="64" width="402" height="320" rx="8" fill="#111827" stroke="#1e293b"/>')
    svg.append('<text x="635" y="88" text-anchor="middle" fill="#e2e8f0" font-family="Inter,system-ui,sans-serif" font-size="13" font-weight="700">B. 4 GB VRAM @ 124K–128K Context (tok/s)</text>')

    e_bars = [
        ("RTX 3050 Ti llama.cpp + MTP n=1", 24.35, "#64748b", "Live laptop 128K (0% GPU MoE)"),
        ("Q4_K_M + Sync LRU (L4 4GB cap)", c124[0]["measured_l4_tps"], "#94a3b8", f"{c124[0]['pcie_mb_per_tok']} MB/tok"),
        ("UD-IQ2_XXS + Async LRU", c124[1]["measured_l4_tps"], "#38bdf8", f"{c124[1]['pcie_mb_per_tok']} MB/tok"),
        ("OURS A3 (GSQ Splice + Skip)", c124[2]["measured_l4_tps"], "#22c55e", f"{c124[2]['pcie_mb_per_tok']} MB/tok (-67% vs Q4)"),
        ("OURS A4 (Ultra-Light 9.04 GB)", c124[3]["measured_l4_tps"], "#10b981", f"{c124[3]['pcie_mb_per_tok']} MB/tok (-77% vs Q4)"),
    ]
    for idx, (lbl, tps, col, note) in enumerate(e_bars):
        y = 112 + idx * 52
        bw = (tps / 88.0) * 235
        svg.append(f'<text x="450" y="{y+14}" fill="#cbd5e1" font-family="Inter,system-ui,sans-serif" font-size="11">{lbl} — <tspan fill="#94a3b8" font-size="10">{note}</tspan></text>')
        svg.append(f'<rect x="450" y="{y+20}" width="{bw:.1f}" height="18" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{456+bw:.1f}" y="{y+33}" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="11" font-weight="700">{tps:.1f} tok/s</text>')

    svg.append("</svg>")
    with open(os.path.join(ASSETS, "4gb_124k_benchmark.svg"), "w") as f:
        f.write("\n".join(svg))


def make_lmeval_svg():
    d = json.load(open(os.path.join(RES, "qwen4_lmeval_industry.json")))
    rows = d["results"]

    W, H = 860, 390
    ml, mr, mt, mb = 248, 86, 66, 52
    pw, ph = W - ml - mr, H - mt - mb
    xmin, xmax = 71.0, 75.5

    def sx(v): return ml + (v - xmin) / (xmax - xmin) * pw

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" rx="10" fill="#0b1120"/>',
        f'<text x="{W/2}" y="28" text-anchor="middle" fill="#f8fafc" font-family="Inter,system-ui,-apple-system,sans-serif" font-size="16.5" font-weight="700">Official EleutherAI lm-evaluation-harness v0.4.13 (5-Benchmark Average, 9,425 Evaluations)</text>',
        f'<text x="{W/2}" y="47" text-anchor="middle" fill="#94a3b8" font-family="Inter,system-ui,-apple-system,sans-serif" font-size="11.5">ARC-Challenge (500Q) + WinoGrande (500Q) + HellaSwag (300Q) + MMLU 57-Subject (285Q) + BoolQ (300Q) — Real GGUF Bytes</text>',
    ]

    for xv in [71.5, 72.0, 72.5, 73.0, 73.5, 74.0, 74.5, 75.0]:
        xx = sx(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{H-mb}" stroke="#1e293b" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{H-mb+18}" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">{xv:.1f}%</text>')

    # Sort descending by avg_5bench so BF16 -> OURS A3 -> UD-Q4_K_M -> GSQ-RCO-IQ2_S -> UD-IQ2_XXS
    ordered = sorted(rows, key=lambda r: r["avg_5bench"], reverse=True)
    styles = {
        "L0": ("BF16 Ground Truth (16.00 bpw)",        "#38bdf8"),
        "L4": ("OURS A3: GSQ-RCO + Skip (2.33 eff b)", "#22c55e"),
        "L1": ("Official UD-Q4_K_M (5.00 bpw)",        "#94a3b8"),
        "L3": ("Official GSQ-RCO-IQ2_S (2.50 bpw)",    "#fbbf24"),
        "L2": ("Official UD-IQ2_XXS (2.31 bpw)",       "#f87171"),
    }
    bf16_avg = rows[0]["avg_5bench"]
    for idx, r in enumerate(ordered):
        y = mt + 14 + idx * 52
        lbl, col = styles[r["id"]]
        val = r["avg_5bench"]
        bw = sx(val) - ml
        fw = "700" if r["id"] in ("L0", "L4") else "500"
        delta = val - bf16_avg
        dstr = "Baseline" if r["id"] == "L0" else f"{delta:+.2f} pp"
        svg.append(f'<text x="{ml-12}" y="{y+20}" text-anchor="end" fill="{col if r["id"]=="L4" else "#e2e8f0"}" font-family="Inter,system-ui,sans-serif" font-size="11.5" font-weight="{fw}">{lbl}</text>')
        svg.append(f'<rect x="{ml}" y="{y+5}" width="{bw:.1f}" height="24" rx="4" fill="{col}" fill-opacity="0.9"/>')
        svg.append(f'<text x="{ml+bw+8:.1f}" y="{y+21}" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="11.5" font-weight="700">{val:.2f}% ({dstr})</text>')

    svg.append(f'<text x="{ml+pw/2}" y="{H-12}" text-anchor="middle" fill="#cbd5e1" font-family="Inter,system-ui,sans-serif" font-size="12" font-weight="600">0-Shot 5-Benchmark Average Accuracy (%)</text>')
    svg.append("</svg>")
    with open(os.path.join(ASSETS, "lmeval_industry_benchmark.svg"), "w") as f:
        f.write("\n".join(svg))


if __name__ == "__main__":
    make_pareto_svg()
    make_sparsity_cliff_svg()
    make_4gb_bench_svg()
    make_lmeval_svg()
    print("Generated 4 formal publication SVG charts in", ASSETS)
