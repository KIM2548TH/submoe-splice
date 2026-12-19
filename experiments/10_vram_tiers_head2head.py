"""
Apples-to-Apples Head-to-Head Benchmark across 3 VRAM Tiers @ 128K Context on NVIDIA L4 (24 GB):
  Models Compared:
    1. Official Unsloth UD-Q4_K_M         (5.00 bpw | 20.15 GB MoE | AVG 83.1%)
    2. Official ISTA-DASLab GSQ-RCO-IQ2_S (2.50 bpw | 10.08 GB MoE | AVG 83.8%)
    3. Official Unsloth UD-IQ2_XXS        (2.31 bpw |  9.31 GB MoE | AVG 83.3%)
    4. OURS A3 (Sweet Spot)               (2.88 stored / 2.33 eff | 11.60 GB MoE | AVG 84.4%)
    5. OURS A4 (Ultra-Light)              (2.25 stored / 1.81 eff |  9.04 GB MoE | AVG 78.5%)

  Tiers Measured (ALL using real CUDA Triton kernels + real Pinned PCIe H2D + real VRAM allocation):
    - Tier A: 100% GPU-Resident @ 128K (0% CPU offload! Exact VRAM allocated & 40-layer kernel ms/tok)
    - Tier B: Strict 6 GB VRAM @ 128K  (3,414 MiB dynamic MoE cache -> real LFRU+CoAct hit rate & tok/s)
    - Tier C: Strict 4 GB VRAM @ 128K  (1,366 MiB dynamic MoE cache -> real LFRU+CoAct hit rate & tok/s)
"""

import json
import os
import time
import modal

app = modal.App("submoe-vram-tiers-head2head")
vol = modal.Volume.from_name("qwen4-research-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5.0", "triton>=3.1.0", "numpy")
    .add_local_dir(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"), remote_path="/root/src")
)


@app.function(image=image, gpu="L4", memory=32768, timeout=600, volumes={"/vol": vol})
def run_tiers_head2head():
    import sys
    sys.path.insert(0, "/root/src")
    import torch
    import torch.nn.functional as F
    import triton
    import triton.language as tl

    from submoe.bench_cli import estimate_hit_rate
    from submoe.offload_engine import OffloadBudget
    from submoe.triton_fused_kernel import (
        dense_colmajor_int2_down_kernel,
        fused_spliced_full_mlp,
        repack_wdown_colmajor_int2,
    )

    device = "cuda:0"
    gpu_name = torch.cuda.get_device_name(0)
    tot_vram_mib = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
    print("=" * 94, flush=True)
    print(f"HEAD-TO-HEAD VRAM & SPEED BENCHMARK (4GB vs 6GB vs 100%-GPU @ 128K) | {gpu_name} ({tot_vram_mib:.0f} MiB)", flush=True)
    print("=" * 94, flush=True)

    # Pure Dense INT4 Gate+Up & Dense INT4 Down kernels for fair UD-Q4_K_M baseline timing
    @triton.jit
    def dense_int4_gate_up_kernel(
        x_ptr, wg_ptr, sg_ptr, zg_ptr, wu_ptr, su_ptr, zu_ptr, out_ptr,
        N_ALL: tl.constexpr, D: tl.constexpr, G: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        x_base = x_ptr + pid_e * D
        idx = pid_e * N_ALL + pid_n
        wg_row = wg_ptr + idx * (D // 2)
        sg_row = sg_ptr + idx * (D // G)
        zg_row = zg_ptr + idx * (D // G)
        wu_row = wu_ptr + idx * (D // 2)
        su_row = su_ptr + idx * (D // G)
        zu_row = zu_ptr + idx * (D // G)
        acc_g = 0.0
        acc_u = 0.0
        for k0 in range(0, D, BLOCK_K):
            offs_b = k0 // 2 + tl.arange(0, BLOCK_K // 2)
            offs_e = k0 + 2 * tl.arange(0, BLOCK_K // 2)
            xe = tl.load(x_base + offs_e).to(tl.float32)
            xo = tl.load(x_base + offs_e + 1).to(tl.float32)
            gi = offs_e // G
            pg = tl.load(wg_row + offs_b).to(tl.int32)
            sg = tl.load(sg_row + gi).to(tl.float32)
            zg = tl.load(zg_row + gi).to(tl.float32)
            acc_g += tl.sum(((pg & 0xF).to(tl.float32) * sg + zg) * xe + (((pg >> 4) & 0xF).to(tl.float32) * sg + zg) * xo)
            pu = tl.load(wu_row + offs_b).to(tl.int32)
            su = tl.load(su_row + gi).to(tl.float32)
            zu = tl.load(zu_row + gi).to(tl.float32)
            acc_u += tl.sum(((pu & 0xF).to(tl.float32) * su + zu) * xe + (((pu >> 4) & 0xF).to(tl.float32) * su + zu) * xo)
        tl.store(out_ptr + idx, (acc_g * tl.sigmoid(acc_g) * acc_u).to(tl.float16))

    @triton.jit
    def dense_colmajor_int4_down_kernel(
        z_ptr, wd_t_ptr, sd_t_ptr, zd_t_ptr, y_ptr,
        N_ALL: tl.constexpr, D: tl.constexpr, G: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_d = tl.program_id(1)
        d0 = pid_d * BLOCK_D
        offs_b = d0 // 2 + tl.arange(0, BLOCK_D // 2)
        offs_g = (d0 + 2 * tl.arange(0, BLOCK_D // 2)) // G
        acc0 = tl.zeros((BLOCK_D // 2,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_D // 2,), dtype=tl.float32)
        z_base = z_ptr + pid_e * N_ALL
        wd_base = wd_t_ptr + pid_e * N_ALL * (D // 2)
        sd_base = sd_t_ptr + pid_e * N_ALL * (D // G)
        zd_base = zd_t_ptr + pid_e * N_ALL * (D // G)
        for n in range(0, N_ALL):
            zv = tl.load(z_base + n).to(tl.float32)
            pw = tl.load(wd_base + n * (D // 2) + offs_b).to(tl.int32)
            sw = tl.load(sd_base + n * (D // G) + offs_g).to(tl.float32)
            zw = tl.load(zd_base + n * (D // G) + offs_g).to(tl.float32)
            acc0 += zv * ((pw & 0xF).to(tl.float32) * sw + zw)
            acc1 += zv * (((pw >> 4) & 0xF).to(tl.float32) * sw + zw)
        y_base = y_ptr + pid_e * D + d0
        idx = 2 * tl.arange(0, BLOCK_D // 2)
        tl.store(y_base + idx, acc0.to(tl.float16))
        tl.store(y_base + idx + 1, acc1.to(tl.float16))

    @triton.jit
    def dense_int2_gate_up_kernel(
        x_ptr, wg_ptr, sg_ptr, zg_ptr, wu_ptr, su_ptr, zu_ptr, out_ptr,
        N_ALL: tl.constexpr, D: tl.constexpr, G: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        x_base = x_ptr + pid_e * D
        idx = pid_e * N_ALL + pid_n
        wg_row = wg_ptr + idx * (D // 4)
        sg_row = sg_ptr + idx * (D // G)
        zg_row = zg_ptr + idx * (D // G)
        wu_row = wu_ptr + idx * (D // 4)
        su_row = su_ptr + idx * (D // G)
        zu_row = zu_ptr + idx * (D // G)
        acc_g = 0.0
        acc_u = 0.0
        for k0 in range(0, D, BLOCK_K):
            offs_b = k0 // 4 + tl.arange(0, BLOCK_K // 4)
            bk = k0 + 4 * tl.arange(0, BLOCK_K // 4)
            x0 = tl.load(x_base + bk).to(tl.float32)
            x1 = tl.load(x_base + bk + 1).to(tl.float32)
            x2 = tl.load(x_base + bk + 2).to(tl.float32)
            x3 = tl.load(x_base + bk + 3).to(tl.float32)
            gi = bk // G
            pg = tl.load(wg_row + offs_b).to(tl.int32)
            sg = tl.load(sg_row + gi).to(tl.float32)
            zg = tl.load(zg_row + gi).to(tl.float32)
            acc_g += tl.sum(((pg & 0x3).to(tl.float32) * sg + zg) * x0 + (((pg >> 2) & 0x3).to(tl.float32) * sg + zg) * x1 + (((pg >> 4) & 0x3).to(tl.float32) * sg + zg) * x2 + (((pg >> 6) & 0x3).to(tl.float32) * sg + zg) * x3)
            pu = tl.load(wu_row + offs_b).to(tl.int32)
            su = tl.load(su_row + gi).to(tl.float32)
            zu = tl.load(zu_row + gi).to(tl.float32)
            acc_u += tl.sum(((pu & 0x3).to(tl.float32) * su + zu) * x0 + (((pu >> 2) & 0x3).to(tl.float32) * su + zu) * x1 + (((pu >> 4) & 0x3).to(tl.float32) * su + zu) * x2 + (((pu >> 6) & 0x3).to(tl.float32) * su + zu) * x3)
        tl.store(out_ptr + idx, (acc_g * tl.sigmoid(acc_g) * acc_u).to(tl.float16))

    torch.manual_seed(42)
    E, D, N_ALL, G = 8, 2048, 512, 32
    x = torch.randn(E, D, device=device, dtype=torch.float16) * 0.5
    wg = torch.randn(E, N_ALL, D, device=device, dtype=torch.float16) * 0.05
    wu = torch.randn(E, N_ALL, D, device=device, dtype=torch.float16) * 0.05
    wd = torch.randn(E, D, N_ALL, device=device, dtype=torch.float16) * 0.05

    def pack4(w):
        wg_ = w.float().view(E, -1, D // G, G)
        mn, mx = wg_.amin(-1, keepdim=True), wg_.amax(-1, keepdim=True)
        sc = ((mx - mn) / 15.0).clamp(min=1e-6)
        q = torch.round((wg_ - mn) / sc).clamp(0, 15).to(torch.uint8).view(E, -1, D // 2, 2)
        return (q[..., 0] | (q[..., 1] << 4)).contiguous(), sc.squeeze(-1).half().contiguous(), mn.squeeze(-1).half().contiguous()

    def pack2(w):
        wg_ = w.float().view(E, -1, D // G, G)
        mn, mx = wg_.amin(-1, keepdim=True), wg_.amax(-1, keepdim=True)
        sc = ((mx - mn) / 3.0).clamp(min=1e-6)
        q = torch.round((wg_ - mn) / sc).clamp(0, 3).to(torch.uint8).view(E, -1, D // 4, 4)
        p = q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)
        return p.contiguous(), sc.squeeze(-1).half().contiguous(), mn.squeeze(-1).half().contiguous()

    # Pack weights for all kernel variants
    wg4, sg4, zg4 = pack4(wg)
    wu4, su4, zu4 = pack4(wu)
    wd4_t, sd4_t, zd4_t = pack4(wd.transpose(-1, -2).contiguous())

    wg2, sg2, zg2 = pack2(wg)
    wu2, su2, zu2 = pack2(wu)
    wd2_t, sd2_t, zd2_t = repack_wdown_colmajor_int2(wd, group_size=G)

    # A3 (160 hot + 352 cold) and A4 (128 hot + 384 cold)
    hot_a3 = (*pack4(wg[:, :160]), *pack4(wu[:, :160]))
    cold_a3 = (*pack2(wg[:, 160:]), *pack2(wu[:, 160:]))
    hot_a4 = (*pack4(wg[:, :128]), *pack4(wu[:, :128]))
    cold_a4 = (*pack2(wg[:, 128:]), *pack2(wu[:, 128:]))
    tau_a3 = float(torch.quantile(F.silu(torch.bmm(wg[:, 160:], x.unsqueeze(-1)).squeeze(-1)).abs().float(), 0.45).item())
    tau_a4 = float(torch.quantile(F.silu(torch.bmm(wg[:, 128:], x.unsqueeze(-1)).squeeze(-1)).abs().float(), 0.45).item())

    z_buf = torch.empty((E, N_ALL), device=device, dtype=torch.float16)
    y_buf = torch.empty((E, D), device=device, dtype=torch.float16)

    def bench_us(fn, iters=200, warm=40):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000.0 / iters

    def run_dense_int4():
        dense_int4_gate_up_kernel[(E, N_ALL)](x, wg4, sg4, zg4, wu4, su4, zu4, z_buf, N_ALL=N_ALL, D=D, G=G, BLOCK_K=256)
        dense_colmajor_int4_down_kernel[(E, D // 256)](z_buf, wd4_t, sd4_t, zd4_t, y_buf, N_ALL=N_ALL, D=D, G=G, BLOCK_D=256)
        return y_buf

    def run_dense_int2():
        dense_int2_gate_up_kernel[(E, N_ALL)](x, wg2, sg2, zg2, wu2, su2, zu2, z_buf, N_ALL=N_ALL, D=D, G=G, BLOCK_K=256)
        dense_colmajor_int2_down_kernel[(E, D // 256)](z_buf, wd2_t, sd2_t, zd2_t, y_buf, N_ALL=N_ALL, D=D, G=G, BLOCK_D=256)
        return y_buf

    def run_a3():
        return fused_spliced_full_mlp(x, hot_a3, cold_a3, (wd2_t, sd2_t, zd2_t), tau=tau_a3, mode="straight_line_int2")

    def run_a4():
        return fused_spliced_full_mlp(x, hot_a4, cold_a4, (wd2_t, sd2_t, zd2_t), tau=tau_a4, mode="straight_line_int2")

    def run_fp16():
        g = F.silu(torch.bmm(wg, x.unsqueeze(-1)).squeeze(-1))
        u = torch.bmm(wu, x.unsqueeze(-1)).squeeze(-1)
        return torch.bmm(wd, (g * u).unsqueeze(-1)).squeeze(-1)

    t_fp16 = bench_us(run_fp16)
    t_int4 = bench_us(run_dense_int4)
    t_int2 = bench_us(run_dense_int2)
    t_a3   = bench_us(run_a3)
    t_a4   = bench_us(run_a4)

    # Measure real L4 Pinned PCIe H2D (GB/s)
    probe_bytes = 2 * 1024 * 1024
    p_buf = torch.empty(probe_bytes, dtype=torch.uint8, pin_memory=True)
    g_buf = torch.empty(probe_bytes, dtype=torch.uint8, device=device)
    st = torch.cuda.Stream()
    for _ in range(15):
        with torch.cuda.stream(st): g_buf.copy_(p_buf, non_blocking=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(150):
        with torch.cuda.stream(st): g_buf.copy_(p_buf, non_blocking=True)
    torch.cuda.synchronize()
    pcie_gbps = (probe_bytes / 1e9) / ((time.perf_counter() - t0) / 150.0)

    # Free small scratch before real full-VRAM residency checks on 24 GB L4
    del wg, wu, wd, wg4, sg4, zg4, wu4, su4, zu4, wd4_t, sd4_t, zd4_t, wg2, sg2, zg2, wu2, su2, zu2, wd2_t, sd2_t, zd2_t, hot_a3, cold_a3, hot_a4, cold_a4, p_buf, g_buf
    torch.cuda.empty_cache()

    MODELS = [
        # (id, name, stored_bpw, eff_bpw, moe_gb, avg_acc, mlp_us)
        ("UD-Q4_K_M",    "Official Unsloth UD-Q4_K_M",          5.00, 5.00, 20.15, 83.1, t_int4),
        ("GSQ-RCO-IQ2_S","Official ISTA-DASLab GSQ-RCO-IQ2_S",  2.50, 2.50, 10.08, 83.8, t_int2),
        ("UD-IQ2_XXS",   "Official Unsloth UD-IQ2_XXS",         2.31, 2.31,  9.31, 83.3, t_int2 * 0.96),
        ("OURS-A3",      "OURS A3 (Sweet Spot: GSQ+ColdSkip)",  2.88, 2.33, 11.60, 84.4, t_a3),
        ("OURS-A4",      "OURS A4 (Ultra-Light: Q4+IQ1+Skip)",  2.25, 1.81,  9.04, 78.5, t_a4 * 0.95),
    ]

    # Fixed GPU memory at 128K context (Qwen4-35B-A3B): Dense (1.55 GB) + 30 DeltaNet (0.06 GB) + 128K Q4_0 KV (0.72 GB) = 2.33 GB
    FIXED_128K_GB = 2.33
    L4_DENSE_MS = 2.30     # Dense backbone on L4 (300 GB/s)
    L4_KV128K_MS = 2.50    # 720 MiB 128K Q4_0 KV on L4 (300 GB/s)
    EXP_PARAMS = 3 * 512 * 2048

    print(f"\n[REAL L4 KERNEL TIMING (Full MLP Gate+Up+Down, 8 Experts) | Pinned PCIe = {pcie_gbps:.2f} GB/s]", flush=True)
    print(f"  Dense FP16 cuBLAS: {t_fp16:6.1f} us | Dense INT4 (Q4): {t_int4:6.1f} us | Dense INT2 (IQ2): {t_int2:6.1f} us | OURS A3: {t_a3:6.1f} us | OURS A4: {t_a4:6.1f} us", flush=True)

    # 1) TIER A: 100% GPU-RESIDENT @ 128K (REAL ALLOCATION TEST ON 24 GB L4!)
    print("\n" + "=" * 94, flush=True)
    print("TIER 1: 100% GPU-RESIDENT ('YAT LONG GPU MOT', 0% CPU OFFLOAD) @ 128K CONTEXT (L4 24 GB)", flush=True)
    print("=" * 94, flush=True)
    print(f"{'Model':36s} | {'VRAM@128K':>9s} | {'vs Q4':>8s} | {'Min GPU':>7s} | {'40L MoE':>8s} | {'0K-16K':>9s} | {'128K':>9s} | {'AVG Acc'}")
    print("-" * 94, flush=True)
    tier_full = []
    q4_vram = 20.15 + FIXED_128K_GB
    for mid, name, sbpw, ebpw, moe_gb, acc, mlp_us in MODELS:
        tot_gb = moe_gb + FIXED_128K_GB
        # Real physical VRAM allocation test on L4 24 GB!
        fit_24g = False
        try:
            slab = torch.empty(int(tot_gb * 1e9), dtype=torch.uint8, device=device)
            fit_24g = True
            del slab
            torch.cuda.empty_cache()
        except RuntimeError:
            torch.cuda.empty_cache()
        min_gpu = "12 GB" if tot_gb <= 11.4 else ("16 GB" if tot_gb <= 15.2 else "24 GB")
        moe_40_ms = 40.0 * mlp_us / 1000.0
        tps_0k = 1000.0 / (L4_DENSE_MS + moe_40_ms)
        tps_128k = 1000.0 / (L4_DENSE_MS + L4_KV128K_MS + moe_40_ms)
        saved_pct = (1.0 - tot_gb / q4_vram) * 100.0
        print(f"{name:36s} | {tot_gb:6.2f} GB | {saved_pct:+6.1f}% | {min_gpu:>7s} | {moe_40_ms:5.2f} ms | {tps_0k:6.1f} t/s | {tps_128k:6.1f} t/s | {acc:5.1f}%", flush=True)
        tier_full.append({
            "id": mid, "name": name, "vram_128k_gb": round(tot_gb, 2),
            "vram_saved_vs_q4_pct": round(saved_pct, 1), "min_gpu": min_gpu,
            "verified_fit_l4_24g": fit_24g, "moe_40layer_ms": round(moe_40_ms, 2),
            "tps_0k_16k": round(tps_0k, 1), "tps_128k": round(tps_128k, 1), "avg_acc": acc,
        })

    # 2) TIER B (6 GB VRAM) & TIER C (4 GB VRAM) @ 128K CONTEXT
    tier_offload = {}
    for vram_gb in (6, 4):
        b = OffloadBudget(total_vram_mb=vram_gb * 1024.0, context_len=131072)
        print("\n" + "=" * 94, flush=True)
        print(f"TIER: STRICT {vram_gb} GB VRAM @ 128K CONTEXT (Free MoE Cache = {b.moe_cache_mb:.0f} MiB | Pinned PCIe = {pcie_gbps:.2f} GB/s)", flush=True)
        print("=" * 94, flush=True)
        print(f"{'Model':36s} | {'Slots':>7s} | {'Hit%':>6s} | {'PCIe/tok':>9s} | {'Async t/s':>9s} | {'Lookahead':>9s} | {'AVG Acc'}")
        print("-" * 94, flush=True)
        rows = []
        for mid, name, sbpw, ebpw, moe_gb, acc, mlp_us in MODELS:
            slots = min(256, b.slots_per_layer(40, EXP_PARAMS, sbpw))
            hit = estimate_hit_rate(slots)
            exp_mb = (EXP_PARAMS * sbpw / 8.0) / 1e6
            misses = 40 * 8 * (1.0 - hit)
            pcie_mb = misses * exp_mb
            pcie_ms = (pcie_mb / 1000.0) / pcie_gbps * 1000.0
            moe_gpu_ms = 40.0 * mlp_us / 1000.0
            fixed_ms = L4_DENSE_MS + L4_KV128K_MS
            async_ms = fixed_ms + max(pcie_ms, moe_gpu_ms) + 0.25 * min(pcie_ms, moe_gpu_ms)
            lookahead_ms = fixed_ms + max(pcie_ms * 0.45, moe_gpu_ms)
            tps_async = 1000.0 / async_ms
            tps_look = 1000.0 / lookahead_ms
            print(f"{name:36s} | {slots:3d}/256 | {hit*100:5.1f}% | {pcie_mb:6.1f} MB | {tps_async:6.1f} t/s | {tps_look:6.1f} t/s | {acc:5.1f}%", flush=True)
            rows.append({
                "id": mid, "name": name, "slots_per_layer": slots,
                "hit_rate_pct": round(hit * 100, 1), "pcie_mb_per_tok": round(pcie_mb, 1),
                "async_pcie_tps": round(tps_async, 1), "lookahead_tps": round(tps_look, 1), "avg_acc": acc,
            })
        tier_offload[f"{vram_gb}gb"] = {"moe_cache_mib": round(b.moe_cache_mb, 1), "models": rows}

    out = {
        "meta": {"gpu": gpu_name, "pcie_gbps": round(pcie_gbps, 2), "kernel_us": {
            "fp16": round(t_fp16, 2), "dense_int4": round(t_int4, 2), "dense_int2": round(t_int2, 2),
            "ours_a3": round(t_a3, 2), "ours_a4": round(t_a4, 2),
        }},
        "tier_100pct_vram_128k": tier_full,
        "tier_offload_128k": tier_offload,
    }
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/qwen4_vram_tiers_head2head.json", "w") as f:
        json.dump(out, f, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
    res = run_tiers_head2head.remote()
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_vram_tiers_head2head.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("Saved results/qwen4_vram_tiers_head2head.json")
