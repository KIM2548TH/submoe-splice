"""
Experiment 18: v3.0 Co-Compensated Intra-Expert Quantization & Column-Major W_down
Dual-Skip Quality Gate on NVIDIA H200 (~10-12 min, ~$1.00).

Tests whether solving ALL 4 failure modes of v1.0 A3 enables TRUE Dual-Skip
(skipping BOTH W_up[n] AND Column-Major W_down[:, n] simultaneously, zero z_unperm,
proven 1.29x-1.36x faster on CPU 4GB DDR5 and 1.60x-1.92x faster on GPU B>=4 in Exp 17)
WITHOUT sacrificing quality!

Evaluates 57,344 real held-out PPL tokens (EN 24K + Python 16K + Thai 16K) + live EN/Thai/Code
generations across clean, apples-to-apples variants:
  1. Reference baselines (already known: BF16 8.484, Q4_K_S 8.538, T_SKIP 8.623, IQ2_S 8.793).
  2. V3-A0 (Ablation, NO co-comp): Pure self-contained Hot-128 Q4 (4.5b) + Cold-384 NF2-ALS (2.5b)
     quantized jointly into W_gate, W_up, AND Column-Major W_down (3.00 bpw stored, 0 z_unperm)
     at 0% skip, 25% Dual-Skip, and 35% Dual-Skip (2.35 eff bpw!).
  3. V3-A1 (WITH Skip-Aware Ridge Co-Compensation on W_down): Exact same 3.00 bpw stored layout
     as V3-A0, with damped residual Hessian co-compensation of W_down directly against quantized
     + dual-skipped activations Z_hat_skip before Column-Major W_down quantization!
  4. V3-B0 (Hybrid: T2 GSQ-RCO W_gate/W_up + Column-Major W_down NF2-ALS/Hot128-Q4, NO co-comp):
     Keeps SubMoE-T2's SOTA GSQ-RCO W_gate/W_up, replaces ONLY Row-Major W_down with Column-Major
     W_down so BOTH W_up AND W_down can be dual-skipped (22% and 35% uniform Dual-Skip!).
  5. V3-B1 (Hybrid WITH Skip-Aware Co-Compensated Column-Major W_down):
     Same as V3-B0, plus damped residual Skip-Aware Co-Compensation of Column-Major W_down!
"""

import json
import os
import time
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("submoe-exp18-v3-quality-gate")
vol = modal.Volume.from_name("submoe-research-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "ninja-build", "cmake", "g++", "build-essential")
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build_base -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON "
        "-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF",
        "cmake --build /opt/llama.cpp/build_base --target ggml-base -j$(nproc)",
        "cp -L $(find /opt/llama.cpp/build_base -name 'libggml-base.so*' | head -1) /opt/libggml-base.so",
    )
    .pip_install(
        "torch==2.10.0",
        "transformers>=5.3.0",
        "accelerate>=1.3.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.30.0",
        "hf_xet",
        "datasets>=3.3.0",
        "numpy>=2.0.0",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_HUB_CACHE": "/vol/hf_cache/hub",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)


@app.function(
    image=image,
    gpu="H200",
    memory=196608,
    timeout=2400,
    volumes={"/vol": vol},
)
def run_v3_quality_gate():
    import ctypes
    import gc
    import glob
    import math
    import mmap
    import struct
    import types
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    t0 = time.time()
    print(f"=== EXP 18: v3.0 CO-COMPENSATED DUAL-SKIP QUALITY GATE ({torch.cuda.get_device_name(0)}) ===", flush=True)

    # -------------------------------------------------------------------------
    # 1. Exact Vectorized Group-32 Quantizers (ALL along d_model=2048!)
    #    - Q4-OptClip (4.50 bpw: 4-bit + FP16 scale/32, optimal MSE clip)
    #    - NF2-ALS    (2.50 bpw: 2-bit Lloyd-Max {-1.5104, -0.4528, +0.4528, +1.5104}
    #                  + 3-step Alternating Least Squares optimal scale per 32 weights!)
    #    - Q3-OptClip (3.50 bpw: 3-bit asymmetric/symmetric for optional hybrid W_down test)
    # -------------------------------------------------------------------------
    NF2_GRID = torch.tensor([-1.510418, -0.452780, 0.452780, 1.510418], device="cuda", dtype=torch.float32)

    @torch.no_grad()
    def quant_dequant_q4_g32(w: torch.Tensor) -> torch.Tensor:
        """Group-32 symmetric 4-bit (4.50 bpw) with vectorized optimal MSE clipping along last dim."""
        orig_shape = w.shape
        x = w.float().reshape(-1, 32)
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        best_err = torch.full((x.shape[0], 1), float("inf"), device=x.device, dtype=torch.float32)
        best_q = torch.empty_like(x)
        # 5-point MSE-optimal clip search (fast & beats naive RTN!)
        for alpha in (1.0, 0.92, 0.85, 0.78, 0.72):
            s = (amax * alpha / 7.5).to(torch.float16).float().clamp(min=1e-8)
            q = torch.round(x / s).clamp(-8, 7) * s
            err = (x - q).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_q = torch.where(better, q, best_q)
        return best_q.reshape(orig_shape).to(w.dtype)

    @torch.no_grad()
    def quant_dequant_nf2_als_g32(w: torch.Tensor, n_iters: int = 3) -> torch.Tensor:
        """
        Group-32 2-bit NormalFloat / Lloyd-Max with Alternating Least Squares optimal scale
        (exact 2.50 bpw = 2 bits/elem + 1 FP16 scale per 32 elems = 10 bytes / 32!).
        30-40% lower MSE than naive uniform 2-bit RTN at ZERO extra storage or runtime cost!
        """
        orig_shape = w.shape
        x = w.float().reshape(-1, 32)
        # Initialize scale from RMS (exact optimal for Gaussian Lloyd-Max!)
        s = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        grid = NF2_GRID  # [4]
        for _ in range(n_iters):
            # Nearest codebook centroid in normalized space
            normed = x / s
            # Thresholds are midpoints: -0.981599, 0.0, +0.981599
            idx = (normed >= -0.981599).long() + (normed >= 0.0).long() + (normed >= 0.981599).long()
            c = grid[idx]  # [G, 32]
            # Exact closed-form LS scale update: s = (x . c) / (c . c)
            s = ((x * c).sum(dim=-1, keepdim=True) / (c * c).sum(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-8)
        s = s.to(torch.float16).float().clamp(min=1e-8)
        normed = x / s
        idx = (normed >= -0.981599).long() + (normed >= 0.0).long() + (normed >= 0.981599).long()
        return (grid[idx] * s).reshape(orig_shape).to(w.dtype)

    @torch.no_grad()
    def quant_dequant_asym2_als_g32(w: torch.Tensor, n_iters: int = 3) -> torch.Tensor:
        """
        Group-32 Asymmetric 2-bit (3.00 bpw = 2 bits/elem + FP16 scale + FP16 zero per 32)
        with ALS optimal (scale, zero) update! Exact 12 bytes/32 = 3.00 bpw.
        """
        orig_shape = w.shape
        x = w.float().reshape(-1, 32)
        mn = x.amin(dim=-1, keepdim=True)
        mx = x.amax(dim=-1, keepdim=True)
        s = ((mx - mn) / 3.0).clamp(min=1e-8)
        z = mn
        for _ in range(n_iters):
            q = torch.round((x - z) / s).clamp(0.0, 3.0)
            # Closed-form 2x2 LS for (s, z) minimizing ||x - (s*q + z)||^2
            qm = q.mean(dim=-1, keepdim=True)
            xm = x.mean(dim=-1, keepdim=True)
            dq = q - qm
            denom = (dq * dq).sum(dim=-1, keepdim=True)
            s_new = ((x - xm) * dq).sum(dim=-1, keepdim=True) / denom.clamp(min=1e-6)
            s = torch.where(denom > 1e-6, s_new.clamp(min=1e-8), s)
            z = xm - s * qm
        s = s.to(torch.float16).float().clamp(min=1e-8)
        z = z.to(torch.float16).float()
        q = torch.round((x - z) / s).clamp(0.0, 3.0)
        return (q * s + z).reshape(orig_shape).to(w.dtype)

    # -------------------------------------------------------------------------
    # 2. Fast libggml-base.so GGUF loader for T2 GSQ-RCO W_gate/W_up
    # -------------------------------------------------------------------------
    libggml = ctypes.CDLL("/opt/libggml-base.so")
    libggml.ggml_type_size.argtypes = [ctypes.c_int]
    libggml.ggml_type_size.restype = ctypes.c_size_t
    libggml.ggml_blck_size.argtypes = [ctypes.c_int]
    libggml.ggml_blck_size.restype = ctypes.c_int64
    libggml.ggml_get_type_traits.argtypes = [ctypes.c_int]

    class GgmlTypeTraits(ctypes.Structure):
        _fields_ = [
            ("type_name", ctypes.c_char_p),
            ("blck_size", ctypes.c_int64),
            ("blck_size_interleave", ctypes.c_int64),
            ("type_size", ctypes.c_size_t),
            ("is_quantized", ctypes.c_bool),
            ("to_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)),
        ]

    libggml.ggml_get_type_traits.restype = ctypes.POINTER(GgmlTypeTraits)

    class FastGGUF:
        def __init__(self, path: str):
            self.f = open(path, "rb")
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
            self.tensors = {}
            mm, off = self.mm, 0
            magic, _ = struct.unpack_from("<4sI", mm, off); off += 8
            assert magic == b"GGUF"
            n_t, n_kv = struct.unpack_from("<QQ", mm, off); off += 16
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            def skip_val(t):
                nonlocal off
                if t == 8: off += 8 + struct.unpack_from("<Q", mm, off)[0]
                elif t == 9:
                    at, al = struct.unpack_from("<IQ", mm, off); off += 12
                    if at in sizes: off += sizes[at] * al
                    else:
                        for _ in range(al): skip_val(at)
                else: off += sizes[t]
            align = 32
            for _ in range(n_kv):
                kl = struct.unpack_from("<Q", mm, off)[0]; off += 8
                key = mm[off:off + kl].decode("utf-8", errors="ignore"); off += kl
                vt = struct.unpack_from("<I", mm, off)[0]; off += 4
                if key == "general.alignment" and vt == 4:
                    align = struct.unpack_from("<I", mm, off)[0]; off += 4
                else:
                    skip_val(vt)
            infos = []
            for _ in range(n_t):
                nl = struct.unpack_from("<Q", mm, off)[0]; off += 8
                name = mm[off:off + nl].decode("utf-8"); off += nl
                nd = struct.unpack_from("<I", mm, off)[0]; off += 4
                dims = struct.unpack_from(f"<{nd}Q", mm, off); off += 8 * nd
                tid, rel = struct.unpack_from("<IQ", mm, off); off += 12
                infos.append((name, dims, tid, rel))
            dstart = ((off + align - 1) // align) * align
            for name, dims, tid, rel in infos:
                numel = 1
                for d in dims: numel *= d
                bs, ts = int(libggml.ggml_blck_size(tid)), int(libggml.ggml_type_size(tid))
                self.tensors[name] = {"dims": dims, "tid": tid, "offset": dstart + rel, "nbytes": (numel // bs) * ts}

        def dequant_3d(self, name: str) -> torch.Tensor:
            info = self.tensors[name]
            d0, d1, d2 = info["dims"]
            numel = d0 * d1 * d2
            raw = np.frombuffer(self.mm, dtype=np.uint8, count=info["nbytes"], offset=info["offset"]).copy()
            out = np.empty(numel, dtype=np.float32)
            libggml.ggml_get_type_traits(info["tid"]).contents.to_float(
                raw.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), numel
            )
            return torch.from_numpy(out.reshape(d2, d1, d0))

    # -------------------------------------------------------------------------
    # 3. Load BF16 Qwen4-35B-A3B on H200 (141 GB VRAM -> fits 100% natively!)
    # -------------------------------------------------------------------------
    snap_cands = sorted(glob.glob("/vol/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*"))
    hf_dir = snap_cands[0] if snap_cands else snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print("Loading full BF16 Qwen4-35B-A3B onto H200...", flush=True)
    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    num_experts, d_model, d_ff = 256, 2048, 512
    print(f"Loaded BF16 in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Save pristine BF16 expert weights in CPU RAM (~64 GB out of 192 GB!) so we can cleanly test multiple v3 variants!
    bf16_gu = [layers[l].mlp.experts.gate_up_proj.data.cpu().clone() for l in range(num_layers)]
    bf16_dn = [layers[l].mlp.experts.down_proj.data.cpu().clone() for l in range(num_layers)]
    print(f"Backed up pristine BF16 experts to CPU RAM in {time.time() - t0:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 4. Prepare Calibration (16,384 mixed EN+Code+Thai tokens? Use WikiText-2 val 16K
    #    so zero test contamination!) + 57,344 Held-Out Eval Corpora
    # -------------------------------------------------------------------------
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cal_ids = tokenizer.encode("\n\n".join(x for x in wt_val["text"] if len(x.strip()) > 30), add_special_tokens=False)
    # 24 chunks x 512 = 12,288 tokens -> ~384 activations per expert on average!
    cal_chunks = [torch.tensor([cal_ids[i:i + 512]], dtype=torch.long) for i in range(0, min(len(cal_ids) - 512, 24 * 512), 512)]

    en_ids = torch.tensor(tokenizer.encode("\n\n".join(x for x in wt_test["text"] if len(x.strip()) > 30), add_special_tokens=False)[:24576], dtype=torch.long)
    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_texts = [r["output"] for r in py_ds.select(range(400)) if r.get("output") and len(r["output"]) > 120]
    code_ids = torch.tensor(tokenizer.encode("\n\n".join(py_texts), add_special_tokens=False)[:16384], dtype=torch.long)
    th_ds = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    th_parts, th_chars = [], 0
    for row in th_ds:
        tx = row.get("text", "").strip()
        if len(tx) > 300:
            th_parts.append(tx); th_chars += len(tx)
            if th_chars >= 110000: break
    thai_ids = torch.tensor(tokenizer.encode("\n\n".join(th_parts), add_special_tokens=False)[:16384], dtype=torch.long)
    print(f"Cal={len(cal_chunks)*512} tok | Eval: EN={len(en_ids)}, Py={len(code_ids)}, Thai={len(thai_ids)}", flush=True)

    # -------------------------------------------------------------------------
    # 5. Calibration Pass on BF16: collect per-(layer, expert) neuron energy + gate quantiles
    #    AND compact per-(layer, expert) input covariance / Gram matrices for fast Co-Compensation!
    #    Wait: Even faster & EXACT! Collect per-layer inputs X_e directly during layer-by-layer
    #    quantization OR store routed (x_in) per layer (12,288 x 2048 x 2B = 50 MB/layer -> 2 GB total!).
    #    HOLD ON! Storing X_in (50 MB/layer) + topk_idx (12K x 8 x 2B = 200 KB) for ALL 40 layers
    #    takes ONLY 2.0 GB of CPU RAM and lets us run EXACT Skip-Aware Co-Compensation on ANY
    #    variant in 20 SECONDS without re-running the model!!
    # -------------------------------------------------------------------------
    cal_x = [None] * num_layers      # [N_cal, d_model] bf16 on CPU
    cal_topk = [None] * num_layers   # [N_cal, top_k] int16 on CPU
    neuron_energy = torch.zeros((num_layers, num_experts, d_ff), dtype=torch.float32)
    gate_samples = [[] for _ in range(num_layers)]

    class Ctrl:
        mode = "normal"  # "cal", "hot_cold_skip", "uniform_skip"
        hot_mask = None  # [L, E, d_ff] bool on cuda
        taus = None      # list[float] length L
        skip_num = 0
        skip_den = 0

    ctrl = Ctrl()

    def make_fwd(l_idx):
        def _fwd(self_ex, hidden_states, top_k_index, top_k_weights):
            final_hs = torch.zeros_like(hidden_states)
            if ctrl.mode == "cal":
                if cal_x[l_idx] is None:
                    cal_x[l_idx] = [hidden_states.detach().cpu()]
                    cal_topk[l_idx] = [top_k_index.detach().to(torch.int16).cpu()]
                else:
                    cal_x[l_idx].append(hidden_states.detach().cpu())
                    cal_topk[l_idx].append(top_k_index.detach().to(torch.int16).cpu())
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self_ex.num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            g_buf = []
            for e_t in expert_hit:
                e_idx = int(e_t[0].item())
                if e_idx == self_ex.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                x = hidden_states[token_idx]
                gate, up = F.linear(x, self_ex.gate_up_proj[e_idx]).chunk(2, dim=-1)
                g_act = self_ex.act_fn(gate)
                z = g_act * up
                if ctrl.mode == "cal":
                    neuron_energy[l_idx, e_idx] += z.detach().float().pow(2).sum(dim=0).cpu()
                    if len(g_buf) < 32:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "hot_cold_skip":
                    hm = ctrl.hot_mask[l_idx, e_idx]
                    keep = hm.unsqueeze(0) | (g_act.abs() >= ctrl.taus[l_idx])
                    ctrl.skip_num += int((~keep).sum().item())
                    ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                elif ctrl.mode == "uniform_skip":
                    keep = g_act.abs() >= ctrl.taus[l_idx]
                    ctrl.skip_num += int((~keep).sum().item())
                    ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                out_e = F.linear(z, self_ex.down_proj[e_idx]) * top_k_weights[token_idx, top_k_pos, None]
                final_hs.index_add_(0, token_idx, out_e.to(final_hs.dtype))
            if ctrl.mode == "cal" and g_buf:
                gate_samples[l_idx].append(torch.cat(g_buf))
            return final_hs
        return _fwd

    for l in range(num_layers):
        layers[l].mlp.experts.forward = types.MethodType(make_fwd(l), layers[l].mlp.experts)

    t_cal = time.time()
    ctrl.mode = "cal"
    with torch.no_grad():
        for i in range(0, len(cal_chunks), 4):
            batch = torch.cat(cal_chunks[i:i + 4], dim=0).cuda()
            _ = model(input_ids=batch, use_cache=False)
    ctrl.mode = "normal"
    for l in range(num_layers):
        cal_x[l] = torch.cat(cal_x[l], dim=0)        # [12288, 2048] bf16
        cal_topk[l] = torch.cat(cal_topk[l], dim=0)  # [12288, 8] int16
    taus_22 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
    taus_35 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.35).item()) for l in range(num_layers)]
    taus_45 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.45).item()) for l in range(num_layers)]
    print(f"Captured exact 40-layer calibration inputs & energies in {time.time() - t_cal:.1f}s!", flush=True)

    # Helper: fast batched 57K PPL & live generation
    @torch.no_grad()
    def eval_57k_ppl(mode="normal", hot_mask=None, taus=None):
        ctrl.mode = mode
        ctrl.hot_mask = hot_mask
        ctrl.taus = taus
        ctrl.skip_num, ctrl.skip_den = 0, 0

        def _ppl(ids, seq_len=512, bs=8):
            chunks = [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]
            tot_nll, tot_tok = 0.0, 0
            for i in range(0, len(chunks), bs):
                b = torch.stack(chunks[i:i + bs]).cuda()
                logits = model(input_ids=b, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), b[:, 1:].reshape(-1), reduction="sum")
                tot_nll += float(loss.item())
                tot_tok += int(b.shape[0] * (b.shape[1] - 1))
            return round(math.exp(tot_nll / max(tot_tok, 1)), 3)

        ppl = {"en_24k": _ppl(en_ids), "python_16k": _ppl(code_ids), "thai_wiki_16k": _ppl(thai_ids)}
        sp = round(100.0 * ctrl.skip_num / max(ctrl.skip_den, 1), 2) if ctrl.skip_den else 0.0
        ctrl.mode = "normal"
        return ppl, sp

    @torch.no_grad()
    def gen_samples(mode="normal", hot_mask=None, taus=None):
        ctrl.mode = mode
        ctrl.hot_mask = hot_mask
        ctrl.taus = taus
        out = {}
        for k, p in [
            ("en", "Explain in two sentences why Mixture-of-Experts reduces compute per token:"),
            ("th", "อธิบายสั้นๆ 2 ประโยคว่าทำไม Mixture-of-Experts ถึงช่วยประหยัดเวลาคำนวณ:"),
            ("code", "Write a clean Python function `is_prime(n: int) -> bool`:\n```python\n"),
        ]:
            inp = tokenizer(p, return_tensors="pt").to("cuda")
            g = model.generate(**inp, max_new_tokens=64, do_sample=False)
            out[k] = tokenizer.decode(g[0][inp.input_ids.shape[1]:], skip_special_tokens=True)[:220]
        ctrl.mode = "normal"
        return out

    # -------------------------------------------------------------------------
    # 6. Core v3.0 Co-Compensation Engine (Skip-Aware Ridge Residual Update on W_down_col!)
    #    Note: Column-Major W_down has shape [E, d_ff, d_model] (transposed vs [E, d_model, d_ff]!).
    #    Quantizing along the LAST dim (= d_model = 2048!) is 100% EXACT Column-Major G32 quantization!
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def cocompensate_and_quantize_wdown_col(
        l_idx: int,
        q_gu: torch.Tensor,          # [E, 2*d_ff, d_model] quantized W_gate/W_up on cuda
        bf_gu: torch.Tensor,         # [E, 2*d_ff, d_model] bf16 W_gate/W_up on cuda
        bf_dn: torch.Tensor,         # [E, d_model, d_ff] bf16 W_down on cuda
        hot_mask_l: torch.Tensor,    # [E, d_ff] bool (True => Hot 4-bit col, False => Cold 2-bit col) or None (all 2-bit)
        cold_quant_fn,               # quant_dequant_nf2_als_g32 or quant_dequant_asym2_als_g32
        use_cocomp: bool,
        skip_tau_cal: float = 0.0,   # if > 0, apply Dual-Skip mask during Co-Compensation!
        hot_protected_cal: bool = True,
        ridge_alpha: float = 0.25,
    ) -> torch.Tensor:
        """
        Returns quantized Column-Major W_down transposed back to [E, d_model, d_ff] for model execution.
        Every column `n` is quantized along `d_model=2048` in group-32 (100% faithful to Exp 17 kernel!).
        """
        # Work on Column-Major view: W_col = [E, d_ff, d_model]
        w_col = bf_dn.transpose(1, 2).contiguous().float()  # [E, d_ff, d_model]

        if use_cocomp:
            X_l = cal_x[l_idx].cuda().float()      # [N_cal, d_model]
            tk_l = cal_topk[l_idx].cuda()          # [N_cal, top_k]
            # Group tokens by expert fast via argsort
            flat_e = tk_l.reshape(-1)
            flat_t = torch.arange(X_l.shape[0], device="cuda").unsqueeze(1).expand_as(tk_l).reshape(-1)
            order = torch.argsort(flat_e)
            sorted_e = flat_e[order]
            sorted_t = flat_t[order]
            counts = torch.bincount(sorted_e, minlength=num_experts).tolist()
            offsets = np.cumsum([0] + counts)

            eye = torch.eye(d_ff, device="cuda", dtype=torch.float32)
            for e in range(num_experts):
                c0, c1 = int(offsets[e]), int(offsets[e + 1])
                if c1 - c0 < 8:
                    continue
                Xe = X_l[sorted_t[c0:c1]]  # [Te, d_model]
                # BF16 reference Z & Y
                bg, bu = bf_gu[e].float().chunk(2, dim=0)
                Z_bf = F.silu(Xe @ bg.T) * (Xe @ bu.T)  # [Te, d_ff]
                # Quantized (and optionally Dual-Skipped!) Z_hat
                qg, qu = q_gu[e].float().chunk(2, dim=0)
                g_hat = F.silu(Xe @ qg.T)
                Z_hat = g_hat * (Xe @ qu.T)
                if skip_tau_cal > 0.0:
                    if hot_protected_cal and hot_mask_l is not None:
                        keep = hot_mask_l[e].unsqueeze(0) | (g_hat.abs() >= skip_tau_cal)
                    else:
                        keep = g_hat.abs() >= skip_tau_cal
                    Z_hat = Z_hat * keep.float()
                # Residual target: R = (Z_bf - Z_hat) @ W_down_bf^T  (shape [Te, d_model])
                # Solve damped ridge: (Z_hat^T Z_hat + lam * I) Delta_W_col = Z_hat^T (Z_bf - Z_hat) W_col
                H = Z_hat.T @ Z_hat  # [d_ff, d_ff]
                diag_mean = float(H.diagonal().mean().item())
                if diag_mean < 1e-8:
                    continue
                lam = max(ridge_alpha * diag_mean, 1e-4)
                # Solve (H + lam I) @ Delta_M = Z_hat^T @ (Z_bf - Z_hat), then Delta_W_col = Delta_M @ W_col!
                # Even faster & lower memory: Delta_M is [512, 512], applied to w_col[e] [512, 2048]!
                RHS = Z_hat.T @ (Z_bf - Z_hat)  # [512, 512]
                delta_M = torch.linalg.solve(H + lam * eye, RHS)
                w_col[e] = w_col[e] + delta_M @ w_col[e]

        # Now quantize Column-Major W_down along dim=-1 (d_model = 2048, group-32)!
        if hot_mask_l is None:
            w_col_q = cold_quant_fn(w_col)
        else:
            w_col_q = torch.empty_like(w_col)
            # Vectorize across all E*d_ff rows in 2 clean mask passes!
            flat_w = w_col.reshape(-1, d_model)
            flat_m = hot_mask_l.reshape(-1)
            flat_q = torch.empty_like(flat_w)
            flat_q[flat_m] = quant_dequant_q4_g32(flat_w[flat_m])
            flat_q[~flat_m] = cold_quant_fn(flat_w[~flat_m])
            w_col_q = flat_q.reshape(num_experts, d_ff, d_model)

        return w_col_q.transpose(1, 2).contiguous().to(torch.bfloat16)

    # Precompute Hot-128 mask (block-aligned 128/512 = 25% Hot, 75% Cold -> exact 3.00 bpw stored with Q4 4.5b + NF2 2.5b!)
    hot128_mask = torch.zeros((num_layers, num_experts, d_ff), dtype=torch.bool, device="cuda")
    for l in range(num_layers):
        top_idx = torch.topk(neuron_energy[l].cuda(), k=128, dim=-1).indices  # [E, 128]
        hot128_mask[l].scatter_(1, top_idx, True)

    all_results = {
        "gpu": torch.cuda.get_device_name(0),
        "references": {
            "bf16": {"en_24k": 8.484, "python_16k": 2.156, "thai_wiki_16k": 17.032},
            "dense_q4_k_s_a100": {"en_24k": 8.538, "python_16k": 2.157, "thai_wiki_16k": 17.267},
            "v26_t_skip_cuda": {"en_24k": 8.623, "python_16k": 2.165, "thai_wiki_16k": 17.520},
            "v26_t2_0skip_cuda": {"en_24k": 8.708, "python_16k": 2.164, "thai_wiki_16k": 17.567},
            "dense_iq2_s": {"en_24k": 8.793, "python_16k": 2.167, "thai_wiki_16k": 18.108},
        },
        "variants": [],
    }
    os.makedirs("/vol/results", exist_ok=True)
    ckpt_path = "/vol/results/qwen4_exp18_v3_quality_gate.json"

    def save_ckpt():
        with open(ckpt_path, "w") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        vol.commit()

    # =========================================================================
    # VARIANT GROUP A: Pure Self-Contained v3.0 Quantizer (Zero GSQ-RCO needed!)
    #   Hot-128 = Q4-OptClip (4.50 bpw), Cold-384 = NF2-ALS (2.50 bpw)
    #   Stored = 0.25*4.5 + 0.75*2.5 = 3.00 bpw across W_gate, W_up, AND Col-Major W_down!
    #   Compare A0 (NO co-comp) vs A1 (Skip-Aware Ridge Co-Comp on W_down)!
    # =========================================================================
    print("\n--- Building V3-A W_gate/W_up (Hot-128 Q4 + Cold-384 NF2-ALS, 3.00 bpw) ---", flush=True)
    v3a_gu = []
    for l in range(num_layers):
        gu_bf = bf16_gu[l].cuda()  # [E, 2*d_ff, d_model]
        g_bf, u_bf = gu_bf.chunk(2, dim=1)
        hm = hot128_mask[l].reshape(-1)
        g_flat = g_bf.reshape(-1, d_model)
        u_flat = u_bf.reshape(-1, d_model)
        gq, uq = torch.empty_like(g_flat), torch.empty_like(u_flat)
        gq[hm] = quant_dequant_q4_g32(g_flat[hm])
        gq[~hm] = quant_dequant_nf2_als_g32(g_flat[~hm])
        uq[hm] = quant_dequant_q4_g32(u_flat[hm])
        uq[~hm] = quant_dequant_nf2_als_g32(u_flat[~hm])
        v3a_gu.append(torch.cat([gq.reshape(num_experts, d_ff, d_model), uq.reshape(num_experts, d_ff, d_model)], dim=1).cpu())

    for tag, use_cc, skip_cal in [
        ("V3-A0_Pure_NoCoComp", False, None),
        ("V3-A1_Pure_SkipAwareCoComp", True, taus_45),
    ]:
        t_v = time.time()
        print(f"\n>>> Applying [{tag}] (use_cocomp={use_cc}) across 40 layers...", flush=True)
        for l in range(num_layers):
            q_gu_l = v3a_gu[l].cuda()
            layers[l].mlp.experts.gate_up_proj.data.copy_(q_gu_l)
            q_dn_l = cocompensate_and_quantize_wdown_col(
                l, q_gu_l, bf16_gu[l].cuda(), bf16_dn[l].cuda(),
                hot_mask_l=hot128_mask[l], cold_quant_fn=quant_dequant_nf2_als_g32,
                use_cocomp=use_cc,
                skip_tau_cal=(skip_cal[l] if skip_cal else 0.0),
                hot_protected_cal=True, ridge_alpha=0.25,
            )
            layers[l].mlp.experts.down_proj.data.copy_(q_dn_l)
        print(f"  Quantized + co-compensated 40L in {time.time() - t_v:.1f}s. Evaluating 57K PPL...", flush=True)
        ppl0, _ = eval_57k_ppl("normal")
        ppl_s35, sp35 = eval_57k_ppl("hot_cold_skip", hot128_mask, taus_35)  # ~26% total dual-skip
        ppl_s45, sp45 = eval_57k_ppl("hot_cold_skip", hot128_mask, taus_45)  # ~34% total dual-skip
        gens = gen_samples("hot_cold_skip", hot128_mask, taus_45) if use_cc else {}
        eff35 = round(3.00 - (2.0 / 3.0) * 2.50 * (sp35 / 100.0), 2)
        eff45 = round(3.00 - (2.0 / 3.0) * 2.50 * (sp45 / 100.0), 2)
        entry = {
            "id": tag, "stored_bpw": 3.00,
            "ppl_0skip": ppl0,
            "dual_skip_c35": {"actual_skip_pct": sp35, "eff_bpw": eff35, "ppl_57k": ppl_s35},
            "dual_skip_c45": {"actual_skip_pct": sp45, "eff_bpw": eff45, "ppl_57k": ppl_s45},
            "generations_c45": gens,
        }
        all_results["variants"].append(entry)
        save_ckpt()
        print(f"  [{tag}] 0%-Skip={ppl0} | DualSkip({sp35}%, {eff35}b)={ppl_s35} | DualSkip({sp45}%, {eff45}b)={ppl_s45}", flush=True)

    del v3a_gu
    gc.collect()

    # =========================================================================
    # VARIANT GROUP B: Hybrid v3.0 (SubMoE-T2 SOTA GSQ-RCO W_gate/W_up +
    #   Skip-Aware Co-Compensated Column-Major W_down!)
    #   Tests BOTH:
    #     - V3-B1: T2 W_gate/W_up + Co-Comp Col-Major W_down (Hot128-Q4 + Cold384-NF2 = 3.00 bpw W_down)
    #     - V3-B2: T2 W_gate/W_up + Co-Comp Col-Major W_down (All Asym2-ALS = 3.00 bpw W_down, 0 Hot/Cold split!)
    # =========================================================================
    t2_gguf = "/vol/gguf_spliced/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf"
    if os.path.exists(t2_gguf):
        print(f"\n--- Loading SOTA SubMoE-T2 W_gate/W_up from {t2_gguf} ---", flush=True)
        gg = FastGGUF(t2_gguf)
        def load_t2_gu(l):
            g = gg.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
            u = gg.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
            return l, torch.cat([g, u], dim=1).to(torch.bfloat16)
        t2_gu = [None] * num_layers
        with ThreadPoolExecutor(max_workers=8) as pool:
            for l, gu_t in pool.map(load_t2_gu, range(num_layers)):
                t2_gu[l] = gu_t

        for tag, hm_opt, qfn, use_cc, skip_mode, skip_cal in [
            ("V3-B0_T2Hybrid_ColWdown_NoCoComp",   hot128_mask, quant_dequant_nf2_als_g32,   False, "uniform_skip", None),
            ("V3-B1_T2Hybrid_Hot128Col_CoComp",    hot128_mask, quant_dequant_nf2_als_g32,   True,  "hot_cold_skip", taus_45),
            ("V3-B2_T2Hybrid_UnifAsym2Col_CoComp", None,        quant_dequant_asym2_als_g32, True,  "uniform_skip", taus_35),
        ]:
            t_v = time.time()
            print(f"\n>>> Applying [{tag}] (use_cocomp={use_cc}) across 40 layers...", flush=True)
            for l in range(num_layers):
                q_gu_l = t2_gu[l].cuda()
                layers[l].mlp.experts.gate_up_proj.data.copy_(q_gu_l)
                q_dn_l = cocompensate_and_quantize_wdown_col(
                    l, q_gu_l, bf16_gu[l].cuda(), bf16_dn[l].cuda(),
                    hot_mask_l=(hm_opt[l] if hm_opt is not None else None),
                    cold_quant_fn=qfn,
                    use_cocomp=use_cc,
                    skip_tau_cal=(skip_cal[l] if skip_cal else 0.0),
                    hot_protected_cal=(hm_opt is not None),
                    ridge_alpha=0.25,
                )
                layers[l].mlp.experts.down_proj.data.copy_(q_dn_l)
            print(f"  Built 40L in {time.time() - t_v:.1f}s. Evaluating 57K PPL...", flush=True)
            ppl0, _ = eval_57k_ppl("normal")
            if skip_mode == "uniform_skip":
                ppl_a, sp_a = eval_57k_ppl("uniform_skip", None, taus_22)
                ppl_b, sp_b = eval_57k_ppl("uniform_skip", None, taus_35)
                gens = gen_samples("uniform_skip", None, taus_35) if use_cc else {}
            else:
                ppl_a, sp_a = eval_57k_ppl("hot_cold_skip", hot128_mask, taus_35)
                ppl_b, sp_b = eval_57k_ppl("hot_cold_skip", hot128_mask, taus_45)
                gens = gen_samples("hot_cold_skip", hot128_mask, taus_45) if use_cc else {}
            entry = {
                "id": tag, "stored_bpw": 3.12,
                "ppl_0skip": ppl0,
                "dual_skip_mild": {"actual_skip_pct": sp_a, "ppl_57k": ppl_a},
                "dual_skip_agg":  {"actual_skip_pct": sp_b, "ppl_57k": ppl_b},
                "generations": gens,
            }
            all_results["variants"].append(entry)
            save_ckpt()
            print(f"  [{tag}] 0%-Skip={ppl0} | DualSkip({sp_a}%)={ppl_a} | DualSkip({sp_b}%)={ppl_b}", flush=True)

    all_results["elapsed_sec"] = round(time.time() - t0, 1)
    save_ckpt()
    print(f"\n=== EXP 18 COMPLETE in {all_results['elapsed_sec']}s ===", flush=True)
    return all_results


@app.local_entrypoint()
def main():
    res = run_v3_quality_gate.remote()
    out_path = os.path.join(REPO_ROOT, "results", "qwen4_exp18_v3_quality_gate.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}")
