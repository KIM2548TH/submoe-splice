"""
Experiment 24b: Diagnosing Qwen3-30B-A3B Column-Major W_down Collapse (PPL 333 -> ~11)
& Testing Training-Free Residual-Channel Normalization (`RN-NF3-ALS`, 4 KB/layer = 0.0001 bpw!).

Hypothesis:
  In Exp 24, naive Column-Major Group-32 NF3-ALS collapsed on Qwen3-30B-A3B (EN PPL 333.5)
  even though the exact same code achieved EN 8.66 / Thai 17.98 on Qwen4-35B-A3B.
  Why? Unlike Qwen4's smooth residual stream, Qwen3-30B-A3B has massive residual-stream
  outlier channels along `d_model = 2048`. In row-major GGUF (groups along `d_ff`), each
  outlier channel is isolated in its own row; in column-major Group-32 (groups along `d_model`),
  one 50x-100x channel explodes the Group-32 scale and destroys its 31 normal neighbors!

Training-Free Exact Fix (`RN-NF3-ALS`):
  Factor a single per-layer residual-channel scale vector `r_l[m]` (shape `[d_model]`, shared across
  ALL 128 experts -> only 4 KB/layer = 0.0001 bpw, factored mathematically OUTSIDE the expert sum!):
      W_norm[e, m, n] = W_down[e, m, n] / r_l[m]   (equalized channels -> Group-32 NF3-ALS!)
      y_l[m] = r_l[m] * sum_{k, n in A_k} w_k * z_{k,n} * Q_NF3(W_norm[e_k, m, n])
"""

import json
import os
import time
import modal

app = modal.App("submoe-exp24b-qwen3-rn-nf3-outlier-fix")
vol = modal.Volume.from_name("submoe-qwen3-vol", create_if_missing=True)

# Reuses exact cached Exp 24 image (0s build!)
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "cmake", "g++", "build-essential")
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


@app.function(image=image, gpu="H200", memory=147456, timeout=1800, volumes={"/vol": vol})
def run_exp24b():
    import ctypes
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
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"=== EXP 24b: Qwen3-30B-A3B W_down OUTLIER DIAGNOSIS & RN-NF3-ALS FIX ({torch.cuda.get_device_name(0)}) ===", flush=True)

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

    class GGUFReader:
        _S = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def __init__(self, path):
            self.f = open(path, "rb")
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
            pos = 4
            ver, n_t, n_kv = struct.unpack_from("<IQQ", self.mm, pos)
            pos += 20
            align = 32

            def r_str():
                nonlocal pos
                n = struct.unpack_from("<Q", self.mm, pos)[0]
                pos += 8
                s = self.mm[pos:pos + n].decode("utf-8", errors="replace")
                pos += n
                return s

            def skip_val(t):
                nonlocal pos
                if t == 8:
                    r_str()
                elif t == 9:
                    et, cnt = struct.unpack_from("<IQ", self.mm, pos)
                    pos += 12
                    if et in self._S:
                        pos += self._S[et] * cnt
                    else:
                        for _ in range(cnt):
                            skip_val(et)
                else:
                    pos += self._S[t]

            for _ in range(n_kv):
                k = r_str()
                vt = struct.unpack_from("<I", self.mm, pos)[0]
                pos += 4
                if k == "general.alignment" and vt == 4:
                    align = struct.unpack_from("<I", self.mm, pos)[0]
                    pos += 4
                else:
                    skip_val(vt)
            self.tensors = {}
            for _ in range(n_t):
                name = r_str()
                nd = struct.unpack_from("<I", self.mm, pos)[0]
                pos += 4
                dims = struct.unpack_from(f"<{nd}Q", self.mm, pos)
                pos += 8 * nd
                tid, off = struct.unpack_from("<IQ", self.mm, pos)
                pos += 12
                self.tensors[name] = (dims, tid, off)
            self.data_off = ((pos + align - 1) // align) * align

        def tensor_bpw(self, name):
            _, tid, _ = self.tensors[name]
            return 8.0 * int(libggml.ggml_type_size(tid)) / int(libggml.ggml_blck_size(tid))

        def dequant_3d(self, name):
            dims, tid, off = self.tensors[name]
            d0, d1, d2 = int(dims[0]), int(dims[1]), int(dims[2])
            numel = d0 * d1 * d2
            bs = int(libggml.ggml_blck_size(tid))
            ts = int(libggml.ggml_type_size(tid))
            nbytes = (numel // bs) * ts
            raw = np.frombuffer(self.mm, dtype=np.uint8, count=nbytes, offset=self.data_off + off).copy()
            out = np.empty(numel, dtype=np.float32)
            libggml.ggml_get_type_traits(tid).contents.to_float(
                raw.ctypes.data_as(ctypes.c_void_p),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                numel,
            )
            return torch.from_numpy(out.reshape(d2, d1, d0))

    hf_dir = sorted(glob.glob("/vol/hf_cache/hub/models--Qwen--Qwen3-30B-A3B/snapshots/*"))[0]
    gguf_q4  = GGUFReader("/vol/gguf_qwen3/Qwen3-30B-A3B-Q4_K_S.gguf")
    gguf_iq2 = GGUFReader("/vol/gguf_qwen3/Qwen3-30B-A3B-UD-IQ2_XXS.gguf")

    tokenizer = AutoTokenizer.from_pretrained(hf_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    layers = model.model.layers
    num_layers, num_experts, d_model, d_ff, top_k = len(layers), 128, 2048, 768, 8

    # 1. DIAGNOSE W_down OUTLIERS ACROSS ALL 48 LAYERS!
    bf16_dn = [layers[l].mlp.experts.down_proj.data.cpu().clone() for l in range(num_layers)]
    diag = []
    for l in range(num_layers):
        w = bf16_dn[l].float()  # [128, 2048, 768]
        # Per-output-channel (d_model=2048) RMS and amax across experts & d_ff
        ch_rms = w.pow(2).mean(dim=(0, 2)).sqrt()   # [2048]
        ch_max = w.abs().amax(dim=(0, 2))           # [2048]
        # Per-neuron (d_ff=768) RMS
        nr_rms = w.pow(2).mean(dim=(0, 1)).sqrt()   # [768]
        # Also check naive vs RN-NF3 cosine similarity!
        diag.append({
            "layer": l,
            "ch_rms_max_over_med": round(float(ch_rms.max() / ch_rms.median().clamp(min=1e-9)), 2),
            "ch_max_over_med": round(float(ch_max.max() / ch_max.median().clamp(min=1e-9)), 2),
            "nr_rms_max_over_med": round(float(nr_rms.max() / nr_rms.median().clamp(min=1e-9)), 2),
            "global_max": round(float(w.abs().max()), 4),
            "global_rms": round(float(w.pow(2).mean().sqrt()), 5),
        })
    worst = sorted(diag, key=lambda d: d["ch_max_over_med"], reverse=True)[:8]
    print("W_down OUTLIER DIAGNOSIS (Top 8 most extreme layers along d_model):", flush=True)
    for d in worst:
        print(f"  L{d['layer']:2d}: ch_rms(max/med)={d['ch_rms_max_over_med']:6.2f}x | ch_max(max/med)={d['ch_max_over_med']:7.2f}x | global_max={d['global_max']:.4f} | rms={d['global_rms']:.5f}", flush=True)

    # ALSO CHECK: Compare bf16_dn[0] vs gguf_q4.dequant_3d("blk.0.ffn_down_exps.weight") cosine similarity!
    # (Verifies whether HF Qwen3Moe down_proj orientation/transpose matches GGUF!)
    q4_dn0 = gguf_q4.dequant_3d("blk.0.ffn_down_exps.weight").float()
    bf_dn0 = bf16_dn[0].float()
    cos_dn0 = float(F.cosine_similarity(bf_dn0.flatten().unsqueeze(0), q4_dn0.flatten().unsqueeze(0)).item())
    print(f"SANITY CHECK L0 cos(BF16 down_proj, GGUF Q4_K_S down_proj) = {cos_dn0:.6f} | shapes: bf16={tuple(bf_dn0.shape)}, q4={tuple(q4_dn0.shape)}", flush=True)

    # Check NF3 quantization cosine on L0 and worst layer (naive vs RN-NF3!)
    nf3_levels = torch.tensor([-1.0, -0.618489, -0.351807, -0.115723, 0.115723, 0.351807, 0.618489, 1.0], device="cuda", dtype=torch.float32)
    nf3_mids   = (0.5 * (nf3_levels[:-1] + nf3_levels[1:])).contiguous()
    nf2_levels = torch.tensor([-1.0, -0.333333, 0.333333, 1.0], device="cuda", dtype=torch.float32)
    nf2_mids   = (0.5 * (nf2_levels[:-1] + nf2_levels[1:])).contiguous()

    @torch.no_grad()
    def quant_col_major(w_bf16_e_dm_df, levels, mids, norm_mode="none"):
        w = w_bf16_e_dm_df.to(device="cuda", dtype=torch.float32)  # [E, d_model, d_ff]
        if norm_mode == "rms":
            # Per-layer residual-channel RMS (shape [1, d_model, 1] -> 4 KB/layer!)
            r = w.pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp(min=1e-7)
            w_n = w / r
        elif norm_mode == "amax":
            r = w.abs().amax(dim=(0, 2), keepdim=True).clamp(min=1e-7)
            w_n = w / r
        elif norm_mode == "hadamard_col":
            # Fast 32-element Walsh-Hadamard per Group-32? No, keep pure diagonal r_l[m] first!
            r = None
            w_n = w
        else:
            r = None
            w_n = w
        w_col = w_n.transpose(1, 2).contiguous()  # [E, d_ff, d_model]
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        s = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        for _ in range(2):
            codes = torch.bucketize(wg / s, mids)
            q = levels[codes]
            s = ((wg * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-7)).clamp(min=1e-7)
        codes = torch.bucketize(wg / s, mids)
        q_out = (levels[codes] * s).view(E, df, dm).transpose(1, 2).contiguous()  # [E, d_model, d_ff]
        if r is not None:
            q_out = q_out * r
        return q_out

    for l_chk in [0, worst[0]["layer"], 24, 47]:
        w_ref = bf16_dn[l_chk].cuda().float()
        c_none = float(F.cosine_similarity(w_ref.flatten().unsqueeze(0), quant_col_major(bf16_dn[l_chk], nf3_levels, nf3_mids, "none").flatten().unsqueeze(0)).item())
        c_rms  = float(F.cosine_similarity(w_ref.flatten().unsqueeze(0), quant_col_major(bf16_dn[l_chk], nf3_levels, nf3_mids, "rms").flatten().unsqueeze(0)).item())
        c_amax = float(F.cosine_similarity(w_ref.flatten().unsqueeze(0), quant_col_major(bf16_dn[l_chk], nf3_levels, nf3_mids, "amax").flatten().unsqueeze(0)).item())
        print(f"  NF3 Quant Cos L{l_chk:2d}: naive={c_none:.6f} | RN-rms={c_rms:.6f} | RN-amax={c_amax:.6f}", flush=True)

    # Check if naive quant_col_major in Exp 24 actually had a `s -> 0` NaN/Inf bug in ANY layer!
    nan_layers = []
    for l in range(num_layers):
        w_col = bf16_dn[l].cuda().float().transpose(1, 2).contiguous()
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        s = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        for _ in range(2):
            codes = torch.bucketize(wg / s, nf3_mids)
            q = nf3_levels[codes]
            s = (wg * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-7)
        codes = torch.bucketize(wg / s, nf3_mids)
        q_bad = (nf3_levels[codes] * s)
        n_nan = int(torch.isnan(q_bad).sum().item())
        n_inf = int(torch.isinf(q_bad).sum().item())
        n_zero_s = int((s <= 0).sum().item())
        if n_nan or n_inf or n_zero_s:
            nan_layers.append((l, n_nan, n_inf, n_zero_s))
    print(f"EXP 24 BUG CHECK (unclamped s<=0 / NaN / Inf): {len(nan_layers)} layers affected -> {nan_layers[:10]}", flush=True)

    # Print exact Unsloth UD-IQ2_XXS per-layer ffn_down_exps bpw so we see which layers Unsloth protects!
    iq2_dn_bpws = [(l, round(gguf_iq2.tensor_bpw(f"blk.{l}.ffn_down_exps.weight"), 2)) for l in range(num_layers)]
    hi_dn_layers = [x for x in iq2_dn_bpws if x[1] > 2.5]
    print(f"Unsloth UD-IQ2_XXS protected ffn_down layers (>2.5 bpw, {len(hi_dn_layers)}/48): {hi_dn_layers[:16]}", flush=True)

    # 2. Prepare 8K cal + exact 57,344 held-out PPL tokens (EN 24K + Py 16K + Thai 16K)
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cal_ids = tokenizer.encode("\n\n".join(x for x in wt_val["text"] if len(x.strip()) > 30), add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i:i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]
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
            if th_chars >= 110000:
                break
    thai_ids = torch.tensor(tokenizer.encode("\n\n".join(th_parts), add_special_tokens=False)[:16384], dtype=torch.long)

    # Fast instrumentation for calibration & uniform skip
    class Ctrl:
        mode = "normal"
        taus = None
        skip_num = 0
        skip_den = 0
    ctrl = Ctrl()
    layer_gate_e = np.zeros(num_layers, dtype=np.float64)
    layer_up_e   = np.zeros(num_layers, dtype=np.float64)
    gate_samples = [[] for _ in range(num_layers)]

    def make_mlp_fwd(l_idx):
        def _mlp_fwd(self_mlp, hidden_states):
            B, S, H = hidden_states.shape
            x_flat = hidden_states.view(-1, H)
            gate_out = self_mlp.gate(x_flat)
            if isinstance(gate_out, tuple):
                router_logits, routing_weights, selected_experts = gate_out
                routing_weights = routing_weights.to(hidden_states.dtype)
            else:
                router_logits = gate_out
                routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
                routing_weights, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
                routing_weights = (routing_weights / routing_weights.sum(dim=-1, keepdim=True)).to(hidden_states.dtype)

            final_hs = torch.zeros_like(x_flat)
            expert_mask = F.one_hot(selected_experts, num_classes=num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            g_buf = []
            ex_mod = self_mlp.experts
            for e_t in expert_hit:
                e_idx = int(e_t[0].item())
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                x = x_flat[token_idx]
                gate, up = F.linear(x, ex_mod.gate_up_proj[e_idx]).chunk(2, dim=-1)
                g_act = F.silu(gate)
                z = g_act * up
                if ctrl.mode == "cal":
                    layer_gate_e[l_idx] += float(g_act.detach().float().pow(2).sum().item())
                    layer_up_e[l_idx] += float(z.detach().float().pow(2).sum().item())
                    if len(g_buf) < 32:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "uniform_skip":
                    keep = g_act.abs() >= ctrl.taus[l_idx]
                    ctrl.skip_num += int((~keep).sum().item())
                    ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                out_e = F.linear(z, ex_mod.down_proj[e_idx]) * routing_weights[token_idx, top_k_pos, None]
                final_hs.index_add_(0, token_idx, out_e.to(final_hs.dtype))
            if ctrl.mode == "cal" and g_buf:
                gate_samples[l_idx].append(torch.cat(g_buf))
            return final_hs.reshape(B, S, H)
        return _mlp_fwd

    for l in range(num_layers):
        layers[l].mlp.forward = types.MethodType(make_mlp_fwd(l), layers[l].mlp)

    ctrl.mode = "cal"
    with torch.no_grad():
        for i in range(0, len(cal_chunks), 4):
            _ = model(input_ids=torch.cat(cal_chunks[i:i + 4], dim=0).cuda(), use_cache=False)
    ctrl.mode = "normal"
    taus_22 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
    taus_35 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.35).item()) for l in range(num_layers)]

    # Compute exact T2 30/96 sensitivity set (multithreaded CPU dequant!)
    def load_pair(l):
        ig = gguf_iq2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        iu = gguf_iq2.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        qg = gguf_q4.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        qu = gguf_q4.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        sg = float((qg - ig).pow(2).mean().item()) * float(layer_gate_e[l])
        su = float((qu - iu).pow(2).mean().item()) * float(layer_up_e[l])
        return l, ig, iu, qg, qu, sg, su

    t_dq = time.time()
    iq2_gu, q4_gu, t2_scores = [None] * num_layers, [None] * num_layers, []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for l, ig, iu, qg, qu, sg, su in pool.map(load_pair, range(num_layers)):
            iq2_gu[l] = (ig.to(torch.bfloat16), iu.to(torch.bfloat16))
            q4_gu[l]  = (qg.to(torch.bfloat16), qu.to(torch.bfloat16))
            t2_scores.append((sg, l, "gate"))
            t2_scores.append((su, l, "up"))
    t2_scores.sort(reverse=True)
    t2_set = {(l, kind) for _, l, kind in t2_scores[:30]}
    print(f"Multithreaded GGUF dequant done in {time.time() - t_dq:.1f}s", flush=True)

    @torch.no_grad()
    def eval_57k(mode="normal", taus=None):
        ctrl.mode, ctrl.taus = mode, taus
        ctrl.skip_num, ctrl.skip_den = 0, 0
        def _p(ids, seq_len=512, bs=8):
            chunks = [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]
            tot_nll, tot_tok = 0.0, 0
            for i in range(0, len(chunks), bs):
                b = torch.stack(chunks[i:i + bs]).cuda()
                logits = model(input_ids=b, use_cache=False).logits
                tot_nll += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), b[:, 1:].reshape(-1), reduction="sum").item())
                tot_tok += int(b.shape[0] * (b.shape[1] - 1))
            return round(math.exp(tot_nll / max(tot_tok, 1)), 3)
        ppl = {"en_24k": _p(en_ids), "python_16k": _p(code_ids), "thai_wiki_16k": _p(thai_ids)}
        sp = round(100.0 * ctrl.skip_num / max(ctrl.skip_den, 1), 2) if ctrl.skip_den else 0.0
        ctrl.mode = "normal"
        return ppl, sp

    @torch.no_grad()
    def gen_3(mode="normal", taus=None):
        ctrl.mode, ctrl.taus = mode, taus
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

    @torch.no_grad()
    def apply_variant(use_t2, levels, mids, norm_mode):
        for l in range(num_layers):
            wg = q4_gu[l][0] if (use_t2 and (l, "gate") in t2_set) else iq2_gu[l][0]
            wu = q4_gu[l][1] if (use_t2 and (l, "up")   in t2_set) else iq2_gu[l][1]
            wd = quant_col_major(bf16_dn[l], levels, mids, norm_mode)
            ex = layers[l].mlp.experts
            ex.gate_up_proj.data.copy_(torch.cat([wg, wu], dim=1).to("cuda"))
            ex.down_proj.data.copy_(wd.to(torch.bfloat16))

    variants = []

    # Test 1: Pure clamped NF3 (norm_mode="none") on UD-IQ2_XXS -> isolates whether Exp 24 was s<=0 bug OR true outlier!
    apply_variant(False, nf3_levels, nf3_mids, "none")
    p_none_0, _ = eval_57k("normal")
    print(f"  [Test 1: Clamped Naive NF3 on UD-IQ2_XXS, 0% skip] PPL={p_none_0}", flush=True)
    variants.append({"id": "Naive_NF3_Clamped_IQ2_0skip", "ppl_57k": p_none_0})

    # Test 2: RN-NF3-ALS (rms per-layer residual normalization!) on UD-IQ2_XXS @ 0%, 22%, 35% Dual-Skip
    apply_variant(False, nf3_levels, nf3_mids, "rms")
    p_rn_0, _ = eval_57k("normal")
    p_rn_22, sp_rn_22 = eval_57k("uniform_skip", taus_22)
    p_rn_35, sp_rn_35 = eval_57k("uniform_skip", taus_35)
    g_rn_22 = gen_3("uniform_skip", taus_22)
    g_rn_35 = gen_3("uniform_skip", taus_35)
    print(f"  [Test 2: RN-NF3-ALS (rms) on UD-IQ2_XXS] 0%={p_rn_0} | 22%({sp_rn_22}%)={p_rn_22} | 35%({sp_rn_35}%)={p_rn_35}", flush=True)
    variants.append({
        "id": "RN_NF3_RMS_IQ2",
        "ppl_0skip": p_rn_0,
        "dual_skip_22": {"skip_pct": sp_rn_22, "ppl_57k": p_rn_22, "generations": g_rn_22},
        "dual_skip_35": {"skip_pct": sp_rn_35, "ppl_57k": p_rn_35, "generations": g_rn_35},
    })

    # Test 3: RN-NF3-ALS (rms) on T2 (V3-3B-T2!) @ 0%, 22%, 35% Dual-Skip
    apply_variant(True, nf3_levels, nf3_mids, "rms")
    p_t2_0, _ = eval_57k("normal")
    p_t2_22, sp_t2_22 = eval_57k("uniform_skip", taus_22)
    p_t2_35, sp_t2_35 = eval_57k("uniform_skip", taus_35)
    g_t2_22 = gen_3("uniform_skip", taus_22)
    g_t2_35 = gen_3("uniform_skip", taus_35)
    print(f"  [Test 3: RN-NF3-ALS (rms) V3-3B-T2] 0%={p_t2_0} | 22%({sp_t2_22}%)={p_t2_22} | 35%({sp_t2_35}%)={p_t2_35}", flush=True)
    variants.append({
        "id": "RN_NF3_RMS_V3_T2",
        "ppl_0skip": p_t2_0,
        "dual_skip_22": {"skip_pct": sp_t2_22, "ppl_57k": p_t2_22, "generations": g_t2_22},
        "dual_skip_35": {"skip_pct": sp_t2_35, "ppl_57k": p_t2_35, "generations": g_t2_35},
    })

    # Helper: Column-Major Q4_0 (Group-32 symmetric 4-bit, 4.50 bpw, full Dual-Skip compatible!)
    @torch.no_grad()
    def quant_col_q4_0(w_bf16_e_dm_df):
        w_col = w_bf16_e_dm_df.to(device="cuda", dtype=torch.float32).transpose(1, 2).contiguous()
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        s = (wg.abs().amax(dim=-1, keepdim=True) / 7.5).clamp(min=1e-7)
        q = torch.clamp(torch.round(wg / s), -8.0, 7.0)
        return (q * s).view(E, df, dm).transpose(1, 2).contiguous()

    # Test 5: Outlier-Protected Hybrid Col-Major W_down!
    # Keep top-8 outlier W_down layers (by ch_max/med: L1,L2,L3,L47,etc.) at Col-Q4_0 (4.5b) or Q4_K_S,
    # and the remaining 40/48 layers at 3-bit RN-NF3-ALS (3.5b) -> avg W_down = 3.67 bpw, 100% Dual-Skip!
    top8_outlier_layers = {d["layer"] for d in worst[:8]}
    print(f"Top-8 outlier W_down layers (Col-Q4_0 protected): {sorted(top8_outlier_layers)}", flush=True)

    @torch.no_grad()
    def apply_hybrid(use_t2, protect_set, protect_kind="col_q4_0", norm_mode="rms"):
        for l in range(num_layers):
            wg = q4_gu[l][0] if (use_t2 and (l, "gate") in t2_set) else iq2_gu[l][0]
            wu = q4_gu[l][1] if (use_t2 and (l, "up")   in t2_set) else iq2_gu[l][1]
            if l in protect_set:
                wd = quant_col_q4_0(bf16_dn[l]) if protect_kind == "col_q4_0" else bf16_dn[l].cuda()
            else:
                wd = quant_col_major(bf16_dn[l], nf3_levels, nf3_mids, norm_mode)
            ex = layers[l].mlp.experts
            ex.gate_up_proj.data.copy_(torch.cat([wg, wu], dim=1).to("cuda"))
            ex.down_proj.data.copy_(wd.to(torch.bfloat16))

    # 5a: Test pure Col-Q4_0 across ALL 48 layers first (diagnostic: does 4-bit Col-Major work cleanly on Qwen3?)
    apply_hybrid(False, set(range(num_layers)), protect_kind="col_q4_0")
    p_colq4_0, _ = eval_57k("normal")
    print(f"  [Test 5a: ALL-48L Col-Q4_0 on UD-IQ2_XXS] 0%={p_colq4_0}", flush=True)
    variants.append({"id": "All48L_ColQ4_0_IQ2_0skip", "ppl_57k": p_colq4_0})

    # 5b: Hybrid Top-8 Outlier Col-Q4_0 + 40L RN-NF3-ALS on V3-3B-T2 @ 0%, 22%, 35% Dual-Skip!
    apply_hybrid(True, top8_outlier_layers, protect_kind="col_q4_0", norm_mode="rms")
    p_hyb_0, _ = eval_57k("normal")
    p_hyb_22, sp_hyb_22 = eval_57k("uniform_skip", taus_22)
    p_hyb_35, sp_hyb_35 = eval_57k("uniform_skip", taus_35)
    g_hyb_22 = gen_3("uniform_skip", taus_22)
    print(f"  [Test 5b: Hybrid Top8-ColQ4 + 40L RN-NF3 V3-3B-T2] 0%={p_hyb_0} | 22%({sp_hyb_22}%)={p_hyb_22} | 35%({sp_hyb_35}%)={p_hyb_35}", flush=True)
    variants.append({
        "id": "Hybrid_Top8ColQ4_40LRNNF3_V3_T2",
        "protected_layers": sorted(top8_outlier_layers),
        "ppl_0skip": p_hyb_0,
        "dual_skip_22": {"skip_pct": sp_hyb_22, "ppl_57k": p_hyb_22, "generations": g_hyb_22},
        "dual_skip_35": {"skip_pct": sp_hyb_35, "ppl_57k": p_hyb_35},
    })

    # Test 4: 2-bit RN-NF2-ALS (rms) Control on UD-IQ2_XXS
    apply_variant(False, nf2_levels, nf2_mids, "rms")
    p_nf2_0, _ = eval_57k("normal")
    print(f"  [Test 4: 2-bit RN-NF2-ALS (rms) Control] 0%={p_nf2_0}", flush=True)
    variants.append({"id": "RN_NF2_RMS_Control_0skip", "ppl_57k": p_nf2_0})

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "model": "Qwen/Qwen3-30B-A3B (48L x 128E)",
        "sanity_cos_bf16_vs_q4_down0": round(cos_dn0, 6),
        "exp24_unclamped_s_bug_layers": nan_layers[:10],
        "outlier_diagnosis_top8": worst,
        "variants": variants,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/qwen3_30b_exp24b_rn_nf3_fix.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    vol.commit()
    print(f"=== EXP 24b COMPLETE in {out['elapsed_sec']}s ===", flush=True)
    return out


@app.local_entrypoint()
def main():
    res = run_exp24b.remote()
    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "qwen3_30b_exp24b_rn_nf3_fix.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}", flush=True)
