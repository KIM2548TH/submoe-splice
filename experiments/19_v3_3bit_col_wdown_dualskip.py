"""
Experiment 19: 3-bit Column-Major W_down Dual-Skip Quality Gate (~5 min, ~$0.40 on H200).

Tests the zero-new-budget shortcut discovered after Exp 18:
Instead of compressing Column-Major W_down to post-hoc 2-bit (which degraded Thai PPL
from 17.52 -> 20.89), keep W_gate/W_up in SOTA GSQ-RCO (`IQ2_S` or `SubMoE-T2`) and
quantize ONLY Column-Major W_down to 3-bit Group-32 Lloyd-Max NF3-ALS (3.50 bpw, 4x lower
MSE than 2-bit!).

When paired with 35% Dual-Skip (simultaneously skipping W_up[n] AND W_down[:, n]):
  - V3-3B-IQ2 (`IQ2_S` Gate/Up 2.50b + NF3 Col-Major W_down 3.50b):
      Stored = 2.83 bpw (~14.4 GB, smaller than SubMoE-T2 15.12 GB!)
      35% Dual-Skip Effective Read = 2.13 eff bpw (-15% LESS RAM read than IQ2_S 2.50 bpw!)
  - V3-3B-T2  (`SubMoE-T2` Gate/Up + NF3 Col-Major W_down 3.50b):
      35% Dual-Skip Effective Read ~ 2.50 eff bpw (matches IQ2_S read bandwidth!)
  - V3-3B-Hot128 (`SubMoE-T2` Gate/Up + Hot-128 Q4 4.50b + Cold-384 NF3 3.50b Col-Major W_down):
      Hot-Protected 45% Cold Dual-Skip (~34% total Dual-Skip).
"""

import json
import os
import time
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("submoe-exp19-3bit-col-wdown")
vol = modal.Volume.from_name("submoe-research-vol", create_if_missing=True)

# Reuses exact cached Exp 18 image (0s build!)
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


@app.function(image=image, gpu="H200", memory=196608, timeout=1800, volumes={"/vol": vol})
def run_exp19():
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
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    t0 = time.time()
    print(f"=== EXP 19: 3-BIT COLUMN-MAJOR W_DOWN DUAL-SKIP GATE ({torch.cuda.get_device_name(0)}) ===", flush=True)

    # Exact Gaussian Max-Lloyd 3-bit (8-level) centroids & decision midpoints (3.50 bpw = 14B / 32 weights!)
    NF3_GRID = torch.tensor(
        [-2.15195, -1.34391, -0.75601, -0.24509, 0.24509, 0.75601, 1.34391, 2.15195],
        device="cuda", dtype=torch.float32,
    )
    NF3_BOUNDS = torch.tensor(
        [-1.74793, -1.04996, -0.50055, 0.0, 0.50055, 1.04996, 1.74793],
        device="cuda", dtype=torch.float32,
    )

    @torch.no_grad()
    def quant_dequant_nf3_als_g32(w: torch.Tensor, n_iters: int = 3) -> torch.Tensor:
        """Group-32 3-bit Lloyd-Max NF3 with ALS optimal FP16 scale (exact 3.50 bpw)."""
        orig_shape = w.shape
        x = w.float().reshape(-1, 32)
        s = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        for _ in range(n_iters):
            idx = torch.bucketize(x / s, NF3_BOUNDS)
            c = NF3_GRID[idx]
            s = ((x * c).sum(dim=-1, keepdim=True) / (c * c).sum(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-8)
        s = s.to(torch.float16).float().clamp(min=1e-8)
        idx = torch.bucketize(x / s, NF3_BOUNDS)
        return (NF3_GRID[idx] * s).reshape(orig_shape).to(w.dtype)

    @torch.no_grad()
    def quant_dequant_q4_g32(w: torch.Tensor) -> torch.Tensor:
        """Group-32 symmetric 4-bit (4.50 bpw) with optimal MSE clipping."""
        orig_shape = w.shape
        x = w.float().reshape(-1, 32)
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        best_err = torch.full((x.shape[0], 1), float("inf"), device=x.device, dtype=torch.float32)
        best_q = torch.empty_like(x)
        for alpha in (1.0, 0.92, 0.85, 0.78, 0.72):
            s = (amax * alpha / 7.5).to(torch.float16).float().clamp(min=1e-8)
            q = torch.round(x / s).clamp(-8, 7) * s
            err = (x - q).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_q = torch.where(better, q, best_q)
        return best_q.reshape(orig_shape).to(w.dtype)

    # Fast GGUF reader via libggml-base.so
    libggml = ctypes.CDLL("/opt/libggml-base.so")
    libggml.ggml_type_size.argtypes = [ctypes.c_int]; libggml.ggml_type_size.restype = ctypes.c_size_t
    libggml.ggml_blck_size.argtypes = [ctypes.c_int]; libggml.ggml_blck_size.restype = ctypes.c_int64
    libggml.ggml_get_type_traits.argtypes = [ctypes.c_int]

    class GgmlTypeTraits(ctypes.Structure):
        _fields_ = [
            ("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64),
            ("blck_size_interleave", ctypes.c_int64), ("type_size", ctypes.c_size_t),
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
            magic, _ = struct.unpack_from("<4sI", mm, off); off += 8; assert magic == b"GGUF"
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
                else: skip_val(vt)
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
            d0, d1, d2 = info["dims"]; numel = d0 * d1 * d2
            raw = np.frombuffer(self.mm, dtype=np.uint8, count=info["nbytes"], offset=info["offset"]).copy()
            out = np.empty(numel, dtype=np.float32)
            libggml.ggml_get_type_traits(info["tid"]).contents.to_float(
                raw.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), numel
            )
            return torch.from_numpy(out.reshape(d2, d1, d0))

    # Load BF16 Qwen4-35B-A3B on H200
    snap_cands = sorted(glob.glob("/vol/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*"))
    hf_dir = snap_cands[0] if snap_cands else snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id = tokenizer.eos_token_id

    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    layers = model.model.layers
    num_layers, num_experts, d_model, d_ff = len(layers), 256, 2048, 512
    print(f"Loaded BF16 in {time.time() - t0:.1f}s", flush=True)

    # Pre-quantize BF16 W_down into Column-Major NF3-ALS (3.50 bpw) ONCE (~12s!) and also keep BF16 W_down for Hot128!
    bf16_dn = [layers[l].mlp.experts.down_proj.data.cpu().clone() for l in range(num_layers)]

    # Prepare Calibration (8K) & 57K Held-Out Eval Corpora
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
            if th_chars >= 110000: break
    thai_ids = torch.tensor(tokenizer.encode("\n\n".join(th_parts), add_special_tokens=False)[:16384], dtype=torch.long)

    # Instrumentation for calibration & Dual-Skip evaluation
    neuron_energy = torch.zeros((num_layers, num_experts, d_ff), dtype=torch.float32)
    gate_samples = [[] for _ in range(num_layers)]

    class Ctrl:
        mode = "normal"
        hot_mask = None
        taus = None
        skip_num = 0
        skip_den = 0
    ctrl = Ctrl()

    def make_fwd(l_idx):
        def _fwd(self_ex, hidden_states, top_k_index, top_k_weights):
            final_hs = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self_ex.num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            g_buf = []
            for e_t in expert_hit:
                e_idx = int(e_t[0].item())
                if e_idx == self_ex.num_experts: continue
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                x = hidden_states[token_idx]
                gate, up = F.linear(x, self_ex.gate_up_proj[e_idx]).chunk(2, dim=-1)
                g_act = self_ex.act_fn(gate)
                z = g_act * up
                if ctrl.mode == "cal":
                    neuron_energy[l_idx, e_idx] += z.detach().float().pow(2).sum(dim=0).cpu()
                    if len(g_buf) < 32:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "uniform_skip":
                    keep = g_act.abs() >= ctrl.taus[l_idx]
                    ctrl.skip_num += int((~keep).sum().item()); ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                elif ctrl.mode == "hot_cold_skip":
                    keep = ctrl.hot_mask[l_idx, e_idx].unsqueeze(0) | (g_act.abs() >= ctrl.taus[l_idx])
                    ctrl.skip_num += int((~keep).sum().item()); ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                out_e = F.linear(z, self_ex.down_proj[e_idx]) * top_k_weights[token_idx, top_k_pos, None]
                final_hs.index_add_(0, token_idx, out_e.to(final_hs.dtype))
            if ctrl.mode == "cal" and g_buf:
                gate_samples[l_idx].append(torch.cat(g_buf))
            return final_hs
        return _fwd

    for l in range(num_layers):
        layers[l].mlp.experts.forward = types.MethodType(make_fwd(l), layers[l].mlp.experts)

    # Quick 12s calibration on BF16 for gate thresholds & hot-128 mask
    ctrl.mode = "cal"
    with torch.no_grad():
        for i in range(0, len(cal_chunks), 4):
            _ = model(input_ids=torch.cat(cal_chunks[i:i + 4], dim=0).cuda(), use_cache=False)
    ctrl.mode = "normal"
    taus_22 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
    taus_35 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.35).item()) for l in range(num_layers)]
    taus_45 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.45).item()) for l in range(num_layers)]
    hot128_mask = torch.zeros((num_layers, num_experts, d_ff), dtype=torch.bool, device="cuda")
    for l in range(num_layers):
        top_idx = torch.topk(neuron_energy[l].cuda(), k=128, dim=-1).indices
        hot128_mask[l].scatter_(1, top_idx, True)
    print(f"Calibration done in {time.time() - t0:.1f}s", flush=True)

    @torch.no_grad()
    def eval_57k(mode="normal", hm=None, taus=None):
        ctrl.mode, ctrl.hot_mask, ctrl.taus = mode, hm, taus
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
    def gen_3(mode="normal", hm=None, taus=None):
        ctrl.mode, ctrl.hot_mask, ctrl.taus = mode, hm, taus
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

    # Quantize all 40 layers of W_down into Column-Major NF3-ALS (3.50 bpw) along d_model=2048!
    t_q = time.time()
    for l in range(num_layers):
        w_col = bf16_dn[l].cuda().transpose(1, 2).contiguous()  # [E, d_ff, d_model]
        w_col_q = quant_dequant_nf3_als_g32(w_col)
        layers[l].mlp.experts.down_proj.data.copy_(w_col_q.transpose(1, 2).contiguous())
    print(f"Quantized all 40L Column-Major NF3-ALS W_down (3.50 bpw) in {time.time() - t_q:.1f}s", flush=True)

    def load_gguf_gu(path: str):
        gg = FastGGUF(path)
        def _load(l):
            g = gg.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
            u = gg.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
            return l, torch.cat([g, u], dim=1).to(torch.bfloat16)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for l, gu_t in pool.map(_load, range(num_layers)):
                layers[l].mlp.experts.gate_up_proj.data.copy_(gu_t.cuda())

    iq2_hits = glob.glob("/vol/gguf_cache/**/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", recursive=True)
    iq2_path = iq2_hits[0]
    t2_path = "/vol/gguf_spliced/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf"

    out = {"gpu": torch.cuda.get_device_name(0), "variants": []}

    # 1. V3-3B-IQ2: IQ2_S Gate/Up (2.50b) + NF3-ALS 3-bit Col-Major W_down (3.50b) -> Stored 2.83 bpw!
    print("\n>>> [1/3] V3-3B-IQ2 (IQ2_S Gate/Up + 3-bit NF3 Col-Major W_down, 2.83 bpw stored)...", flush=True)
    load_gguf_gu(iq2_path)
    p0, _ = eval_57k("normal")
    p22, sp22 = eval_57k("uniform_skip", None, taus_22)
    p35, sp35 = eval_57k("uniform_skip", None, taus_35)
    g35 = gen_3("uniform_skip", None, taus_35)
    eff22 = round((2.50 + (1 - sp22/100)*2.50 + (1 - sp22/100)*3.50) / 3.0, 2)
    eff35 = round((2.50 + (1 - sp35/100)*2.50 + (1 - sp35/100)*3.50) / 3.0, 2)
    out["variants"].append({
        "id": "V3-3B-IQ2", "stored_bpw": 2.83,
        "ppl_0skip": p0,
        "dual_skip_22": {"actual_skip_pct": sp22, "eff_bpw": eff22, "ppl_57k": p22},
        "dual_skip_35": {"actual_skip_pct": sp35, "eff_bpw": eff35, "ppl_57k": p35},
        "generations_35": g35,
    })
    print(f"  [V3-3B-IQ2] 0%={p0} | 22%({eff22}b)={p22} | 35%({eff35}b)={p35}", flush=True)

    # 2. V3-3B-T2: SubMoE-T2 Gate/Up + NF3-ALS 3-bit Col-Major W_down (3.50b) -> Stored ~3.15 bpw!
    print("\n>>> [2/3] V3-3B-T2 (SubMoE-T2 Gate/Up + 3-bit NF3 Col-Major W_down, ~3.15 bpw stored)...", flush=True)
    load_gguf_gu(t2_path)
    p0, _ = eval_57k("normal")
    p22, sp22 = eval_57k("uniform_skip", None, taus_22)
    p35, sp35 = eval_57k("uniform_skip", None, taus_35)
    g22 = gen_3("uniform_skip", None, taus_22)
    g35 = gen_3("uniform_skip", None, taus_35)
    eff22 = round((3.21 + (1 - sp22/100)*3.21 + (1 - sp22/100)*3.50) / 3.0, 2)
    eff35 = round((3.21 + (1 - sp35/100)*3.21 + (1 - sp35/100)*3.50) / 3.0, 2)
    out["variants"].append({
        "id": "V3-3B-T2", "stored_bpw": 3.31,
        "ppl_0skip": p0,
        "dual_skip_22": {"actual_skip_pct": sp22, "eff_bpw": eff22, "ppl_57k": p22},
        "dual_skip_35": {"actual_skip_pct": sp35, "eff_bpw": eff35, "ppl_57k": p35},
        "generations_22": g22, "generations_35": g35,
    })
    print(f"  [V3-3B-T2] 0%={p0} | 22%({eff22}b)={p22} | 35%({eff35}b)={p35}", flush=True)

    # 3. V3-3B-Hot128: SubMoE-T2 Gate/Up + Hot-128 Q4 (4.50b) + Cold-384 NF3 (3.50b) Col-Major W_down!
    print("\n>>> [3/3] V3-3B-Hot128 (T2 Gate/Up + Hot128-Q4/Cold384-NF3 Col-Major W_down)...", flush=True)
    for l in range(num_layers):
        w_col = bf16_dn[l].cuda().transpose(1, 2).contiguous()
        fw = w_col.reshape(-1, d_model)
        fm = hot128_mask[l].reshape(-1)
        fq = torch.empty_like(fw)
        fq[fm] = quant_dequant_q4_g32(fw[fm])
        fq[~fm] = quant_dequant_nf3_als_g32(fw[~fm])
        layers[l].mlp.experts.down_proj.data.copy_(fq.reshape(num_experts, d_ff, d_model).transpose(1, 2).contiguous())
    p0, _ = eval_57k("normal")
    p45, sp45 = eval_57k("hot_cold_skip", hot128_mask, taus_45)
    g45 = gen_3("hot_cold_skip", hot128_mask, taus_45)
    out["variants"].append({
        "id": "V3-3B-Hot128", "stored_bpw": 3.39,
        "ppl_0skip": p0,
        "dual_skip_hotprot_c45": {"actual_skip_pct": sp45, "ppl_57k": p45},
        "generations_c45": g45,
    })
    print(f"  [V3-3B-Hot128] 0%={p0} | HotProt-c45({sp45}%)={p45}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/qwen4_exp19_3bit_col_wdown.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    vol.commit()
    print(f"\n=== EXP 19 COMPLETE in {out['elapsed_sec']}s ===", flush=True)
    return out


@app.local_entrypoint()
def main():
    res = run_exp19.remote()
    out_path = os.path.join(REPO_ROOT, "results", "qwen4_exp19_3bit_col_wdown.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}")
