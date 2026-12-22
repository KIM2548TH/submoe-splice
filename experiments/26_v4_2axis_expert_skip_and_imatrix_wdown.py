"""
Experiment 26 (v4.0 Gatekeeper):
  Track A: 2-Axis Dynamic MoE Skip (Top-p / Rel-Threshold Expert Skip x SwiGLU Neuron Skip)
           on Q4_K_S, v2.6 SubMoE-T2, and v3.2 V3-3B-T2 (Zero Weight Modification!)
  Track B: Activation-Weighted (`imatrix`) Mixed Column-Major W_down
           (Hot-NF3/Cold-NF2 & Hot-ColQ4/Cold-NF2 & Pure-NF2) + 2-Axis Skip -> < 1.9 eff bpw!

Evaluates 57,344 held-out tokens (WikiText-2 EN 24K, Python 16K, Thai Wiki 16K),
bilingual generation sanity, AND 124K Bilingual NIAH (32K/64K/124K) on the best sweet spots.
"""

import json
import os
import time
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("submoe-exp26-v4-2axis-and-imatrix-wdown")
vol = modal.Volume.from_name("submoe-qwen3-vol", create_if_missing=True)

# Exact same image layers as Exp 23 -> instant cached container startup!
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
    .pip_install("lm-eval==0.4.13", "scipy>=1.14.0")
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_HUB_CACHE": "/vol/hf_cache/hub",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file(
        os.path.join(REPO_ROOT, "configs", "qwen4_t2_25tensors.json"),
        remote_path="/root/qwen4_t2_25tensors.json",
    )
)


@app.function(image=image, gpu="H200", memory=147456, timeout=3600, volumes={"/vol": vol})
def run_exp26():
    import ctypes
    import gc
    import math
    import mmap
    import struct
    import types
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    t0 = time.time()
    print(f"=== EXP 26: 2-AXIS EXPERTxNEURON SKIP + IMATRIX COL-WDOWN ({torch.cuda.get_device_name(0)}) ===", flush=True)

    # 1. Native libggml-base.so bit-exact GGUF dequantizer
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
            return torch.from_numpy(out.reshape(d2, d1, d0)).to(torch.bfloat16)

    # 2. Load cached Qwen4-35B-A3B BF16 + GSQ-RCO GGUFs from /vol
    os.makedirs("/vol/gguf_qwen4", exist_ok=True)
    hf_dir = snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    q4_path  = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    iq2_path = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    gguf_q4  = GGUFReader(q4_path)
    gguf_iq2 = GGUFReader(iq2_path)
    with open("/root/qwen4_t2_25tensors.json") as f:
        t2_set = set(json.load(f)["tensors"])

    tokenizer = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    num_experts, d_model, d_ff = 256, 2048, 512
    bf16_dn = [layers[l].mlp.experts.down_proj.data.cpu().clone() for l in range(num_layers)]
    print(f"Loaded Qwen4-35B-A3B BF16 + GGUFs in {time.time() - t0:.1f}s", flush=True)

    # 3. Build 57,344-token 3-domain held-out PPL suite + calibration chunks + 124K haystack
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    cal_ids = tokenizer.encode("\n\n".join(x for x in wt_val["text"] if len(x.strip()) > 30), add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i:i + 512]], dtype=torch.long) for i in range(0, 16 * 512, 512)]

    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    en_ids = tokenizer.encode("\n\n".join(x for x in wt_test["text"] if len(x.strip()) > 20), add_special_tokens=False)
    en_chunks = [torch.tensor([en_ids[i:i + 512]], dtype=torch.long) for i in range(0, 48 * 512, 512)]  # 24,576 tok

    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_text = "\n\n".join(x["output"] for x in py_ds.select(range(800)) if len(x["output"]) > 120)
    py_ids = tokenizer.encode(py_text, add_special_tokens=False)
    py_chunks = [torch.tensor([py_ids[i:i + 512]], dtype=torch.long) for i in range(0, 32 * 512, 512)]  # 16,384 tok

    th_ds = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    th_parts = []
    for row in th_ds:
        if len(row["text"]) > 400:
            th_parts.append(row["text"])
        if len(th_parts) >= 80:
            break
    th_ids = tokenizer.encode("\n\n".join(th_parts), add_special_tokens=False)
    th_chunks = [torch.tensor([th_ids[i:i + 512]], dtype=torch.long) for i in range(0, 32 * 512, 512)]  # 16,384 tok

    # Mixed EN+Py+Thai imatrix calibration (24 chunks = 12K tokens, disjoint from test tail)
    imat_chunks = cal_chunks[:8] + [torch.tensor([py_ids[32 * 512 + i:32 * 512 + i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)] + [torch.tensor([th_ids[32 * 512 + i:32 * 512 + i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    hay_ids = tokenizer.encode("\n\n".join(x for x in wt_train["text"] if len(x.strip()) > 60), add_special_tokens=False)
    while len(hay_ids) < 135000:
        hay_ids = hay_ids + hay_ids
    print(f"Prepared 57K PPL suite (EN={len(en_chunks)*512}, Py={len(py_chunks)*512}, Th={len(th_chunks)*512}) + 12K imatrix + 135K haystack", flush=True)

    # 4. Unified 2-Axis Controller (Dynamic Expert Skip + Neuron Gate-Skip + imatrix collector)
    class Ctrl:
        mode = "normal"          # normal | cal_gate | cal_imat | skip
        taus = None              # per-layer neuron skip threshold (or None)
        exp_mode = "none"        # none | top_p | rel_thresh
        exp_val = 1.0            # top_p (e.g. 0.88) or rel_thresh (e.g. 0.05)
        exp_min_k = 4            # minimum experts always kept
        exp_renorm = True        # renormalize kept expert weights to preserve sum
        gate_samples = [[] for _ in range(num_layers)]
        imat_z2 = None           # [L, E, d_ff] float32 accumulated E[z^2]
        imat_cnt = None          # [L, E] float32
        exp_skip_num = 0
        exp_skip_den = 0
        nrn_skip_num = 0
        nrn_skip_den = 0

        def reset_stats(self):
            self.exp_skip_num = 0
            self.exp_skip_den = 0
            self.nrn_skip_num = 0
            self.nrn_skip_den = 0

    ctrl = Ctrl()

    def apply_expert_skip(top_k_index, top_k_weights):
        """
        top_k_index:   [N, K]
        top_k_weights: [N, K] (already normalized/softmaxed by router)
        Returns (masked_index, masked_weights) where skipped slots have id = num_experts (sentinel) and w = 0.
        """
        if ctrl.exp_mode == "none":
            return top_k_index, top_k_weights

        N, K = top_k_weights.shape
        w = top_k_weights.float()
        # Sort descending per token so we always keep the highest-weight experts!
        w_sorted, order = torch.sort(w, dim=-1, descending=True)
        idx_sorted = torch.gather(top_k_index, -1, order)

        if ctrl.exp_mode == "top_p":
            # Keep smallest prefix whose cumulative weight reaches exp_val * sum(w), and at least min_k
            w_sum = w_sorted.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            cdf_prev = torch.cumsum(w_sorted / w_sum, dim=-1) - (w_sorted / w_sum)
            keep = cdf_prev < ctrl.exp_val
        elif ctrl.exp_mode == "rel_thresh":
            w_max = w_sorted[:, :1].clamp(min=1e-8)
            keep = (w_sorted / w_max) >= ctrl.exp_val
        else:
            keep = torch.ones_like(w_sorted, dtype=torch.bool)

        if ctrl.exp_min_k > 0:
            keep[:, :min(ctrl.exp_min_k, K)] = True

        ctrl.exp_skip_num += int((~keep).sum().item())
        ctrl.exp_skip_den += int(keep.numel())

        w_kept = w_sorted * keep.float()
        if ctrl.exp_renorm:
            orig_sum = w_sorted.sum(dim=-1, keepdim=True)
            new_sum = w_kept.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            w_kept = w_kept * (orig_sum / new_sum)

        # Sentinel expert ID = num_experts (skipped completely in loop!)
        sentinel = torch.full_like(idx_sorted, num_experts)
        idx_out = torch.where(keep, idx_sorted, sentinel)
        return idx_out, w_kept.to(top_k_weights.dtype)

    def make_experts_fwd(l_idx, orig_fn):
        def _fwd(self_ex, hidden_states, top_k_index, top_k_weights):
            if ctrl.mode == "normal":
                return orig_fn(hidden_states, top_k_index, top_k_weights)

            if ctrl.mode == "skip" and ctrl.exp_mode != "none":
                top_k_index, top_k_weights = apply_expert_skip(top_k_index, top_k_weights)

            final_hs = torch.zeros_like(hidden_states)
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
                if ctrl.mode == "cal_gate":
                    if len(g_buf) < 64:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "cal_imat":
                    # Weighted squared activation z^2 (weighted by router_w^2 for exact output L2 error sensitivity!)
                    rw2 = (top_k_weights[token_idx, top_k_pos].float() ** 2).unsqueeze(-1)
                    ctrl.imat_z2[l_idx, e_idx] += ((z.float() ** 2) * rw2).sum(dim=0)
                    ctrl.imat_cnt[l_idx, e_idx] += float(token_idx.numel())
                elif ctrl.mode == "skip" and ctrl.taus is not None:
                    keep = g_act.abs() >= ctrl.taus[l_idx]
                    ctrl.nrn_skip_num += int((~keep).sum().item())
                    ctrl.nrn_skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                out_e = F.linear(z, self_ex.down_proj[e_idx]) * top_k_weights[token_idx, top_k_pos, None]
                final_hs.index_add_(0, token_idx, out_e.to(final_hs.dtype))
            if ctrl.mode == "cal_gate" and g_buf:
                ctrl.gate_samples[l_idx].append(torch.cat(g_buf))
            return final_hs
        return _fwd

    for l in range(num_layers):
        orig_fn = layers[l].mlp.experts.forward
        layers[l].mlp.experts.forward = types.MethodType(make_experts_fwd(l, orig_fn), layers[l].mlp.experts)

    # 5. Collect BF16 imatrix activation energy E[(rw * z)^2] per (layer, expert, neuron) (~30s on H200!)
    t_im = time.time()
    ctrl.imat_z2 = torch.zeros((num_layers, num_experts, d_ff), device="cuda:0", dtype=torch.float32)
    ctrl.imat_cnt = torch.zeros((num_layers, num_experts), device="cuda:0", dtype=torch.float32)
    ctrl.mode = "cal_imat"
    with torch.no_grad():
        for ch in imat_chunks:
            _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    imat_z2_cpu = ctrl.imat_z2.cpu()
    del ctrl.imat_z2, ctrl.imat_cnt
    print(f"Collected 12K mixed EN+Py+Thai imatrix E[(rw*z)^2] in {time.time() - t_im:.1f}s", flush=True)

    # 6. Column-Major Quantizers for W_down: NF3-ALS (3.50b), NF2-ALS (2.50b), Col-Q4_0 (4.50b), and Mixed-Hot/Cold!
    nf3_levels = torch.tensor([-1.0, -0.618489, -0.351807, -0.115723, 0.115723, 0.351807, 0.618489, 1.0], device="cuda", dtype=torch.float32)
    nf3_mids   = (0.5 * (nf3_levels[:-1] + nf3_levels[1:])).contiguous()
    # Optimal 2-bit NormalFloat / Lloyd-Max 4-level symmetric codebook (N(0,1) optimal: +/-0.4528, +/-1.5104 -> normalized +/-0.2998, +/-1.0)
    nf2_levels = torch.tensor([-1.0, -0.29978, 0.29978, 1.0], device="cuda", dtype=torch.float32)
    nf2_mids   = (0.5 * (nf2_levels[:-1] + nf2_levels[1:])).contiguous()

    @torch.no_grad()
    def quant_col_nf(w_col, levels, mids, iters=3):
        # w_col: [E, df, dm] float32 on cuda
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        s = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        for _ in range(iters):
            codes = torch.bucketize(wg / s, mids)
            q = levels[codes]
            s = (wg * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-7)
        codes = torch.bucketize(wg / s, mids)
        return (levels[codes] * s).view(E, df, dm)

    @torch.no_grad()
    def quant_col_q4_0(w_col):
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        d = amax / 7.5
        q = torch.clamp(torch.round(wg / d + 8.0), 0.0, 15.0) - 8.0
        return (q * d).view(E, df, dm)

    @torch.no_grad()
    def quant_wdown_variant(l_idx, variant):
        w_col = bf16_dn[l_idx].to(device="cuda", dtype=torch.float32).transpose(1, 2).contiguous()  # [E, df, dm]
        if variant == "nf3":
            out = quant_col_nf(w_col, nf3_levels, nf3_mids, iters=2)
        elif variant == "nf2":
            out = quant_col_nf(w_col, nf2_levels, nf2_mids, iters=3)
        elif variant in ("imat_hot35_nf3_cold65_nf2", "imat_hot25_q4_cold75_nf2", "imat_hot50_nf3_cold50_nf2"):
            imp = imat_z2_cpu[l_idx].to("cuda")  # [E, df]
            if variant == "imat_hot35_nf3_cold65_nf2":
                k_hot = int(round(0.35 * d_ff))
                hi = quant_col_nf(w_col, nf3_levels, nf3_mids, iters=2)
            elif variant == "imat_hot50_nf3_cold50_nf2":
                k_hot = int(round(0.50 * d_ff))
                hi = quant_col_nf(w_col, nf3_levels, nf3_mids, iters=2)
            else:
                k_hot = int(round(0.25 * d_ff))
                hi = quant_col_q4_0(w_col)
            lo = quant_col_nf(w_col, nf2_levels, nf2_mids, iters=3)
            _, top_idx = torch.topk(imp, k=k_hot, dim=-1)  # [E, k_hot]
            hot_mask = torch.zeros((num_experts, d_ff), device="cuda", dtype=torch.bool)
            hot_mask.scatter_(1, top_idx, True)
            out = torch.where(hot_mask.unsqueeze(-1), hi, lo)
        else:
            raise ValueError(variant)
        return out.transpose(1, 2).contiguous().to(torch.bfloat16)

    @torch.no_grad()
    def load_dense_gguf(reader):
        def fn(l):
            return (
                l,
                torch.cat([reader.dequant_3d(f"blk.{l}.ffn_gate_exps.weight"), reader.dequant_3d(f"blk.{l}.ffn_up_exps.weight")], dim=1),
                reader.dequant_3d(f"blk.{l}.ffn_down_exps.weight"),
            )
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to("cuda:0"))
                ex.down_proj.data.copy_(dn.to("cuda:0"))

    @torch.no_grad()
    def load_t2(wdown_mode="iq2"):
        def fn(l):
            gn = f"blk.{l}.ffn_gate_exps.weight"
            un = f"blk.{l}.ffn_up_exps.weight"
            wg = (gguf_q4 if gn in t2_set else gguf_iq2).dequant_3d(gn)
            wu = (gguf_q4 if un in t2_set else gguf_iq2).dequant_3d(un)
            dn = gguf_iq2.dequant_3d(f"blk.{l}.ffn_down_exps.weight") if wdown_mode == "iq2" else None
            return l, torch.cat([wg, wu], dim=1), dn
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to("cuda:0"))
                if wdown_mode == "iq2":
                    ex.down_proj.data.copy_(dn.to("cuda:0"))
                else:
                    ex.down_proj.data.copy_(quant_wdown_variant(l, wdown_mode))

    def calibrate_taus():
        ctrl.gate_samples = [[] for _ in range(num_layers)]
        ctrl.mode = "cal_gate"
        with torch.no_grad():
            for ch in cal_chunks[:8]:
                _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
        ctrl.mode = "normal"
        t22 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
        t35 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.35).item()) for l in range(num_layers)]
        ctrl.gate_samples = [[] for _ in range(num_layers)]
        return t22, t35

    @torch.no_grad()
    def eval_ppl_57k(tag, b_gate, b_up, b_dn, dual_skip=False):
        ctrl.reset_stats()
        res = {}
        for name, chunks in [("en_24k", en_chunks), ("python_16k", py_chunks), ("thai_wiki_16k", th_chunks)]:
            tot_nll, tot_tok = 0.0, 0
            for ch in chunks:
                inp = ch.to("cuda:0")
                logits = model(input_ids=inp, use_cache=False).logits
                shift_logits = logits[:, :-1, :].float()
                shift_labels = inp[:, 1:]
                loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), reduction="sum")
                tot_nll += float(loss.item())
                tot_tok += int(shift_labels.numel())
            res[name] = round(math.exp(tot_nll / tot_tok), 3)
        s_exp = ctrl.exp_skip_num / max(1, ctrl.exp_skip_den)
        s_nrn = ctrl.nrn_skip_num / max(1, ctrl.nrn_skip_den)
        if dual_skip:
            eff_bpw = (1.0 - s_exp) * (b_gate + (1.0 - s_nrn) * (b_up + b_dn)) / 3.0
        else:
            eff_bpw = (1.0 - s_exp) * (b_gate + (1.0 - s_nrn) * b_up + b_dn) / 3.0
        rec = {
            "id": tag,
            "stored_bpw": round((b_gate + b_up + b_dn) / 3.0, 3),
            "eff_bpw": round(eff_bpw, 3),
            "actual_exp_skip_pct": round(100.0 * s_exp, 2),
            "actual_nrn_skip_pct": round(100.0 * s_nrn, 2),
            "ppl_57k": res,
        }
        print(f"  [{tag}] stored={rec['stored_bpw']:.3f} eff={rec['eff_bpw']:.3f} | exp_skip={rec['actual_exp_skip_pct']:.1f}% nrn_skip={rec['actual_nrn_skip_pct']:.1f}% | EN={res['en_24k']:.3f} Py={res['python_16k']:.3f} Th={res['thai_wiki_16k']:.3f}", flush=True)
        return rec

    @torch.no_grad()
    def sample_gens():
        prompts = {
            "en": "Explain in two clear sentences how Mixture-of-Experts reduces compute per token:",
            "th": "อธิบายสั้นๆ 2 ประโยคว่าเทคโนโลยี Mixture-of-Experts ช่วยประหยัดเวลาคำนวณได้อย่างไร:",
        }
        out = {}
        for k, p in prompts.items():
            ids = tokenizer.encode(p, return_tensors="pt").to("cuda:0")
            gen = model.generate(ids, max_new_tokens=64, do_sample=False)
            out[k] = tokenizer.decode(gen[0][ids.shape[1]:], skip_special_tokens=True).strip()
        return out

    # 124K Bilingual NIAH (exact same 9 probes = 18 checks as Exp 23!)
    NIAH_SPECS = [
        ("32K",  32768, 0.15, "AMBER-FALCON-3101",  "เชียงใหม่"),
        ("32K",  32768, 0.50, "SILVER-LOTUS-3202",  "ภูเก็ต"),
        ("32K",  32768, 0.85, "COBALT-TIGER-3303",  "ขอนแก่น"),
        ("64K",  65536, 0.15, "EMERALD-HAWK-6401",  "อยุธยา"),
        ("64K",  65536, 0.50, "CRIMSON-CRANE-6502", "สงขลา"),
        ("64K",  65536, 0.85, "VIOLET-PANDA-6603",  "นครราชสีมา"),
        ("124K", 126976, 0.15, "BLUE-ORCHID-4096",  "กรุงเทพมหานคร"),
        ("124K", 126976, 0.50, "GOLDEN-RIVER-8192", "เชียงราย"),
        ("124K", 126976, 0.85, "JADE-SUMMIT-9021",  "สุราษฎร์ธานี"),
    ]

    @torch.no_grad()
    def eval_niah():
        by_len = {"32K": [0, 0], "64K": [0, 0], "124K": [0, 0]}
        for ctx_lbl, target_len, depth, en_code, th_city in NIAH_SPECS:
            needle = (
                f"\n\n[CRITICAL ARCHIVE NOTE] The verified secret access code for province "
                f"{th_city} is {en_code}. รหัสลับพิเศษสำหรับจังหวัด {th_city} คือ {en_code}.\n\n"
            )
            question = (
                f"\n\nQuestion: According to the [CRITICAL ARCHIVE NOTE] hidden in the text above, "
                f"what is the exact Thai province name and exact secret access code?\n"
                f"Answer (province and code only):"
            )
            n_ids = tokenizer.encode(needle, add_special_tokens=False)
            q_ids = tokenizer.encode(question, add_special_tokens=False)
            fill_len = target_len - len(n_ids) - len(q_ids) - 1
            cut = int(fill_len * depth)
            prompt_ids = ([tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []) + hay_ids[:cut] + n_ids + hay_ids[cut:fill_len] + q_ids
            inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")
            past = None
            chunk_sz = 4096
            for pos in range(0, inp.shape[1] - 1, chunk_sz):
                out = model(input_ids=inp[:, pos:min(pos + chunk_sz, inp.shape[1] - 1)], past_key_values=past, use_cache=True)
                past = out.past_key_values
            tok = inp[:, -1:]
            gen_ids = []
            for _ in range(36):
                out = model(input_ids=tok, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_ids.append(int(nxt.item()))
                tok = nxt
                if int(nxt.item()) == tokenizer.eos_token_id:
                    break
            ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            if en_code in ans:
                by_len[ctx_lbl][0] += 1
            if th_city in ans:
                by_len[ctx_lbl][1] += 1
            del past
            torch.cuda.empty_cache()
        en_ok = sum(v[0] for v in by_len.values())
        th_ok = sum(v[1] for v in by_len.values())
        summary = {
            "32K_pct": round(100.0 * sum(by_len["32K"]) / 6.0, 1),
            "64K_pct": round(100.0 * sum(by_len["64K"]) / 6.0, 1),
            "124K_pct": round(100.0 * sum(by_len["124K"]) / 6.0, 1),
            "overall_pct": round(100.0 * (en_ok + th_ok) / 18.0, 1),
            "en_ok": en_ok,
            "th_ok": th_ok,
        }
        print(f"    -> NIAH: overall={summary['overall_pct']}% (32K={summary['32K_pct']}%, 64K={summary['64K_pct']}%, 124K={summary['124K_pct']}%, EN={en_ok}/9, TH={th_ok}/9)", flush=True)
        return summary

    results = {"gpu": torch.cuda.get_device_name(0), "model": "Qwen/Qwen4-35B-A3B", "track_a_q4": [], "track_a_t2": [], "track_b_imatrix": [], "niah_checks": {}}

    # =========================================================================
    # TRACK A1: Dynamic Expert Skip on Standard Q4_K_S (Zero Weight Modification!)
    # =========================================================================
    print("\n--- TRACK A1: Dynamic Expert Skip on Unmodified Q4_K_S (4.33 bpw) ---", flush=True)
    load_dense_gguf(gguf_q4)
    q4_t22, _ = calibrate_taus()

    for tag, emode, eval_p, mink, taus in [
        ("Q4_0skip_ref",           "none",       1.00, 8, None),
        ("Q4_TopP92_min5",         "top_p",      0.92, 5, None),
        ("Q4_TopP88_min4",         "top_p",      0.88, 4, None),
        ("Q4_TopP82_min4",         "top_p",      0.82, 4, None),
        ("Q4_Rel05_min4",          "rel_thresh", 0.05, 4, None),
        ("Q4_TopP88_min4_Nrn22",   "top_p",      0.88, 4, q4_t22),
    ]:
        ctrl.mode = "normal" if (emode == "none" and taus is None) else "skip"
        ctrl.exp_mode, ctrl.exp_val, ctrl.exp_min_k, ctrl.taus = emode, eval_p, mink, taus
        rec = eval_ppl_57k(tag, 4.33, 4.33, 4.33, dual_skip=False)
        if tag in ("Q4_TopP88_min4", "Q4_TopP88_min4_Nrn22"):
            rec["gens"] = sample_gens()
        results["track_a_q4"].append(rec)

    # Check 124K NIAH on Q4_TopP88_min4_Nrn22 (the exact Track A llama.cpp sweet spot!)
    print("  [NIAH] Running 124K Bilingual NIAH on Q4_TopP88_min4_Nrn22...", flush=True)
    ctrl.mode, ctrl.exp_mode, ctrl.exp_val, ctrl.exp_min_k, ctrl.taus = "skip", "top_p", 0.88, 4, q4_t22
    results["niah_checks"]["Q4_TopP88_min4_Nrn22"] = eval_niah()

    # =========================================================================
    # TRACK A2: 2-Axis Expert Skip on v2.6 SubMoE-T2 (15.12 GB drop-in GGUF!)
    # =========================================================================
    print("\n--- TRACK A2: 2-Axis Expert Skip on v2.6 SubMoE-T2 (2.97 bpw) ---", flush=True)
    load_t2(wdown_mode="iq2")
    t2_t22, t2_t35 = calibrate_taus()
    # Exact T2 bpw per matrix: gate=3.081, up=2.884, down=2.50 (avg=2.822 MoE, stored 2.97 w/ dense)
    b_g_t2, b_u_t2, b_d_iq2 = 3.081, 2.884, 2.500

    for tag, emode, eval_p, mink, taus in [
        ("T2_TopP92_min5_Nrn22",   "top_p",      0.92, 5, t2_t22),
        ("T2_TopP88_min4_Nrn22",   "top_p",      0.88, 4, t2_t22),
    ]:
        ctrl.mode, ctrl.exp_mode, ctrl.exp_val, ctrl.exp_min_k, ctrl.taus = "skip", emode, eval_p, mink, taus
        rec = eval_ppl_57k(tag, b_g_t2, b_u_t2, b_d_iq2, dual_skip=False)
        rec["gens"] = sample_gens()
        results["track_a_t2"].append(rec)

    # =========================================================================
    # TRACK B: imatrix Mixed Column-Major W_down + 2-Axis Dual-Skip (< 1.9 eff bpw!)
    # =========================================================================
    print("\n--- TRACK B: imatrix Mixed Col-W_down (NF2 / Hot35-NF3 / Hot25-Q4 / NF3) + 2-Axis Dual-Skip ---", flush=True)
    b_configs = [
        ("V4_NF3_Ref",           "nf3",                       3.500),
        ("V4_Pure_NF2",          "nf2",                       2.500),
        ("V4_ImatHot35NF3_NF2",  "imat_hot35_nf3_cold65_nf2", 2.850),
        ("V4_ImatHot50NF3_NF2",  "imat_hot50_nf3_cold50_nf2", 3.000),
        ("V4_ImatHot25Q4_NF2",   "imat_hot25_q4_cold75_nf2",  3.000),
    ]
    for base_tag, wmode, b_dn in b_configs:
        load_t2(wdown_mode=wmode)
        # 1) 1-Axis Dual-Skip 35% (for clean direct comparison vs v3.2 V3-3B-T2!)
        ctrl.mode, ctrl.exp_mode, ctrl.exp_val, ctrl.exp_min_k, ctrl.taus = "skip", "none", 1.0, 8, t2_t35
        rec1 = eval_ppl_57k(f"{base_tag}_Nrn35", b_g_t2, b_u_t2, b_dn, dual_skip=True)
        # 2) 2-Axis: Top-p 0.88 (min_k=4) + Dual-Skip 35% -> sub-1.9 eff bpw!
        ctrl.mode, ctrl.exp_mode, ctrl.exp_val, ctrl.exp_min_k, ctrl.taus = "skip", "top_p", 0.88, 4, t2_t35
        rec2 = eval_ppl_57k(f"{base_tag}_TopP88_Nrn35", b_g_t2, b_u_t2, b_dn, dual_skip=True)
        # 3) 2-Axis Gentle: Top-p 0.92 (min_k=5) + Dual-Skip 22%
        ctrl.mode, ctrl.exp_mode, ctrl.exp_val, ctrl.exp_min_k, ctrl.taus = "skip", "top_p", 0.92, 5, t2_t22
        rec3 = eval_ppl_57k(f"{base_tag}_TopP92_Nrn22", b_g_t2, b_u_t2, b_dn, dual_skip=True)
        if base_tag in ("V4_NF3_Ref", "V4_ImatHot35NF3_NF2", "V4_ImatHot25Q4_NF2"):
            rec2["gens"] = sample_gens()
        results["track_b_imatrix"].extend([rec1, rec2, rec3])

        # Run 124K NIAH on the two headline sub-2.0 eff bpw candidates!
        if base_tag in ("V4_NF3_Ref", "V4_ImatHot35NF3_NF2"):
            print(f"  [NIAH] Running 124K Bilingual NIAH on {base_tag}_TopP88_Nrn35...", flush=True)
            ctrl.mode, ctrl.exp_mode, ctrl.exp_val, ctrl.exp_min_k, ctrl.taus = "skip", "top_p", 0.88, 4, t2_t35
            results["niah_checks"][f"{base_tag}_TopP88_Nrn35"] = eval_niah()

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = "/vol/qwen4_exp26_v4_2axis_and_imatrix_wdown.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    vol.commit()
    print(f"\nDONE Exp 26 in {results['elapsed_sec']}s!", flush=True)
    return results


@app.local_entrypoint()
def main():
    res = run_exp26.remote()
    out_local = os.path.join(REPO_ROOT, "results", "qwen4_exp26_v4_2axis_and_imatrix_wdown.json")
    os.makedirs(os.path.dirname(out_local), exist_ok=True)
    with open(out_local, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved local results to {out_local}")
