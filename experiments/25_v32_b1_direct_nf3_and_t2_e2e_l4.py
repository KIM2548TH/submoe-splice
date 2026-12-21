"""
Experiment 25: v3.2 Zero-Atomic Direct-Write NF3-ALS Dual-Skip (B=1..32) + Single-Path V3-3B-T2 E2E on NVIDIA L4.

Upgrades v3.1 (`cuda_gguf_kernel.py`) with:
  1. Pre-allocated workspace (`dualskip_nf3_gguf_forward_ws`) + FAIR pre-allocated workspaces for
     all baselines (`dense_moe_forward_ws`, `tensor_splice_moe_forward_ws`).
  2. Fused `quantize_q8_1_and_zero` (eliminates cudaMemset #1).
  3. Zero-atomic Direct-Write 8-warp/block NF3 Col-Major W_down kernel (`grid=(64, T), block=(32, 8)`):
     1 warp per active expert, uniform 64-bit/32-bit/16-bit loads, single-cycle `__shfl_sync` LUT,
     1 KB shared-memory expert reduction -> ZERO atomicAdd, ZERO out.zero_(), ONLY 3 kernel launches!
  4. Single-path live evaluation of `V3-3B-T2` (`SubMoE-T2` Gate/Up + 3-bit NF3-ALS Col-Major W_down)
     on full 57K Held-Out PPL (EN 24K / Py 16K / Thai 16K) + live EN/Thai/Code generations.
  5. Both L10 hot-L2 batch sweep (`B = 1, 4, 8, 16, 32`, comparing Direct-Write vs Split-N vs baselines)
     AND TRUE cold-L2 40-layer `B = 1` decode latency across all 40 live layers (`V3-3B-IQ2`, `V3-3B-T2`,
     `Dense IQ2_S`, `W_up-Only IQ2_S`, and `Dense Q4_K_S`).
"""

import json
import os
import time
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("submoe-exp25-v32-b1-direct-nf3-l4")
vol = modal.Volume.from_name("submoe-research-vol", create_if_missing=True)

# Reuses the exact cached Exp 16 / Exp 21 CUDA image (0s image rebuild!)
cuda_image = (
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
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(os.path.join(REPO_ROOT, "src"), remote_path="/root/src")
)


def _find_gguf_shard(name_substr: str) -> str:
    import glob
    for pat in [
        f"/vol/gguf_spliced/{name_substr}",
        f"/vol/gguf_cache/**/{name_substr}",
        f"/vol/hf_cache/**/{name_substr}",
    ]:
        hits = glob.glob(pat, recursive=True)
        if hits:
            return hits[0]
    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        name_substr,
        local_dir="/vol/gguf_spliced",
    )


@app.function(
    image=cuda_image,
    gpu="L4",
    memory=147456,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_exp25_v32():
    import ctypes
    import gc
    import glob
    import math
    import mmap
    import struct
    import sys
    import types

    sys.path.insert(0, "/root/src")
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    from submoe.cuda_gguf_kernel import (
        allocate_dense_workspace,
        allocate_nf3_workspace,
        build_cuda_gguf_extension,
    )

    t0 = time.time()
    print(f"=== EXP 25: v3.2 ZERO-ATOMIC B=1 DIRECT NF3 + SINGLE-PATH V3-3B-T2 ({torch.cuda.get_device_name(0)}) ===", flush=True)

    # 1. Compile/load submoe_gguf_cuda v3.2
    cuda_cache_dir = "/vol/cuda_build_l4_v32_nf3"
    os.makedirs(cuda_cache_dir, exist_ok=True)
    ext = build_cuda_gguf_extension("/opt/llama.cpp", build_dir=cuda_cache_dir, verbose=False)
    vol.commit()
    print(f"Compiled/loaded submoe_gguf_cuda v3.2 in {time.time() - t0:.1f}s", flush=True)

    # 2. Setup libggml-base.so + GGUFReader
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

        def get_raw_3d(self, name):
            dims, tid, off = self.tensors[name]
            d0, d1, d2 = int(dims[0]), int(dims[1]), int(dims[2])
            bs = int(libggml.ggml_blck_size(tid))
            ts = int(libggml.ggml_type_size(tid))
            rb = (d0 // bs) * ts
            nbytes = d2 * d1 * rb
            start = self.data_off + off
            arr = np.frombuffer(self.mm, dtype=np.uint8, count=nbytes, offset=start).reshape(d2, d1, rb)
            return arr, tid, rb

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

    iq2_path = _find_gguf_shard("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
    q4_path  = _find_gguf_shard("Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf")
    t2_path  = _find_gguf_shard("Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf")
    gguf_iq2 = GGUFReader(iq2_path)
    gguf_q4  = GGUFReader(q4_path)
    gguf_t2  = GGUFReader(t2_path)

    # 3. Load Qwen4-35B-A3B BF16 on CPU RAM, quantize & bit-pack W_down into 3-bit NF3-ALS Col-Major,
    #    and load real SubMoE-T2 Gate/Up bytes onto L4!
    snap_cands = sorted(glob.glob("/vol/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*"))
    hf_dir = snap_cands[0] if snap_cands else snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    t_ld = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    num_layers, num_experts, d_model, d_ff, top_k = len(model.model.layers), 256, 2048, 512, 8
    print(f"Loaded Qwen4 BF16 into CPU RAM in {time.time() - t_ld:.1f}s", flush=True)

    nf3_levels = torch.tensor(
        [-1.0, -0.618489, -0.351807, -0.115723, 0.115723, 0.351807, 0.618489, 1.0],
        device="cuda", dtype=torch.float32,
    )
    nf3_mids = (0.5 * (nf3_levels[:-1] + nf3_levels[1:])).contiguous()

    @torch.no_grad()
    def quant_pack_nf3_col(w_down_bf16_e_dm_dff):
        E, dm, df = w_down_bf16_e_dm_dff.shape
        wd_lo2 = torch.empty((E, df, dm // 4), dtype=torch.uint8, device="cuda")
        wd_hi1 = torch.empty((E, df, dm // 8), dtype=torch.uint8, device="cuda")
        sd_col = torch.empty((E, df, dm // 32), dtype=torch.float16, device="cuda")
        for e0 in range(0, E, 64):
            e1 = min(e0 + 64, E)
            w_col = w_down_bf16_e_dm_dff[e0:e1].to(device="cuda", dtype=torch.float32).transpose(1, 2).contiguous()
            wg = w_col.view(e1 - e0, df, dm // 32, 32)
            s = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
            for _ in range(2):
                codes = torch.bucketize(wg / s, nf3_mids)
                q = nf3_levels[codes]
                s = (wg * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-7)
            codes = torch.bucketize(wg / s, nf3_mids).to(torch.uint8).view(e1 - e0, df, dm)
            sd_col[e0:e1] = s.squeeze(-1).to(torch.float16)
            c4 = codes.view(e1 - e0, df, dm // 4, 4)
            wd_lo2[e0:e1] = (c4[..., 0] & 3) | ((c4[..., 1] & 3) << 2) | ((c4[..., 2] & 3) << 4) | ((c4[..., 3] & 3) << 6)
            c8 = (codes >> 2).view(e1 - e0, df, dm // 8, 8)
            wd_hi1[e0:e1] = (
                c8[..., 0] | (c8[..., 1] << 1) | (c8[..., 2] << 2) | (c8[..., 3] << 3)
                | (c8[..., 4] << 4) | (c8[..., 5] << 5) | (c8[..., 6] << 6) | (c8[..., 7] << 7)
            )
        return wd_lo2, wd_hi1, sd_col

    t_q = time.time()
    v3_t2_layers = []
    for l in range(num_layers):
        ex = model.model.layers[l].mlp.experts
        wd_lo2, wd_hi1, sd_col = quant_pack_nf3_col(ex.down_proj.data)
        ex._parameters.clear()
        ex._buffers.clear()

        wg_raw, gt, _ = gguf_t2.get_raw_3d(f"blk.{l}.ffn_gate_exps.weight")
        wu_raw, ut, _ = gguf_t2.get_raw_3d(f"blk.{l}.ffn_up_exps.weight")
        v3_t2_layers.append((
            torch.from_numpy(wg_raw.copy()).to("cuda:0"),
            torch.from_numpy(wu_raw.copy()).to("cuda:0"),
            wd_lo2, wd_hi1, sd_col, gt, ut,
        ))
    gc.collect()
    torch.cuda.empty_cache()
    quant_time_sec = round(time.time() - t_q, 2)
    moe_vram_t2_mib = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    print(f"Built 40L V3-3B-T2 (SubMoE-T2 Gate/Up + 3-bit NF3-ALS W_down) in {quant_time_sec}s -> MoE VRAM: {moe_vram_t2_mib:.1f} MiB", flush=True)

    # Move non-MoE backbone onto L4 (keeping >1 GB PLE/ngram on CPU)
    cpu_mod_ids = set()
    for mod_name, mod in model.named_modules():
        is_huge_ple = any(
            (p.numel() * p.element_size() > 1_000_000_000)
            and any(t in (mod_name + "." + pn).lower() for t in ("ple", "ngram", "engram"))
            for pn, p in mod.named_parameters(recurse=False)
        )
        if is_huge_ple:
            cpu_mod_ids.add(id(mod))
            orig_fwd = mod.forward
            if isinstance(mod, nn.Embedding):
                def _cpu_emb_fwd(self_e, inp, _orig=orig_fwd):
                    return _orig(inp.cpu()).to(inp.device)
                mod.forward = types.MethodType(_cpu_emb_fwd, mod)
            else:
                def _cpu_gen_fwd(self_m, *args, _orig=orig_fwd, **kwargs):
                    a_cpu = tuple(a.cpu() if isinstance(a, torch.Tensor) else a for a in args)
                    k_cpu = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
                    res = _orig(*a_cpu, **k_cpu)
                    if isinstance(res, torch.Tensor):
                        return res.cuda()
                    if isinstance(res, tuple):
                        return tuple(r.cuda() if isinstance(r, torch.Tensor) else r for r in res)
                    return res
                mod.forward = types.MethodType(_cpu_gen_fwd, mod)

    for mod_name, mod in model.named_modules():
        if id(mod) in cpu_mod_ids:
            continue
        for pn, p in list(mod._parameters.items()):
            if p is not None and p.device.type != "cuda":
                mod._parameters[pn] = nn.Parameter(p.data.cuda(), requires_grad=False)
        for bn, b in list(mod._buffers.items()):
            if b is not None and b.device.type != "cuda":
                mod._buffers[bn] = b.cuda()
    torch.cuda.empty_cache()
    total_vram_t2_mib = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    print(f"TOTAL live V3-3B-T2 model on L4 VRAM: {total_vram_t2_mib:.1f} MiB ({total_vram_t2_mib/1024:.2f} GiB)!", flush=True)

    # 4. Prepare 8K cal + 57K held-out corpora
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

    # 5. Wire ALL 40 layers through pre-allocated workspace `dualskip_nf3_gguf_forward_ws`!
    ws_live = allocate_nf3_workspace(512, top_k, d_model, d_ff, device="cuda:0")
    taus_active = [0.0] * num_layers
    skip_counter = torch.zeros((1,), dtype=torch.int64, device="cuda:0")
    skip_denom = [0]
    cal_capture = [False]
    cal_inputs = [[] for _ in range(num_layers)]
    real_acts_b1 = [None] * num_layers
    real_acts_l10 = []

    def make_v3_t2_fwd(l_idx):
        wg, wu, wd_lo2, wd_hi1, sd_col, gt, ut = v3_t2_layers[l_idx]
        def _fwd(self_ex, hidden_states, top_k_index, top_k_weights):
            x_f = hidden_states.float().contiguous()
            tk_i = top_k_index.to(torch.int32).contiguous()
            tk_w = top_k_weights.float().contiguous()
            T = x_f.shape[0]
            if cal_capture[0]:
                if real_acts_b1[l_idx] is None and T >= 1:
                    real_acts_b1[l_idx] = (x_f[:1].clone(), tk_i[:1].clone(), tk_w[:1].clone())
                if l_idx == 10 and len(real_acts_l10) < 2 and T >= 32:
                    real_acts_l10.append((x_f[:32].clone(), tk_i[:32].clone(), tk_w[:32].clone()))
                if len(cal_inputs[l_idx]) < 4:
                    cal_inputs[l_idx].append((x_f[::8].cpu(), tk_i[::8].cpu()))
            else:
                skip_denom[0] += T * tk_i.shape[1] * d_ff

            if T <= 512:
                out_view = ws_live["out"][:T]
                ext.dualskip_nf3_gguf_forward_ws(
                    x_f, tk_i, tk_w, wg, wu, wd_lo2, wd_hi1, sd_col,
                    ws_live["x_q"], ws_live["act_idx"], ws_live["act_z"], ws_live["act_cnt"], out_view,
                    gt, ut,
                    0.0 if cal_capture[0] else taus_active[l_idx],
                    None if cal_capture[0] else skip_counter,
                    0,
                )
                return out_view.to(hidden_states.dtype)
            out = ext.dualskip_nf3_gguf_forward(
                x_f, tk_i, tk_w, wg, wu, wd_lo2, wd_hi1, sd_col, gt, ut,
                0.0 if cal_capture[0] else taus_active[l_idx],
                None if cal_capture[0] else skip_counter,
            )
            return out.to(hidden_states.dtype)
        return _fwd

    for l in range(num_layers):
        model.model.layers[l].mlp.experts.forward = types.MethodType(make_v3_t2_fwd(l), model.model.layers[l].mlp.experts)

    # 8K calibration pass
    t_cal = time.time()
    cal_capture[0] = True
    with torch.no_grad():
        for ch in cal_chunks:
            _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    cal_capture[0] = False

    # Compute exact per-layer tau_22 and tau_35 from real SubMoE-T2 (Q4_K_S) gate activations
    taus_t2_22, taus_t2_35 = [], []
    for l in range(num_layers):
        wg_fp = gguf_t2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight").cuda()
        g_list = []
        for x_sub, ti_sub in cal_inputs[l]:
            xs, tis = x_sub.cuda(), ti_sub.cuda()
            for t_i in range(xs.shape[0]):
                es = tis[t_i].long()
                g = torch.einsum("edf,f->ed", wg_fp[es], xs[t_i])
                g_list.append(F.silu(g).abs().reshape(-1))
        ga = torch.cat(g_list)
        taus_t2_22.append(float(torch.quantile(ga, 0.22).item()))
        taus_t2_35.append(float(torch.quantile(ga, 0.35).item()))
        del wg_fp
    cal_inputs.clear()
    torch.cuda.empty_cache()
    print(f"V3-3B-T2 calibration done in {time.time() - t_cal:.1f}s (L10 tau22={taus_t2_22[10]:.4f}, tau35={taus_t2_35[10]:.4f})", flush=True)

    # 6. EXACT BIT-LEVEL CORRECTNESS CHECK across B=1, B=4, B=8 (Direct-Write AND Split-N) on V3-3B-T2!
    def dequant_nf3_col(lo2, hi1, s):
        lo_bytes = lo2.view(lo2.shape[0], -1, 2).to(torch.int32)
        lo16 = lo_bytes[..., 0] | (lo_bytes[..., 1] << 8)
        h8 = hi1.to(torch.int32)
        codes = torch.stack([((lo16 >> (2 * j)) & 3) | (((h8 >> j) & 1) << 2) for j in range(8)], dim=-1).reshape(lo2.shape[0], -1)
        return nf3_levels[codes] * s.float().repeat_interleave(32, dim=-1)

    x10, ti10, tw10 = real_acts_l10[0]
    wg10_t2, wu10_t2, lo10, hi10, sc10, gt10_t2, ut10_t2 = v3_t2_layers[10]

    wg_ref = gguf_t2.dequant_3d("blk.10.ffn_gate_exps.weight").cuda()
    wu_ref = gguf_t2.dequant_3d("blk.10.ffn_up_exps.weight").cuda()
    out_ref_8 = torch.zeros((8, d_model), device="cuda:0", dtype=torch.float32)
    for t_i in range(8):
        for k_i in range(top_k):
            e = int(ti10[t_i, k_i].item())
            gv = F.silu(wg_ref[e] @ x10[t_i])
            keep = gv.abs() >= taus_t2_35[10]
            z = torch.where(keep, gv * (wu_ref[e] @ x10[t_i]), torch.zeros_like(gv))
            wd_mat = dequant_nf3_col(lo10[e], hi10[e], sc10[e])
            out_ref_8[t_i] += tw10[t_i, k_i] * (z @ wd_mat)
    del wg_ref, wu_ref
    torch.cuda.empty_cache()

    correctness = {}
    for label, B_chk, mode_id in [
        ("B1_direct", 1, 1),
        ("B4_direct", 4, 1),
        ("B8_direct", 8, 1),
        ("B8_splitn", 8, 2),
    ]:
        out_chk = torch.empty((B_chk, d_model), device="cuda:0", dtype=torch.float32)
        ext.dualskip_nf3_gguf_forward_ws(
            x10[:B_chk].contiguous(), ti10[:B_chk].contiguous(), tw10[:B_chk].contiguous(),
            wg10_t2, wu10_t2, lo10, hi10, sc10,
            ws_live["x_q"], ws_live["act_idx"], ws_live["act_z"], ws_live["act_cnt"], out_chk,
            gt10_t2, ut10_t2, taus_t2_35[10], None, mode_id,
        )
        cos_v = round(float(F.cosine_similarity(out_chk.flatten().unsqueeze(0), out_ref_8[:B_chk].flatten().unsqueeze(0)).item()), 6)
        correctness[label] = cos_v
        print(f"  Correctness {label:10s} (V3-3B-T2 @ 35% Dual-Skip): cos={cos_v:.6f}", flush=True)
        assert cos_v > 0.999, f"Correctness mismatch on {label}: cos={cos_v}"

    # 7. Real Single-Path 57K Held-Out PPL + Live Generations for V3-3B-T2 at 0%, 22%, and 35% Dual-Skip!
    # Stored bpw of V3-3B-T2: Gate=4.50 (all 40L), Up=0.2*4.50+0.8*2.50=2.90, Down=3.50 -> avg = 3.63?
    # Wait: compute exact bpw from actual SubMoE-T2 GGUF tensor byte sizes + NF3 W_down (3.50 bpw)!
    gate_bytes_40l = sum(l[0].numel() for l in v3_t2_layers)
    up_bytes_40l   = sum(l[1].numel() for l in v3_t2_layers)
    down_bytes_40l = sum(l[2].numel() + l[3].numel() + l[4].numel() * 2 for l in v3_t2_layers)
    params_per_proj_40l = num_layers * num_experts * d_model * d_ff
    gate_bpw_t2 = round(gate_bytes_40l * 8.0 / params_per_proj_40l, 3)
    up_bpw_t2   = round(up_bytes_40l * 8.0 / params_per_proj_40l, 3)
    down_bpw_nf3 = round(down_bytes_40l * 8.0 / params_per_proj_40l, 3)
    stored_bpw_t2 = round((gate_bpw_t2 + up_bpw_t2 + down_bpw_nf3) / 3.0, 3)
    print(f"Exact V3-3B-T2 byte accounting: Gate={gate_bpw_t2}b, Up={up_bpw_t2}b, Down(NF3)={down_bpw_nf3}b -> Stored={stored_bpw_t2}b", flush=True)

    @torch.no_grad()
    def eval_57k_and_gen(taus, do_gen=False):
        for l in range(num_layers):
            taus_active[l] = taus[l]
        skip_counter.zero_()
        skip_denom[0] = 0

        def _p(ids, chunk_len=512):
            tot_nll, tot_tok = 0.0, 0
            for i in range(0, len(ids) - chunk_len + 1, chunk_len):
                ch = ids[i:i + chunk_len].unsqueeze(0).to("cuda:0")
                logits = model(input_ids=ch, use_cache=False).logits
                tot_nll += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), ch[:, 1:].reshape(-1), reduction="sum").item())
                tot_tok += chunk_len - 1
            return round(math.exp(tot_nll / max(tot_tok, 1)), 3)

        ppl = {"en_24k": _p(en_ids), "python_16k": _p(code_ids), "thai_wiki_16k": _p(thai_ids)}
        sp_pct = round(100.0 * float(skip_counter.item()) / max(skip_denom[0], 1), 2)
        eff_bpw = round((gate_bpw_t2 + (1.0 - sp_pct / 100.0) * (up_bpw_t2 + down_bpw_nf3)) / 3.0, 3)

        gens = {}
        if do_gen:
            for k, p in [
                ("en", "Explain in two sentences why Mixture-of-Experts reduces compute per token:"),
                ("th", "อธิบายสั้นๆ 2 ประโยคว่าทำไม Mixture-of-Experts ถึงช่วยประหยัดเวลาคำนวณ:"),
                ("code", "Write a clean Python function `is_prime(n: int) -> bool`:\n```python\n"),
            ]:
                inp = tokenizer(p, return_tensors="pt").to("cuda:0")
                g = model.generate(**inp, max_new_tokens=64, do_sample=False)
                gens[k] = tokenizer.decode(g[0][inp.input_ids.shape[1]:], skip_special_tokens=True)[:220]
        return {"actual_skip_pct": sp_pct, "eff_bpw": eff_bpw, "ppl_57k": ppl, "generations": gens}

    res_t2_0  = eval_57k_and_gen([0.0] * num_layers, do_gen=False)
    print(f"  [SINGLE-PATH V3-3B-T2  0% skip, {res_t2_0['eff_bpw']:.2f}b] PPL={res_t2_0['ppl_57k']}", flush=True)
    res_t2_22 = eval_57k_and_gen(taus_t2_22, do_gen=True)
    print(f"  [SINGLE-PATH V3-3B-T2 {res_t2_22['actual_skip_pct']:.1f}% skip, {res_t2_22['eff_bpw']:.2f}b] PPL={res_t2_22['ppl_57k']}", flush=True)
    res_t2_35 = eval_57k_and_gen(taus_t2_35, do_gen=True)
    print(f"  [SINGLE-PATH V3-3B-T2 {res_t2_35['actual_skip_pct']:.1f}% skip, {res_t2_35['eff_bpw']:.2f}b] PPL={res_t2_35['ppl_57k']}", flush=True)

    # Free BF16 backbone so we have full 24 GiB L4 VRAM for clean 40-layer Cold-L2 B=1 + L10 B=1..32 benchmarks!
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 8. FAIR PRE-ALLOCATED WORKSPACE BENCHMARKS!
    # 8A. L10 Real-GGUF Batch Sweep (B = 1, 4, 8, 16, 32): Direct-Write vs Split-N vs Dense Q4_K_S / IQ2_S / Wup-Only!
    wg_iq2_10, gt_iq2_10, _ = gguf_iq2.get_raw_3d("blk.10.ffn_gate_exps.weight")
    wu_iq2_10, ut_iq2_10, _ = gguf_iq2.get_raw_3d("blk.10.ffn_up_exps.weight")
    wd_iq2_10, dt_iq2_10, _ = gguf_iq2.get_raw_3d("blk.10.ffn_down_exps.weight")
    wg_iq2_10 = torch.from_numpy(wg_iq2_10.copy()).to("cuda:0")
    wu_iq2_10 = torch.from_numpy(wu_iq2_10.copy()).to("cuda:0")
    wd_iq2_10 = torch.from_numpy(wd_iq2_10.copy()).to("cuda:0")

    wg_q4_10, gt_q4_10, _ = gguf_q4.get_raw_3d("blk.10.ffn_gate_exps.weight")
    wu_q4_10, ut_q4_10, _ = gguf_q4.get_raw_3d("blk.10.ffn_up_exps.weight")
    wd_q4_10, dt_q4_10, _ = gguf_q4.get_raw_3d("blk.10.ffn_down_exps.weight")
    wg_q4_10 = torch.from_numpy(wg_q4_10.copy()).to("cuda:0")
    wu_q4_10 = torch.from_numpy(wu_q4_10.copy()).to("cuda:0")
    wd_q4_10 = torch.from_numpy(wd_q4_10.copy()).to("cuda:0")

    ws_nf3   = allocate_nf3_workspace(32, top_k, d_model, d_ff, device="cuda:0")
    ws_dense = allocate_dense_workspace(32, top_k, d_model, d_ff, device="cuda:0")

    def bench_us(fn, warmup=20, iters=80):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return round(ev0.elapsed_time(ev1) * 1000.0 / iters, 2)

    batch_sweep = {}
    for B in [1, 4, 8, 16, 32]:
        xb, tib, twb = x10[:B].contiguous(), ti10[:B].contiguous(), tw10[:B].contiguous()
        out_n = ws_nf3["out"][:B]
        out_d = ws_dense["out"][:B]
        z_d   = ws_dense["z_out"][:B * top_k]

        us_q4 = bench_us(lambda: ext.dense_moe_forward_ws(
            xb, tib, twb, wg_q4_10, wu_q4_10, wd_q4_10,
            ws_dense["x_q"], z_d, ws_dense["z_q"], out_d, gt_q4_10, dt_q4_10))
        us_iq2 = bench_us(lambda: ext.dense_moe_forward_ws(
            xb, tib, twb, wg_iq2_10, wu_iq2_10, wd_iq2_10,
            ws_dense["x_q"], z_d, ws_dense["z_q"], out_d, gt_iq2_10, dt_iq2_10))
        us_wup35 = bench_us(lambda: ext.tensor_splice_moe_forward_ws(
            xb, tib, twb, wg_iq2_10, wu_iq2_10, wd_iq2_10,
            ws_dense["x_q"], z_d, ws_dense["z_q"], out_d, gt_iq2_10, ut_iq2_10, dt_iq2_10, taus_t2_35[10], None))

        # V3-3B-IQ2 Direct-Write (mode=1) vs Split-N (mode=2)
        us_iq2_dir_0  = bench_us(lambda: ext.dualskip_nf3_gguf_forward_ws(
            xb, tib, twb, wg_iq2_10, wu_iq2_10, lo10, hi10, sc10,
            ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], out_n,
            gt_iq2_10, ut_iq2_10, 0.0, None, 1))
        us_iq2_dir_22 = bench_us(lambda: ext.dualskip_nf3_gguf_forward_ws(
            xb, tib, twb, wg_iq2_10, wu_iq2_10, lo10, hi10, sc10,
            ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], out_n,
            gt_iq2_10, ut_iq2_10, taus_t2_22[10], None, 1))
        us_iq2_dir_35 = bench_us(lambda: ext.dualskip_nf3_gguf_forward_ws(
            xb, tib, twb, wg_iq2_10, wu_iq2_10, lo10, hi10, sc10,
            ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], out_n,
            gt_iq2_10, ut_iq2_10, taus_t2_35[10], None, 1))
        us_iq2_spl_35 = bench_us(lambda: ext.dualskip_nf3_gguf_forward_ws(
            xb, tib, twb, wg_iq2_10, wu_iq2_10, lo10, hi10, sc10,
            ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], out_n,
            gt_iq2_10, ut_iq2_10, taus_t2_35[10], None, 2))

        # V3-3B-T2 Direct-Write (Q4_K_S Gate + IQ2_S Up + NF3 W_down)
        us_t2_dir_22 = bench_us(lambda: ext.dualskip_nf3_gguf_forward_ws(
            xb, tib, twb, wg10_t2, wu10_t2, lo10, hi10, sc10,
            ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], out_n,
            gt10_t2, ut10_t2, taus_t2_22[10], None, 1))
        us_t2_dir_35 = bench_us(lambda: ext.dualskip_nf3_gguf_forward_ws(
            xb, tib, twb, wg10_t2, wu10_t2, lo10, hi10, sc10,
            ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], out_n,
            gt10_t2, ut10_t2, taus_t2_35[10], None, 1))

        best_iq2_35 = min(us_iq2_dir_35, us_iq2_spl_35)
        batch_sweep[f"B={B}"] = {
            "dense_q4_k_s_ws_us": us_q4,
            "dense_iq2_s_ws_us": us_iq2,
            "wup_only_iq2_35_ws_us": us_wup35,
            "v3_iq2_direct_0_us": us_iq2_dir_0,
            "v3_iq2_direct_22_us": us_iq2_dir_22,
            "v3_iq2_direct_35_us": us_iq2_dir_35,
            "v3_iq2_splitn_35_us": us_iq2_spl_35,
            "v3_t2_direct_22_us": us_t2_dir_22,
            "v3_t2_direct_35_us": us_t2_dir_35,
            "best_iq2_35_mode": "direct" if us_iq2_dir_35 <= us_iq2_spl_35 else "splitn",
            "speedup_iq2_35_vs_q4": round(us_q4 / best_iq2_35, 3),
            "speedup_iq2_35_vs_iq2": round(us_iq2 / best_iq2_35, 3),
            "speedup_iq2_35_vs_wup35": round(us_wup35 / best_iq2_35, 3),
            "speedup_t2_35_vs_q4": round(us_q4 / us_t2_dir_35, 3),
            "speedup_t2_35_vs_iq2": round(us_iq2 / us_t2_dir_35, 3),
        }
        print(
            f"L10-WS B={B:2d} | Q4={us_q4:6.1f} IQ2={us_iq2:6.1f} Wup35={us_wup35:6.1f} | "
            f"V3-IQ2 Dir(0/22/35)={us_iq2_dir_0:6.1f}/{us_iq2_dir_22:6.1f}/{us_iq2_dir_35:6.1f} Spl35={us_iq2_spl_35:6.1f} | "
            f"V3-T2 Dir(22/35)={us_t2_dir_22:6.1f}/{us_t2_dir_35:6.1f} us | "
            f"IQ2-35 vs Q4/IQ2: {us_q4/best_iq2_35:.2f}x/{us_iq2/best_iq2_35:.2f}x",
            flush=True,
        )

    del wg_iq2_10, wu_iq2_10, wd_iq2_10, wg_q4_10, wu_q4_10, wd_q4_10
    torch.cuda.empty_cache()

    # 8B. TRUE COLD-L2 40-LAYER B=1 DECODE BENCHMARK (All 40 Real Layers Streaming from VRAM!)
    out_n1 = ws_nf3["out"][:1]
    out_d1 = ws_dense["out"][:1]
    z_d1   = ws_dense["z_out"][:top_k]

    def bench_40l_nf3(layers_list, taus, mode_id=1, warmup=5, iters=30):
        for _ in range(warmup):
            for l in range(num_layers):
                x1, ti1, tw1 = real_acts_b1[l]
                wg, wu, lo2, hi1, sc, gt, ut = layers_list[l]
                ext.dualskip_nf3_gguf_forward_ws(
                    x1, ti1, tw1, wg, wu, lo2, hi1, sc,
                    ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], out_n1,
                    gt, ut, taus[l], None, mode_id,
                )
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            for l in range(num_layers):
                x1, ti1, tw1 = real_acts_b1[l]
                wg, wu, lo2, hi1, sc, gt, ut = layers_list[l]
                ext.dualskip_nf3_gguf_forward_ws(
                    x1, ti1, tw1, wg, wu, lo2, hi1, sc,
                    ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], out_n1,
                    gt, ut, taus[l], None, mode_id,
                )
        ev1.record()
        torch.cuda.synchronize()
        return round(ev0.elapsed_time(ev1) / iters, 3)

    ms_40l_t2_0  = bench_40l_nf3(v3_t2_layers, [0.0] * num_layers, mode_id=1)
    ms_40l_t2_22 = bench_40l_nf3(v3_t2_layers, taus_t2_22, mode_id=1)
    ms_40l_t2_35 = bench_40l_nf3(v3_t2_layers, taus_t2_35, mode_id=1)
    print(f"40L Cold-L2 B=1 V3-3B-T2  (Direct): 0%={ms_40l_t2_0:.3f} | 22%={ms_40l_t2_22:.3f} | 35%={ms_40l_t2_35:.3f} ms", flush=True)

    # Swap Gate/Up to IQ2_S (keeping same 40L NF3 W_down in VRAM!) -> measure V3-3B-IQ2 40L B=1
    v3_iq2_layers = []
    for l in range(num_layers):
        _, _, lo2, hi1, sc, _, _ = v3_t2_layers[l]
        v3_t2_layers[l] = None
        wg_raw, gt, _ = gguf_iq2.get_raw_3d(f"blk.{l}.ffn_gate_exps.weight")
        wu_raw, ut, _ = gguf_iq2.get_raw_3d(f"blk.{l}.ffn_up_exps.weight")
        v3_iq2_layers.append((
            torch.from_numpy(wg_raw.copy()).to("cuda:0"),
            torch.from_numpy(wu_raw.copy()).to("cuda:0"),
            lo2, hi1, sc, gt, ut,
        ))
    del v3_t2_layers
    torch.cuda.empty_cache()

    ms_40l_v3iq2_0    = bench_40l_nf3(v3_iq2_layers, [0.0] * num_layers, mode_id=1)
    ms_40l_v3iq2_22   = bench_40l_nf3(v3_iq2_layers, taus_t2_22, mode_id=1)
    ms_40l_v3iq2_35   = bench_40l_nf3(v3_iq2_layers, taus_t2_35, mode_id=1)
    ms_40l_v3iq2_35_s = bench_40l_nf3(v3_iq2_layers, taus_t2_35, mode_id=2)
    print(
        f"40L Cold-L2 B=1 V3-3B-IQ2 (Direct): 0%={ms_40l_v3iq2_0:.3f} | 22%={ms_40l_v3iq2_22:.3f} | "
        f"35%={ms_40l_v3iq2_35:.3f} ms (Split-N 35%={ms_40l_v3iq2_35_s:.3f} ms)",
        flush=True,
    )

    # Swap NF3 W_down -> Dense IQ2_S W_down -> measure 40L Dense IQ2_S & W_up-Only IQ2_S B=1!
    iq2_dense_layers = []
    for l in range(num_layers):
        wg, wu, _, _, _, gt, ut = v3_iq2_layers[l]
        v3_iq2_layers[l] = None
        wd_raw, dt, _ = gguf_iq2.get_raw_3d(f"blk.{l}.ffn_down_exps.weight")
        iq2_dense_layers.append((wg, wu, torch.from_numpy(wd_raw.copy()).to("cuda:0"), gt, ut, dt))
    del v3_iq2_layers
    torch.cuda.empty_cache()

    def bench_40l_dense(layers_list, taus=None, warmup=5, iters=30):
        for _ in range(warmup):
            for l in range(num_layers):
                x1, ti1, tw1 = real_acts_b1[l]
                wg, wu, wd, gt, ut, dt = layers_list[l]
                if taus is None:
                    ext.dense_moe_forward_ws(x1, ti1, tw1, wg, wu, wd, ws_dense["x_q"], z_d1, ws_dense["z_q"], out_d1, gt, dt)
                else:
                    ext.tensor_splice_moe_forward_ws(x1, ti1, tw1, wg, wu, wd, ws_dense["x_q"], z_d1, ws_dense["z_q"], out_d1, gt, ut, dt, taus[l], None)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            for l in range(num_layers):
                x1, ti1, tw1 = real_acts_b1[l]
                wg, wu, wd, gt, ut, dt = layers_list[l]
                if taus is None:
                    ext.dense_moe_forward_ws(x1, ti1, tw1, wg, wu, wd, ws_dense["x_q"], z_d1, ws_dense["z_q"], out_d1, gt, dt)
                else:
                    ext.tensor_splice_moe_forward_ws(x1, ti1, tw1, wg, wu, wd, ws_dense["x_q"], z_d1, ws_dense["z_q"], out_d1, gt, ut, dt, taus[l], None)
        ev1.record()
        torch.cuda.synchronize()
        return round(ev0.elapsed_time(ev1) / iters, 3)

    ms_40l_iq2_dense = bench_40l_dense(iq2_dense_layers, taus=None)
    ms_40l_iq2_wup35 = bench_40l_dense(iq2_dense_layers, taus=taus_t2_35)
    print(f"40L Cold-L2 B=1 Dense IQ2_S={ms_40l_iq2_dense:.3f} ms | W_up-Only IQ2_S 35%={ms_40l_iq2_wup35:.3f} ms", flush=True)

    del iq2_dense_layers
    gc.collect()
    torch.cuda.empty_cache()

    # Load all 40L Dense Q4_K_S (16.9 GiB) -> measure 40L Dense Q4_K_S B=1!
    q4_dense_layers = []
    for l in range(num_layers):
        wg_raw, gt, _ = gguf_q4.get_raw_3d(f"blk.{l}.ffn_gate_exps.weight")
        wu_raw, ut, _ = gguf_q4.get_raw_3d(f"blk.{l}.ffn_up_exps.weight")
        wd_raw, dt, _ = gguf_q4.get_raw_3d(f"blk.{l}.ffn_down_exps.weight")
        q4_dense_layers.append((
            torch.from_numpy(wg_raw.copy()).to("cuda:0"),
            torch.from_numpy(wu_raw.copy()).to("cuda:0"),
            torch.from_numpy(wd_raw.copy()).to("cuda:0"),
            gt, ut, dt,
        ))
    ms_40l_q4_dense = bench_40l_dense(q4_dense_layers, taus=None)
    print(f"40L Cold-L2 B=1 Dense Q4_K_S={ms_40l_q4_dense:.3f} ms", flush=True)

    cold_40l = {
        "dense_q4_k_s_ms": ms_40l_q4_dense,
        "dense_iq2_s_ms": ms_40l_iq2_dense,
        "wup_only_iq2_35_ms": ms_40l_iq2_wup35,
        "v3_iq2_direct_0_ms": ms_40l_v3iq2_0,
        "v3_iq2_direct_22_ms": ms_40l_v3iq2_22,
        "v3_iq2_direct_35_ms": ms_40l_v3iq2_35,
        "v3_iq2_splitn_35_ms": ms_40l_v3iq2_35_s,
        "v3_t2_direct_0_ms": ms_40l_t2_0,
        "v3_t2_direct_22_ms": ms_40l_t2_22,
        "v3_t2_direct_35_ms": ms_40l_t2_35,
        "speedup_v3_iq2_35_vs_q4": round(ms_40l_q4_dense / ms_40l_v3iq2_35, 3),
        "speedup_v3_iq2_35_vs_iq2": round(ms_40l_iq2_dense / ms_40l_v3iq2_35, 3),
        "speedup_v3_iq2_35_vs_wup35": round(ms_40l_iq2_wup35 / ms_40l_v3iq2_35, 3),
        "speedup_v3_iq2_direct_vs_splitn": round(ms_40l_v3iq2_35_s / ms_40l_v3iq2_35, 3),
        "speedup_v3_t2_35_vs_q4": round(ms_40l_q4_dense / ms_40l_t2_35, 3),
        "speedup_v3_t2_35_vs_iq2": round(ms_40l_iq2_dense / ms_40l_t2_35, 3),
        "speedup_v3_t2_22_vs_q4": round(ms_40l_q4_dense / ms_40l_t2_22, 3),
    }
    print(
        f"40L Cold-L2 B=1 SUMMARY | V3-IQ2-35% vs Q4={cold_40l['speedup_v3_iq2_35_vs_q4']:.2f}x, "
        f"vs IQ2={cold_40l['speedup_v3_iq2_35_vs_iq2']:.2f}x, vs Wup35={cold_40l['speedup_v3_iq2_35_vs_wup35']:.2f}x, "
        f"Direct vs Split-N={cold_40l['speedup_v3_iq2_direct_vs_splitn']:.2f}x | "
        f"V3-T2-35% vs Q4={cold_40l['speedup_v3_t2_35_vs_q4']:.2f}x, vs IQ2={cold_40l['speedup_v3_t2_35_vs_iq2']:.2f}x",
        flush=True,
    )

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "kernel_version": "v3.2 (zero-atomic 8-warp/block direct-write NF3 + fused quantize_q8_1_and_zero + pre-allocated workspaces)",
        "quant_pack_40l_sec": quant_time_sec,
        "v3_t2_moe_vram_mib": moe_vram_t2_mib,
        "v3_t2_total_model_vram_mib": total_vram_t2_mib,
        "v3_t2_exact_bpw": {
            "gate_bpw": gate_bpw_t2,
            "up_bpw": up_bpw_t2,
            "down_nf3_bpw": down_bpw_nf3,
            "stored_bpw": stored_bpw_t2,
        },
        "correctness_cos": correctness,
        "v3_t2_single_path_quality": {
            "skip_0": res_t2_0,
            "skip_22": res_t2_22,
            "skip_35": res_t2_35,
        },
        "l10_hot_l2_ws_batch_sweep_us": batch_sweep,
        "cold_l2_40layer_b1_decode_ms": cold_40l,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/qwen4_exp25_v32_b1_direct_nf3_e2e.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    vol.commit()
    print(f"=== EXP 25 COMPLETE in {out['elapsed_sec']}s ===", flush=True)
    return out


@app.local_entrypoint()
def main():
    res = run_exp25_v32.remote()
    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "qwen4_exp25_v32_b1_direct_nf3_e2e.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}", flush=True)
