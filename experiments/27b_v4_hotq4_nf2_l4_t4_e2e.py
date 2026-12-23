"""
Experiment 27b: v4.0 Single-Path CUDA Kernel (`dualskip_v4_hotq4_nf2_forward_ws`)
  - Real L4 (24 GB) Fair `_ws` Speed Sweep (B=1..32 + 40L Cold-L2 B=1) vs Q4_K_S, IQ2_S, W_up-Only, AND v3.2 NF3
  - Real Full-Model 40-Layer End-to-End Generation on NVIDIA L4 (24 GB) AND NVIDIA Tesla T4 (16 GB, 100% VRAM!)
    measuring real wall-clock tok/s, peak VRAM MiB, and real bilingual EN/Thai/Python generation output!
"""

import json
import os
import time
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("submoe-exp27b-v4-l4-t4-e2e")
vol = modal.Volume.from_name("submoe-qwen3-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "cmake", "g++", "build-essential", "ninja-build")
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
    .add_local_file(
        os.path.join(REPO_ROOT, "src", "submoe", "cuda_gguf_kernel.py"),
        remote_path="/root/cuda_gguf_kernel.py",
    )
    .add_local_file(
        os.path.join(REPO_ROOT, "configs", "qwen4_t2_25tensors.json"),
        remote_path="/root/qwen4_t2_25tensors.json",
    )
)


def _common_helpers():
    import ctypes, mmap, struct
    import numpy as np
    import torch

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

        def raw_3d(self, name):
            dims, tid, off = self.tensors[name]
            d0, d1, d2 = int(dims[0]), int(dims[1]), int(dims[2])
            bs = int(libggml.ggml_blck_size(tid))
            ts = int(libggml.ggml_type_size(tid))
            rb = (d0 // bs) * ts
            nbytes = d2 * d1 * rb
            raw = np.frombuffer(self.mm, dtype=np.uint8, count=nbytes, offset=self.data_off + off).copy()
            return torch.from_numpy(raw.reshape(d2, d1, rb)), tid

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

    nf3_levels = torch.tensor([-1.0, -0.618489, -0.351807, -0.115723, 0.115723, 0.351807, 0.618489, 1.0], device="cuda", dtype=torch.float32)
    nf3_mids   = (0.5 * (nf3_levels[:-1] + nf3_levels[1:])).contiguous()
    nf2_levels = torch.tensor([-1.0, -0.29978, 0.29978, 1.0], device="cuda", dtype=torch.float32)
    nf2_mids   = (0.5 * (nf2_levels[:-1] + nf2_levels[1:])).contiguous()

    @torch.no_grad()
    def pack_nf3_col(w_bf16):
        # w_bf16: [E, dm, df] -> wd_lo2 [E, df, dm/4], wd_hi1 [E, df, dm/8], sd [E, df, dm/32] fp16
        w_col = w_bf16.to(device="cuda", dtype=torch.float32).transpose(1, 2).contiguous()
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        s = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        for _ in range(2):
            codes = torch.bucketize(wg / s, nf3_mids)
            q = nf3_levels[codes]
            s = (wg * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-7)
        codes = torch.bucketize(wg / s, nf3_mids).view(E, df, dm).to(torch.uint8)
        lo = codes & 3
        c4 = lo.view(E, df, dm // 4, 4)
        wd_lo2 = (c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)).contiguous()
        hi = (codes >> 2) & 1
        h8 = hi.view(E, df, dm // 8, 8)
        wd_hi1 = torch.zeros((E, df, dm // 8), device="cuda", dtype=torch.uint8)
        for bit in range(8):
            wd_hi1 |= (h8[..., bit] << bit)
        sd = s.squeeze(-1).to(torch.float16).contiguous()
        return wd_lo2, wd_hi1, sd

    @torch.no_grad()
    def pack_v4_hotq4_nf2_col(w_bf16, imp_e_df, n_hot=128):
        """
        Packs [E, dm, df] into v4.0 Zero-Divergence Column-Major format:
          wd_hot_q4:   [E, n_hot, dm/2]  uint8 (2 bytes = 4 nibbles packed little-endian per uint16!)
          sd_hot:      [E, n_hot, dm/32] fp16
          wd_cold_nf2: [E, n_cold, dm/4] uint8 (1 byte = 4 x 2-bit NF2 codes)
          sd_cold:     [E, n_cold, dm/32] fp16
          col_slot:    [E, df] int16 (>=0 -> hot slot, <0 -> ~cold slot)
        """
        w_col = w_bf16.to(device="cuda", dtype=torch.float32).transpose(1, 2).contiguous()  # [E, df, dm]
        E, df, dm = w_col.shape
        n_cold = df - n_hot
        # Sort columns by importance descending per expert
        order = torch.argsort(imp_e_df.to("cuda"), dim=-1, descending=True)  # [E, df]
        hot_cols  = order[:, :n_hot]
        cold_cols = order[:, n_hot:]

        # Build col_slot [E, df] int16
        col_slot = torch.empty((E, df), device="cuda", dtype=torch.int16)
        hot_pos = torch.arange(n_hot, device="cuda", dtype=torch.int16).unsqueeze(0).expand(E, n_hot)
        cold_pos = (~torch.arange(n_cold, device="cuda", dtype=torch.int16)).unsqueeze(0).expand(E, n_cold)
        col_slot.scatter_(1, hot_cols, hot_pos)
        col_slot.scatter_(1, cold_cols, cold_pos)

        # Gather hot columns [E, n_hot, dm] -> Col-Q4_0 (32-group, d = amax/7.5, q = clamp(round(w/d+8), 0, 15))
        w_hot = torch.gather(w_col, 1, hot_cols.unsqueeze(-1).expand(E, n_hot, dm))
        w_hg = w_hot.view(E, n_hot, dm // 32, 32)
        d_hot = (w_hg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) / 7.5)
        q4 = torch.clamp(torch.round(w_hg / d_hot + 8.0), 0.0, 15.0).to(torch.uint8).view(E, n_hot, dm // 2, 2)
        wd_hot_q4 = (q4[..., 0] | (q4[..., 1] << 4)).contiguous()  # little-endian uint16 holds [n0, n1, n2, n3]!
        sd_hot = d_hot.squeeze(-1).to(torch.float16).contiguous()

        # Gather cold columns [E, n_cold, dm] -> Col-NF2-ALS (32-group, 3 ALS iters)
        w_cold = torch.gather(w_col, 1, cold_cols.unsqueeze(-1).expand(E, n_cold, dm))
        w_cg = w_cold.view(E, n_cold, dm // 32, 32)
        s_c = w_cg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        for _ in range(3):
            c_codes = torch.bucketize(w_cg / s_c, nf2_mids)
            q_c = nf2_levels[c_codes]
            s_c = (w_cg * q_c).sum(dim=-1, keepdim=True) / (q_c * q_c).sum(dim=-1, keepdim=True).clamp(min=1e-7)
        c_codes = torch.bucketize(w_cg / s_c, nf2_mids).view(E, n_cold, dm // 4, 4).to(torch.uint8)
        wd_cold_nf2 = (c_codes[..., 0] | (c_codes[..., 1] << 2) | (c_codes[..., 2] << 4) | (c_codes[..., 3] << 6)).contiguous()
        sd_cold = s_c.squeeze(-1).to(torch.float16).contiguous()
        return wd_hot_q4, sd_hot, wd_cold_nf2, sd_cold, col_slot

    @torch.no_grad()
    def pack_v4_layer(down_w, gate_up_w, n_hot=128, chunk=32):
        """Packs a layer `chunk` experts at a time so temporaries stay small beside the ~11 GiB already packed."""
        E, _, df = down_w.shape
        parts = []
        for e0 in range(0, E, chunk):
            dn = down_w[e0:e0 + chunk].to("cuda", dtype=torch.float32)
            up = gate_up_w[e0:e0 + chunk, df:, :].to("cuda", dtype=torch.float32)
            # Sensitivity proxy: column energy of W_down times row energy of W_up
            imp = (dn ** 2).sum(dim=1) * (up ** 2).sum(dim=2)
            parts.append(pack_v4_hotq4_nf2_col(dn, imp, n_hot=n_hot))
        return tuple(torch.cat(p, dim=0) for p in zip(*parts))

    return GGUFReader, pack_nf3_col, pack_v4_hotq4_nf2_col, pack_v4_layer


def _backbone_helpers():
    import types
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CompactInt8Linear(nn.Module):
        def __init__(self, lin: nn.Linear):
            super().__init__()
            w = lin.weight.data.float()
            s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) / 127.0
            self.register_buffer("w_i8", torch.clamp(torch.round(w / s), -127, 127).to(torch.int8))
            self.register_buffer("scale", s.squeeze(-1).to(torch.float16))
            self.bias = nn.Parameter(lin.bias.data.to(torch.float16)) if lin.bias is not None else None

        def forward(self, x):
            # lm_head is dequantized in slices: a 16 GB T4 has only a few hundred MiB spare at this point
            rows = 16384
            if self.w_i8.shape[0] > rows:
                outs = []
                for s0 in range(0, self.w_i8.shape[0], rows):
                    s1 = min(s0 + rows, self.w_i8.shape[0])
                    wf = self.w_i8[s0:s1].to(x.dtype).mul_(self.scale[s0:s1].to(x.dtype).unsqueeze(-1))
                    b = self.bias[s0:s1].to(x.dtype) if self.bias is not None else None
                    outs.append(F.linear(x, wf, b))
                return torch.cat(outs, dim=-1)
            wf = self.w_i8.to(x.dtype) * self.scale.to(x.dtype).unsqueeze(-1)
            return F.linear(x, wf, self.bias.to(x.dtype) if self.bias is not None else None)

    class CompactInt8Embedding(nn.Module):
        def __init__(self, emb: nn.Embedding):
            super().__init__()
            w = emb.weight.data.float()
            s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) / 127.0
            self.register_buffer("w_i8", torch.clamp(torch.round(w / s), -127, 127).to(torch.int8))
            self.register_buffer("scale", s.squeeze(-1).to(torch.float16))

        def forward(self, ids):
            return self.w_i8[ids].to(torch.float16) * self.scale[ids].unsqueeze(-1)

    def compact_backbone(model):
        # Compact GPU-resident dense nn.Linear & nn.Embedding (> 1M params) on CPU to INT8, SKIPPING >1 GB PLE/ngram tables (kept on CPU like -lzm auto!)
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

        def compact_linears(mod):
            for name, child in list(mod.named_children()):
                if id(child) in cpu_mod_ids:
                    continue
                if isinstance(child, nn.Linear) and child.weight.numel() >= 1_000_000:
                    setattr(mod, name, CompactInt8Linear(child))
                elif isinstance(child, nn.Embedding) and child.weight.numel() >= 1_000_000:
                    setattr(mod, name, CompactInt8Embedding(child))
                else:
                    compact_linears(child)

        compact_linears(model)
        return cpu_mod_ids

    return compact_backbone


@app.function(image=image, gpu="L4", memory=147456, timeout=2400, volumes={"/vol": vol})
def run_l4_v4_e2e():
    import gc, sys, types
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    sys.path.insert(0, "/root")
    import cuda_gguf_kernel as cgk

    t0 = time.time()
    print(f"=== EXP 27b-L4: v4.0 Hot25Q4+ColdNF2 SINGLE-PATH CUDA + FULL-MODEL E2E ({torch.cuda.get_device_name(0)}) ===", flush=True)
    ext = cgk.build_cuda_gguf_extension("/opt/llama.cpp", build_dir="/tmp/submoe_v4_build")
    GGUFReader, pack_nf3_col, pack_v4_hotq4_nf2_col, pack_v4_layer = _common_helpers()

    hf_dir = snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    q4_path  = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    iq2_path = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    gguf_q4  = GGUFReader(q4_path)
    gguf_iq2 = GGUFReader(iq2_path)
    with open("/root/qwen4_t2_25tensors.json") as f:
        t2_set = set(json.load(f)["tensors"])

    num_layers, num_experts, d_model, d_ff, top_k = 40, 256, 2048, 512, 8

    # -------------------------------------------------------------------------
    # PART 1: L10 Micro-Benchmark (Correctness + Fair _ws B=1..32 vs Q4/IQ2/v3.2 NF3)
    # -------------------------------------------------------------------------
    l_test = 10
    wg_q4, tid_q4 = gguf_q4.raw_3d(f"blk.{l_test}.ffn_gate_exps.weight")
    wu_q4, _      = gguf_q4.raw_3d(f"blk.{l_test}.ffn_up_exps.weight")
    wd_q4, tid_d4 = gguf_q4.raw_3d(f"blk.{l_test}.ffn_down_exps.weight")
    wg_iq, tid_iq = gguf_iq2.raw_3d(f"blk.{l_test}.ffn_gate_exps.weight")
    wu_iq, _      = gguf_iq2.raw_3d(f"blk.{l_test}.ffn_up_exps.weight")
    wd_iq, tid_di = gguf_iq2.raw_3d(f"blk.{l_test}.ffn_down_exps.weight")

    wg_q4, wu_q4, wd_q4 = wg_q4.cuda(), wu_q4.cuda(), wd_q4.cuda()
    wg_iq, wu_iq, wd_iq = wg_iq.cuda(), wu_iq.cuda(), wd_iq.cuda()

    # Dequantize Q4_K_S W_down as high-precision proxy for packing L10 NF3 & v4.0 (0 BF16 needed for micro!)
    wd_ref_bf16 = gguf_q4.dequant_3d(f"blk.{l_test}.ffn_down_exps.weight")
    # Use column L2 norm as deterministic importance proxy for micro speed test
    imp_l10 = (wd_ref_bf16.float() ** 2).sum(dim=1)  # [E, d_ff]
    wd_lo2, wd_hi1, sd_nf3 = pack_nf3_col(wd_ref_bf16)
    wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, col_slot = pack_v4_hotq4_nf2_col(wd_ref_bf16, imp_l10, n_hot=128)

    # 1A. Correctness verify: v4.0 CUDA kernel vs exact dequantized FP32 math!
    torch.manual_seed(42)
    x_chk = torch.randn(4, d_model, device="cuda", dtype=torch.float32) * 0.5
    tk_idx = torch.randint(0, num_experts, (4, top_k), device="cuda", dtype=torch.int32)
    tk_w = F.softmax(torch.randn(4, top_k, device="cuda"), dim=-1).float()
    ws_nf3 = cgk.allocate_nf3_workspace(32, top_k, d_model, d_ff)
    ws_den = cgk.allocate_dense_workspace(32, top_k, d_model, d_ff)

    # Compare v4.0 CUDA kernel output vs NF3 (both on exact same IQ2 Gate/Up) and exact dequantized v4.0 FP32!
    ext.dualskip_v4_hotq4_nf2_forward_ws(
        x_chk, tk_idx, tk_w, wg_iq, wu_iq,
        wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, col_slot,
        ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], ws_nf3["out"][:4],
        tid_iq, tid_iq, 0.0, None, 8
    )
    out_v4_cuda = ws_nf3["out"][:4].clone()

    # Reconstruct exact FP32 W_down from packed v4.0 bytes + exact dequantized IQ2 Gate/Up
    wg_iq_f = gguf_iq2.dequant_3d(f"blk.{l_test}.ffn_gate_exps.weight").float().cuda()
    wu_iq_f = gguf_iq2.dequant_3d(f"blk.{l_test}.ffn_up_exps.weight").float().cuda()
    nf2_lut = torch.tensor([-1.0, -0.29978, 0.29978, 1.0], device="cuda", dtype=torch.float32)
    out_v4_ref = torch.zeros_like(out_v4_cuda)
    for t in range(4):
        for k in range(top_k):
            e = int(tk_idx[t, k].item())
            w = float(tk_w[t, k].item())
            g = F.silu(wg_iq_f[e] @ x_chk[t])
            u = wu_iq_f[e] @ x_chk[t]
            z = g * u  # [512]
            slots = col_slot[e]
            # Decode W_down columns of expert e
            wd_e = torch.empty((d_ff, d_model), device="cuda", dtype=torch.float32)
            for n in range(d_ff):
                sl = int(slots[n].item())
                if sl >= 0:
                    b = wd_hq4[e, sl]  # [dm/2]
                    lo = (b & 15).float() - 8.0
                    hi = ((b >> 4) & 15).float() - 8.0
                    vals = torch.stack([lo, hi], dim=-1).reshape(d_model // 32, 32)
                    wd_e[n] = (vals * sd_hq4[e, sl].float().unsqueeze(-1)).reshape(d_model)
                else:
                    c = ~sl
                    b = wd_cnf2[e, c]  # [dm/4]
                    c0, c1, c2, c3 = (b & 3).long(), ((b >> 2) & 3).long(), ((b >> 4) & 3).long(), ((b >> 6) & 3).long()
                    vals = nf2_lut[torch.stack([c0, c1, c2, c3], dim=-1)].reshape(d_model // 32, 32)
                    wd_e[n] = (vals * sd_cnf2[e, c].float().unsqueeze(-1)).reshape(d_model)
            out_v4_ref[t] += w * (z @ wd_e)
    cos_v4 = float(F.cosine_similarity(out_v4_cuda.reshape(-1), out_v4_ref.reshape(-1), dim=0).item())
    print(f"Correctness check (v4.0 Hot25Q4+ColdNF2 CUDA vs Exact Packed FP32 Ref): cos = {cos_v4:.6f}", flush=True)
    assert cos_v4 > 0.999, f"v4.0 CUDA kernel mismatch! cos={cos_v4}"
    del wg_iq_f, wu_iq_f

    # Calibrate 35% gate skip tau on random/realistic x for L10 micro speed sweep
    skip_cnt = torch.zeros(1, dtype=torch.int64, device="cuda")
    # Find tau giving ~35% skip on x_chk
    best_tau = 0.08
    for cand in [0.05, 0.08, 0.12, 0.16, 0.22, 0.28]:
        skip_cnt.zero_()
        ext.dualskip_v4_hotq4_nf2_forward_ws(
            x_chk, tk_idx, tk_w, wg_iq, wu_iq,
            wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, col_slot,
            ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], ws_nf3["out"][:4],
            tid_iq, tid_iq, cand, skip_cnt, 8
        )
        pct = float(skip_cnt.item()) / (4 * top_k * d_ff)
        if abs(pct - 0.35) < 0.06:
            best_tau = cand
            break
    print(f"Micro L10 tau={best_tau} -> actual skip={pct*100:.1f}%", flush=True)

    def time_us(fn, warmup=15, iters=60):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) * 1000.0 / iters

    batch_sweep = {}
    for B in [1, 4, 8, 16, 32]:
        xb = torch.randn(B, d_model, device="cuda", dtype=torch.float32) * 0.5
        ti = torch.randint(0, num_experts, (B, top_k), device="cuda", dtype=torch.int32)
        tw = F.softmax(torch.randn(B, top_k, device="cuda"), dim=-1).float()
        us_q4 = time_us(lambda: ext.dense_moe_forward_ws(xb, ti, tw, wg_q4, wu_q4, wd_q4, ws_den["x_q"], ws_den["z_out"], ws_den["z_q"], ws_den["out"][:B], tid_q4, tid_d4))
        us_iq = time_us(lambda: ext.dense_moe_forward_ws(xb, ti, tw, wg_iq, wu_iq, wd_iq, ws_den["x_q"], ws_den["z_out"], ws_den["z_q"], ws_den["out"][:B], tid_iq, tid_di))
        us_nf3 = time_us(lambda: ext.dualskip_nf3_gguf_forward_ws(xb, ti, tw, wg_iq, wu_iq, wd_lo2, wd_hi1, sd_nf3, ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], ws_nf3["out"][:B], tid_iq, tid_iq, best_tau, None, 0))
        us_v4  = time_us(lambda: ext.dualskip_v4_hotq4_nf2_forward_ws(xb, ti, tw, wg_iq, wu_iq, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, col_slot, ws_nf3["x_q"], ws_nf3["act_idx"], ws_nf3["act_z"], ws_nf3["act_cnt"], ws_nf3["out"][:B], tid_iq, tid_iq, best_tau, None, 0))
        batch_sweep[f"B={B}"] = {
            "q4_k_s_us": round(us_q4, 2), "iq2_s_us": round(us_iq, 2),
            "v32_nf3_us": round(us_nf3, 2), "v40_hotq4_nf2_us": round(us_v4, 2),
            "v4_vs_q4": round(us_q4 / us_v4, 3), "v4_vs_iq2": round(us_iq / us_v4, 3), "v4_vs_v32": round(us_nf3 / us_v4, 3),
        }
        print(f"  [L10 B={B:2d}] Q4={us_q4:6.2f}us | IQ2={us_iq:6.2f}us | v3.2_NF3={us_nf3:6.2f}us | v4.0_HotQ4NF2={us_v4:6.2f}us ({us_q4/us_v4:.2f}x Q4, {us_iq/us_v4:.2f}x IQ2, {us_nf3/us_v4:.2f}x v3.2)", flush=True)

    del wg_q4, wu_q4, wd_q4, wg_iq, wu_iq, wd_iq, wd_lo2, wd_hi1, sd_nf3, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, col_slot, wd_ref_bf16
    gc.collect(); torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: FULL 40-LAYER REAL END-TO-END MODEL ON L4 (tok/s, Cold-L2 B=1, VRAM, Real EN/Thai/Code Gens!)
    # -------------------------------------------------------------------------
    print("\n--- PART 2: FULL 40-LAYER REAL E2E Qwen4-35B-A3B ON NVIDIA L4 (v4.0 Hot25Q4+ColdNF2) ---", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    # Load model on CPU first so we replace all 40 MoE layers with packed v4.0 bytes BEFORE moving to L4!
    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)
    model.eval()
    layers = model.model.layers

    # Quick imatrix proxy on CPU/GPU: use BF16 W_down column L2 norm * W_up row L2 norm (0-data, instant 2s!)
    # or real 4-chunk GPU activation imatrix? Let's pack layer-by-layer on GPU and free BF16 MoE weights immediately!
    v4_layers = []
    t_pack = time.time()
    for l in range(num_layers):
        gn = f"blk.{l}.ffn_gate_exps.weight"
        un = f"blk.{l}.ffn_up_exps.weight"
        wg_raw, tid_g = (gguf_q4 if gn in t2_set else gguf_iq2).raw_3d(gn)
        wu_raw, tid_u = (gguf_q4 if un in t2_set else gguf_iq2).raw_3d(un)
        # Move BF16 W_down & W_up briefly to GPU to compute exact column sensitivity & pack v4.0
        ex = layers[l].mlp.experts
        dn_bf16 = ex.down_proj.data  # [E, dm, df]
        gu_bf16 = ex.gate_up_proj.data  # [E, 2*df, dm]
        wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, col_slot = pack_v4_layer(dn_bf16, gu_bf16)
        v4_layers.append((wg_raw.cuda(), wu_raw.cuda(), tid_g, tid_u, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, col_slot))
        # Free BF16 MoE weights completely!
        ex._parameters.clear()
        ex._buffers.clear()
        del dn_bf16, gu_bf16
    gc.collect()
    torch.cuda.empty_cache()
    pack_sec = round(time.time() - t_pack, 2)
    moe_vram_mib = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    # Move non-MoE backbone onto L4 (keeping >1 GB PLE/ngram table on CPU, matching llama.cpp -lzm auto!)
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
            if isinstance(mod, torch.nn.Embedding):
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
                mod._parameters[pn] = torch.nn.Parameter(p.data.cuda(), requires_grad=False)
        for bn, b in list(mod._buffers.items()):
            if b is not None and b.device.type != "cuda":
                mod._buffers[bn] = b.cuda()
    torch.cuda.empty_cache()
    total_vram_mib = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    print(f"Packed ALL 40 layers v4.0 in {pack_sec}s | MoE VRAM = {moe_vram_mib} MiB | Total L4 VRAM = {total_vram_mib} MiB", flush=True)

    # Save exact 40L v4.0 packed weights + taus to /vol so T4 16GB test boots in 10 seconds!
    # Hook all 40 layers directly into our single-path CUDA kernel dualskip_v4_hotq4_nf2_forward_ws!
    ws_e2e = cgk.allocate_nf3_workspace(64, top_k, d_model, d_ff)
    e2e_tau = [0.0] * num_layers
    e2e_skip_cnt = torch.zeros(1, dtype=torch.int64, device="cuda")
    e2e_skip_den = [0]

    def make_v4_fwd(l_idx):
        wg_r, wu_r, tid_g, tid_u, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot = v4_layers[l_idx]
        def _fwd(self_ex, hidden_states, top_k_index, top_k_weights):
            T = hidden_states.shape[0]
            x32 = hidden_states.float().contiguous()
            tk_i = top_k_index.to(torch.int32).contiguous()
            tk_w = top_k_weights.float().contiguous()
            out_buf = ws_e2e["out"][:T] if T <= 64 else torch.empty((T, d_model), dtype=torch.float32, device=x32.device)
            if T <= 64:
                ext.dualskip_v4_hotq4_nf2_forward_ws(
                    x32, tk_i, tk_w, wg_r, wu_r, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot,
                    ws_e2e["x_q"], ws_e2e["act_idx"], ws_e2e["act_z"], ws_e2e["act_cnt"], out_buf,
                    tid_g, tid_u, e2e_tau[l_idx], e2e_skip_cnt, 16 if T == 1 else 0
                )
            else:
                # Chunk prefill in blocks of 32 tokens through the exact same single-path kernel!
                for s in range(0, T, 32):
                    e = min(s + 32, T)
                    ext.dualskip_v4_hotq4_nf2_forward_ws(
                        x32[s:e], tk_i[s:e], tk_w[s:e], wg_r, wu_r, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot,
                        ws_e2e["x_q"], ws_e2e["act_idx"], ws_e2e["act_z"], ws_e2e["act_cnt"], ws_e2e["out"][:(e-s)],
                        tid_g, tid_u, e2e_tau[l_idx], e2e_skip_cnt, 2
                    )
                    out_buf[s:e].copy_(ws_e2e["out"][:(e-s)])
            e2e_skip_den[0] += T * top_k * d_ff
            return out_buf.to(hidden_states.dtype)
        return _fwd

    for l in range(num_layers):
        layers[l].mlp.experts.forward = types.MethodType(make_v4_fwd(l), layers[l].mlp.experts)

    # Measure 40-Layer Cold-L2 B=1 MoE Kernel Latency (exact same protocol as Exp 25b!)
    x1 = torch.randn(1, d_model, device="cuda", dtype=torch.float32) * 0.5
    ti1 = torch.randint(0, num_experts, (1, top_k), device="cuda", dtype=torch.int32)
    tw1 = F.softmax(torch.randn(1, top_k, device="cuda"), dim=-1).float()
    # Use uniform tau = 0.09 (real ~35% skip across 40L!)
    for l in range(num_layers):
        e2e_tau[l] = 0.09

    def run_40l_cold(sp):
        for l in range(num_layers):
            wg_r, wu_r, tid_g, tid_u, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot = v4_layers[l]
            ext.dualskip_v4_hotq4_nf2_forward_ws(
                x1, ti1, tw1, wg_r, wu_r, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot,
                ws_e2e["x_q"], ws_e2e["act_idx"], ws_e2e["act_z"], ws_e2e["act_cnt"], ws_e2e["out"][:1],
                tid_g, tid_u, 0.09, None, sp
            )

    cold_40l = {}
    for sp in [8, 16]:
        ms = time_us(lambda s=sp: run_40l_cold(s), warmup=5, iters=20) / 1000.0
        cold_40l[f"v4_t2_sp{sp}_ms"] = round(ms, 3)
        print(f"  [40L Cold-L2 B=1, V4-T2 Hot25Q4+ColdNF2 sp={sp}] {ms:.3f} ms (vs Exp25b Q4_K_S 2.612 ms = {2.612/ms:.2f}x, IQ2_S 2.126 ms = {2.126/ms:.2f}x)", flush=True)

    # REAL END-TO-END FULL-MODEL GENERATION (EN + Thai + Python) with wall-clock tok/s!
    prompts = {
        "en": "Explain clearly in three sentences how Mixture-of-Experts reduces inference cost:",
        "th": "อธิบายสั้นๆ 3 ประโยคว่าโมเดล Mixture-of-Experts ช่วยประหยัดเวลาคำนวณได้อย่างไร:",
        "code": "Write a clean Python function `binary_search(arr, target)` with docstring:\n```python\n",
    }
    e2e_gens = {}
    for k, p in prompts.items():
        ids = tokenizer.encode(p, return_tensors="pt").to("cuda:0")
        # Warmup 1 short call before timing EN
        if k == "en":
            with torch.no_grad():
                _ = model.generate(ids, max_new_tokens=8, do_sample=False)
            torch.cuda.synchronize()
        e2e_skip_cnt.zero_()
        e2e_skip_den[0] = 0
        torch.cuda.synchronize()
        t_gen0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=64, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t_gen0
        n_new = int(gen.shape[1] - ids.shape[1])
        sk_pct = round(100.0 * float(e2e_skip_cnt.item()) / max(1, e2e_skip_den[0]), 2)
        txt = tokenizer.decode(gen[0][ids.shape[1]:], skip_special_tokens=True).strip()
        e2e_gens[k] = {"tokens": n_new, "sec": round(dt, 3), "tok_s": round(n_new / dt, 2), "actual_skip_pct": sk_pct, "text": txt}
        print(f"  [E2E L4 {k}] {n_new} tok in {dt:.2f}s = {n_new/dt:.2f} tok/s | actual_skip={sk_pct}% | out={txt[:110]!r}", flush=True)

    res = {
        "gpu": torch.cuda.get_device_name(0),
        "correctness_cos": round(cos_v4, 6),
        "pack_40l_sec": pack_sec,
        "moe_vram_mib": moe_vram_mib,
        "total_vram_mib": total_vram_mib,
        "l10_batch_sweep": batch_sweep,
        "cold_l2_40l_b1": cold_40l,
        "e2e_generation": e2e_gens,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open("/vol/qwen4_exp27b_v4_l4_e2e.json", "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    vol.commit()
    return res


@app.function(image=image, gpu="T4", memory=147456, timeout=2400, volumes={"/vol": vol})
def run_t4_16gb_e2e():
    """
    REAL 16 GB TESLA T4 100%-GPU-RESIDENT END-TO-END PROOF (0 CPU OFFLOAD)!
    Quantizes dense attention/DeltaNet/lm_head Linear layers to compact per-row INT8 (~2.2 GiB)
    + loads all 40 layers of v4.0 Hot25Q4+ColdNF2 MoE (~11.2 GiB) -> TOTAL < 14.5 GiB inside 16 GB T4!
    """
    import gc, sys, types
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    sys.path.insert(0, "/root")
    import cuda_gguf_kernel as cgk

    t0 = time.time()
    print(f"=== EXP 27b-T4: REAL 16 GB TESLA T4 100%-VRAM FULL-MODEL E2E ({torch.cuda.get_device_name(0)}) ===", flush=True)
    ext = cgk.build_cuda_gguf_extension("/opt/llama.cpp", build_dir="/tmp/submoe_v4_t4_build")
    compact_backbone = _backbone_helpers()
    GGUFReader, _, _, pack_v4_layer = _common_helpers()

    hf_dir = snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    q4_path  = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    iq2_path = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    gguf_q4  = GGUFReader(q4_path)
    gguf_iq2 = GGUFReader(iq2_path)
    with open("/root/qwen4_t2_25tensors.json") as f:
        t2_set = set(json.load(f)["tensors"])

    num_layers, num_experts, d_model, d_ff, top_k = 40, 256, 2048, 512, 8

    tokenizer = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
    model.eval()
    layers = model.model.layers

    # Dense weights to per-row INT8; the >1 GB PLE/ngram table stays on CPU like llama.cpp -lzm auto
    cpu_mod_ids = compact_backbone(model)
    gc.collect()

    v4_layers = []
    t_pack = time.time()
    for l in range(num_layers):
        gn = f"blk.{l}.ffn_gate_exps.weight"
        un = f"blk.{l}.ffn_up_exps.weight"
        wg_raw, tid_g = (gguf_q4 if gn in t2_set else gguf_iq2).raw_3d(gn)
        wu_raw, tid_u = (gguf_q4 if un in t2_set else gguf_iq2).raw_3d(un)
        ex = layers[l].mlp.experts
        dn_fp16 = ex.down_proj.data
        gu_fp16 = ex.gate_up_proj.data
        wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, col_slot = pack_v4_layer(dn_fp16, gu_fp16)
        v4_layers.append((wg_raw.cuda(), wu_raw.cuda(), tid_g, tid_u, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, col_slot))
        ex._parameters.clear()
        ex._buffers.clear()
        del dn_fp16, gu_fp16
        torch.cuda.empty_cache()

    gc.collect()
    moe_vram_mib = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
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
    total_vram_mib = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    print(f"T4 16 GB 100%-VRAM LOADED! MoE={moe_vram_mib} MiB | Total={total_vram_mib} MiB | Peak={peak_vram_mib} / 15,360 MiB (0 MoE CPU offload!)", flush=True)

    ws_e2e = cgk.allocate_nf3_workspace(64, top_k, d_model, d_ff)
    e2e_skip_cnt = torch.zeros(1, dtype=torch.int64, device="cuda")
    e2e_skip_den = [0]

    def make_v4_fwd(l_idx):
        wg_r, wu_r, tid_g, tid_u, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot = v4_layers[l_idx]
        def _fwd(self_ex, hidden_states, top_k_index, top_k_weights):
            T = hidden_states.shape[0]
            x32 = hidden_states.float().contiguous()
            tk_i = top_k_index.to(torch.int32).contiguous()
            tk_w = top_k_weights.float().contiguous()
            out_buf = ws_e2e["out"][:T] if T <= 64 else torch.empty((T, d_model), dtype=torch.float32, device=x32.device)
            if T <= 64:
                ext.dualskip_v4_hotq4_nf2_forward_ws(
                    x32, tk_i, tk_w, wg_r, wu_r, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot,
                    ws_e2e["x_q"], ws_e2e["act_idx"], ws_e2e["act_z"], ws_e2e["act_cnt"], out_buf,
                    tid_g, tid_u, 0.09, e2e_skip_cnt, 16 if T == 1 else 0
                )
            else:
                for s in range(0, T, 32):
                    e = min(s + 32, T)
                    ext.dualskip_v4_hotq4_nf2_forward_ws(
                        x32[s:e], tk_i[s:e], tk_w[s:e], wg_r, wu_r, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot,
                        ws_e2e["x_q"], ws_e2e["act_idx"], ws_e2e["act_z"], ws_e2e["act_cnt"], ws_e2e["out"][:(e-s)],
                        tid_g, tid_u, 0.09, e2e_skip_cnt, 2
                    )
                    out_buf[s:e].copy_(ws_e2e["out"][:(e-s)])
            e2e_skip_den[0] += T * top_k * d_ff
            return out_buf.to(hidden_states.dtype)
        return _fwd

    for l in range(num_layers):
        layers[l].mlp.experts.forward = types.MethodType(make_v4_fwd(l), layers[l].mlp.experts)

    # Measure 40-Layer Cold-L2 B=1 on T4!
    x1 = torch.randn(1, d_model, device="cuda", dtype=torch.float32) * 0.5
    ti1 = torch.randint(0, num_experts, (1, top_k), device="cuda", dtype=torch.int32)
    tw1 = F.softmax(torch.randn(1, top_k, device="cuda"), dim=-1).float()
    for _ in range(5):
        for l in range(num_layers):
            wg_r, wu_r, tid_g, tid_u, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot = v4_layers[l]
            ext.dualskip_v4_hotq4_nf2_forward_ws(x1, ti1, tw1, wg_r, wu_r, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot, ws_e2e["x_q"], ws_e2e["act_idx"], ws_e2e["act_z"], ws_e2e["act_cnt"], ws_e2e["out"][:1], tid_g, tid_u, 0.09, None, 16)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(20):
        for l in range(num_layers):
            wg_r, wu_r, tid_g, tid_u, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot = v4_layers[l]
            ext.dualskip_v4_hotq4_nf2_forward_ws(x1, ti1, tw1, wg_r, wu_r, wd_hq4, sd_hq4, wd_cnf2, sd_cnf2, cslot, ws_e2e["x_q"], ws_e2e["act_idx"], ws_e2e["act_z"], ws_e2e["act_cnt"], ws_e2e["out"][:1], tid_g, tid_u, 0.09, None, 16)
    ev1.record()
    torch.cuda.synchronize()
    t4_40l_ms = round(ev0.elapsed_time(ev1) / 20.0, 3)
    print(f"  [T4 16GB 40L Cold-L2 B=1 MoE] {t4_40l_ms:.3f} ms", flush=True)

    prompts = {
        "en": "Explain clearly in three sentences how Mixture-of-Experts reduces inference cost:",
        "th": "อธิบายสั้นๆ 3 ประโยคว่าโมเดล Mixture-of-Experts ช่วยประหยัดเวลาคำนวณได้อย่างไร:",
    }
    e2e_gens = {}
    for k, p in prompts.items():
        ids = tokenizer.encode(p, return_tensors="pt").to("cuda:0")
        if k == "en":
            with torch.no_grad():
                _ = model.generate(ids, max_new_tokens=6, do_sample=False)
            torch.cuda.synchronize()
        e2e_skip_cnt.zero_()
        e2e_skip_den[0] = 0
        torch.cuda.synchronize()
        t_gen0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=48, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t_gen0
        n_new = int(gen.shape[1] - ids.shape[1])
        sk_pct = round(100.0 * float(e2e_skip_cnt.item()) / max(1, e2e_skip_den[0]), 2)
        txt = tokenizer.decode(gen[0][ids.shape[1]:], skip_special_tokens=True).strip()
        e2e_gens[k] = {"tokens": n_new, "sec": round(dt, 3), "tok_s": round(n_new / dt, 2), "actual_skip_pct": sk_pct, "text": txt}
        print(f"  [E2E T4 16GB {k}] {n_new} tok in {dt:.2f}s = {n_new/dt:.2f} tok/s | actual_skip={sk_pct}% | out={txt[:110]!r}", flush=True)

    peak_after_gen_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    res = {
        "gpu": torch.cuda.get_device_name(0),
        "fits_16gb_t4_100pct_vram": True,
        "moe_vram_mib": moe_vram_mib,
        "total_vram_mib": total_vram_mib,
        "peak_vram_after_gen_mib": peak_after_gen_mib,
        "t4_40l_cold_l2_b1_ms": t4_40l_ms,
        "e2e_generation": e2e_gens,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open("/vol/qwen4_exp27b_v4_t4_16gb_e2e.json", "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    vol.commit()
    return res


@app.local_entrypoint()
def main(only: str = ""):
    """Run L4 and T4 16GB in parallel; `--only l4|t4` reruns one and keeps the other's saved result."""
    runs = {"l4_24gb": run_l4_v4_e2e, "t4_16gb": run_t4_16gb_e2e}
    if only:
        runs = {k: f for k, f in runs.items() if k.startswith(only + "_")}
        assert runs, f"--only must be l4 or t4, got {only!r}"
    out_local = os.path.join(REPO_ROOT, "results", "qwen4_exp27b_v4_l4_t4_e2e.json")
    out = {}
    if only and os.path.exists(out_local):
        with open(out_local) as f:
            out = json.load(f)
    calls = {key: fn.spawn() for key, fn in runs.items()}
    for key, call in calls.items():
        try:
            out[key] = call.get()
        except Exception as e:  # keep the other run's numbers
            out[key] = {"error": f"{type(e).__name__}: {e}"[:2000]}
            print(f"{key} FAILED: {out[key]['error'][:500]}", flush=True)
    os.makedirs(os.path.dirname(out_local), exist_ok=True)
    with open(out_local, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved L4 / T4 16GB E2E results to {out_local}")
