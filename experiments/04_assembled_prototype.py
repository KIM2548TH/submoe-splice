"""
Full Assembled Prototype ("ประกอบร่าง") for Qwen/Qwen4-35B-A3B:
  1. Ultra-Low-Bit Push: Zero-Requantize Row-Splicing down to ~8.0-8.5 GB MoE (< UD-IQ2_XXS!)
     and ~1.45-1.70 eff bpw read using REAL Unsloth UD-IQ1_S + ISTA-DASLab GSQ-RCO-Q4_K_S + Cold-Only Gate-Skip!
  2. Real Side-by-Side Text Generation (4 real prompts: Thai Tech, Python Code, Multi-step Math, EN Analysis)
     comparing BF16 vs Official UD-IQ2_XXS vs Official UD-IQ1_S vs OURS (Sweet Spot / Ultra-Light / Extreme / Drop-In).
  3. Real Triton GPU Decode Kernel Benchmark (Qwen4-35B-A3B exact shape: d_model=2048, d_ff=512, top_k=8):
     Dense FP16 cuBLAS vs Dense Packed INT4 vs OURS Row-Spliced Hot-INT4/Cold-INT2 + Dynamic Cold-Only Gate-Skip!
"""

import ctypes
import json
import math
import os
import struct
import time
import types
from concurrent.futures import ThreadPoolExecutor
import modal

app = modal.App("qwen4-assembled-prototype")
vol = modal.Volume.from_name("qwen4-research-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ca-certificates")
    .pip_install(
        "torch>=2.6.0",
        "accelerate>=1.3.0",
        "safetensors>=0.5.0",
        "huggingface_hub[hf_transfer,hf_xet]>=0.30.0",
        "datasets>=3.0.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "scikit-learn>=1.5.0",
        "einops>=0.8.0",
        "sentencepiece",
        "protobuf",
    )
    .pip_install("git+https://github.com/huggingface/transformers.git")
    .pip_install("tiktoken", "blobfile")
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file(
        os.environ.get("SUBMOE_GGML_LIB", "libggml-base.so"),
        "/root/libggml-base.so",
    )
)

CODE_CORPUS = '''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

@dataclass
class BlockSparseConfig:
    hidden_size: int = 2048
    intermediate_size: int = 512
    num_experts: int = 256
    top_k: int = 8
    block_size: int = 64

class SubBlockCacheManager:
    def __init__(self, num_layers: int, num_experts: int, capacity: int):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.capacity = capacity
        self.vram_slots: Dict[Tuple[int, int], int] = {}
        self.access_counts: Dict[Tuple[int, int], int] = {}
        self.hits = 0
        self.misses = 0

    def lookup(self, layer_idx: int, expert_ids: List[int]):
        missing = []
        for e_id in expert_ids:
            key = (layer_idx, int(e_id))
            self.access_counts[key] = self.access_counts.get(key, 0) + 1
            if key in self.vram_slots:
                self.hits += 1
            else:
                self.misses += 1
                missing.append(key)
        return missing

def gated_delta_rule_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, decay: torch.Tensor):
    batch, heads, seq_len, dk = q.shape
    dv = v.shape[-1]
    state = torch.zeros(batch, heads, dk, dv, device=q.device, dtype=torch.float32)
    outputs = []
    for t in range(seq_len):
        qt = q[:, :, t].float()
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        bt = beta[:, :, t].float().unsqueeze(-1)
        gt = torch.exp(decay[:, :, t].float()).unsqueeze(-1).unsqueeze(-1)
        state = state * gt
        pred = torch.einsum("bhkd,bhk->bhd", state, kt)
        state = state + torch.einsum("bhk,bhd->bhkd", kt, bt * (vt - pred))
        outputs.append(torch.einsum("bhkd,bhk->bhd", state, qt).to(q.dtype))
    return torch.stack(outputs, dim=2), state
''' * 5

THAI_CORPUS = """
สถาปัตยกรรมโมเดลภาษาขนาดใหญ่แบบ Mixture-of-Experts หรือ MoE ได้กลายเป็นหัวใจสำคัญของการพัฒนาปัญญาประดิษฐ์ยุคใหม่ เพราะช่วยให้สามารถขยายจำนวนพารามิเตอร์รวมไปถึงหลายหมื่นล้านตัวได้ โดยที่การคำนวณจริงในแต่ละโทเค็นใช้เพียงส่วนน้อยเท่านั้น เช่นในรุ่น Qwen4-35B-A3B ที่มีผู้เชี่ยวชาญย่อยถึง 256 ตัวต่อเลเยอร์ และคัดเลือกเพียง 8 ตัวต่อโทเค็นผ่านตัวกำหนดเส้นทาง (Router)

อย่างไรก็ตาม ปัญหาคอขวดหลักของการรันโมเดล MoE บนการ์ดจอระดับผู้บริโภคที่มีหน่วยความจำ VRAM จำกัดอยู่ที่ 4 ถึง 8 กิกะไบต์ ไม่ใช่พลังการประมวลผลเชิงคณิตศาสตร์ (FLOPs) แต่เป็นแบนด์วิดท์ของหน่วยความจำและบัส PCIe ในช่วงการสร้างคำทีละโทเค็น (Decode Phase) แนวคิด Zero-Requantize Row-Splicing ร่วมกับ Dynamic Gate-Skip Sparsity จึงนำไฟล์ควอนไทซ์คุณภาพสูงที่มีอยู่แล้วมาคัดแยกแถวนิวรอนร้อนที่ถือพลังงานส่วนใหญ่ไว้ที่ 4-bit และแถวนิวรอนเย็นไว้ที่ 1.5–2 bit โดยไม่ต้องควอนไทซ์ใหม่ แล้วข้ามการคำนวณนิวรอนเย็นที่ค่ากระตุ้นต่ำกว่าเกณฑ์ขณะรันจริง เพื่อลดปริมาณข้อมูลที่วิ่งข้าม PCIe และรักษาความแม่นยำของภาษาไทยและซอร์สโค้ดให้ใกล้เคียงโมเดล 4-bit เต็มรูปแบบ
""" * 8

REAL_PROMPTS = [
    (
        "thai_tech",
        "อธิบายสั้นๆ 4 ข้อเป็นภาษาไทยที่เข้าใจง่ายว่า ทำไมการรันโมเดล MoE ระดับ 35B บนการ์ดจอ 4GB VRAM ถึงติดคอขวดที่ PCIe และแนวคิดแยกนิวรอนร้อน (4-bit) กับนิวรอนเย็น (1-2 bit) + ข้ามนิวรอนที่ไม่ได้ใช้ ช่วยให้เร็วขึ้นได้อย่างไร",
    ),
    (
        "python_code",
        "Write a clean, bug-free Python class `LFRUExpertCache` with `access(expert_id: int) -> bool` and `evict_victim() -> int` using OrderedDict (LRU) + frequency tie-breaking among the oldest 8 items, plus a 5-line unit test.",
    ),
    (
        "math_logic",
        "A 40-layer MoE model activates 8 experts per token. Each expert has 3.15 million parameters. If 30% of neurons are stored at 4.5 bits/param, 70% at 1.6 bits/param, and runtime Gate-Skip drops 40% of the up+down projections (which are 2/3 of the expert), calculate: (1) stored MB per expert, (2) effective MB read per token across all 40 layers. Show clear step-by-step arithmetic.",
    ),
    (
        "en_reasoning",
        "In 4 concise bullet points, compare static 0-bit micro-expert pruning (like DartMoQP) versus dynamic per-token Gate-Skip activation sparsity layered on top of intra-expert mixed-precision quantization.",
    ),
]


class FastGGUFReader:
    def __init__(self, path: str, lib_path: str = "/root/libggml-base.so"):
        self.path = path
        self.lib = ctypes.CDLL(lib_path)
        self.lib.ggml_type_name.restype = ctypes.c_char_p
        self.lib.ggml_type_name.argtypes = [ctypes.c_int]
        self.lib.ggml_blck_size.restype = ctypes.c_int64
        self.lib.ggml_blck_size.argtypes = [ctypes.c_int]
        self.lib.ggml_type_size.restype = ctypes.c_size_t
        self.lib.ggml_type_size.argtypes = [ctypes.c_int]
        self.tensors = {}
        self._parse_header()

    def _parse_header(self):
        with open(self.path, "rb") as f:
            magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
            assert magic == b"GGUF"

            def read_str():
                return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")

            def skip_val(t):
                sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if t in sizes:
                    f.seek(sizes[t], 1)
                elif t == 8:
                    read_str()
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in sizes:
                        f.seek(sizes[et] * cnt, 1)
                    else:
                        for _ in range(cnt):
                            skip_val(et)

            align = 32
            for _ in range(n_kv):
                k = read_str()
                t = struct.unpack("<I", f.read(4))[0]
                if k == "general.alignment" and t == 4:
                    align = struct.unpack("<I", f.read(4))[0]
                else:
                    skip_val(t)

            entries = []
            for _ in range(n_tensors):
                name = read_str()
                ndim = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
                ttype, rel_off = struct.unpack("<IQ", f.read(12))
                entries.append((name, dims, ttype, rel_off))

            data_start = ((f.tell() + align - 1) // align) * align
            for name, dims, ttype, rel_off in entries:
                tname = self.lib.ggml_type_name(ttype).decode()
                bs = self.lib.ggml_blck_size(ttype)
                ts = self.lib.ggml_type_size(ttype)
                nelem = 1
                for d in dims:
                    nelem *= d
                nbytes = (nelem // bs) * ts
                bpw = ts * 8.0 / bs
                self.tensors[name] = (dims, ttype, data_start + rel_off, nbytes, bpw, tname)

    def dequantize_tensor(self, name: str):
        import numpy as np
        import torch

        dims, ttype, abs_off, nbytes, bpw, tname = self.tensors[name]
        with open(self.path, "rb") as f:
            f.seek(abs_off)
            raw = f.read(nbytes)
        shape = tuple(reversed(dims))
        nelem = 1
        for d in shape:
            nelem *= d
        if tname == "f32":
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)).to(torch.bfloat16)
        elif tname == "f16":
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy().reshape(shape)).to(torch.bfloat16)
        elif tname == "bf16":
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)
        fn = getattr(self.lib, f"dequantize_row_{tname}")
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        out = np.empty(nelem, dtype=np.float32)
        fn(raw, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nelem)
        return torch.from_numpy(out.reshape(shape)).to(torch.bfloat16)

    def moe_byte_stats(self, num_layers: int = 40):
        gb = ub = db = 0
        for l in range(num_layers):
            gb += self.tensors[f"blk.{l}.ffn_gate_exps.weight"][3]
            ub += self.tensors[f"blk.{l}.ffn_up_exps.weight"][3]
            db += self.tensors[f"blk.{l}.ffn_down_exps.weight"][3]
        tot = gb + ub + db
        tp = num_layers * 256 * 3 * 512 * 2048
        return {
            "gate_gb": round(gb / 1e9, 3),
            "up_gb": round(ub / 1e9, 3),
            "down_gb": round(db / 1e9, 3),
            "total_moe_gb": round(tot / 1e9, 3),
            "avg_bpw": round(tot * 8.0 / tp, 3),
            "gate_bpw": round(gb * 8.0 / (tp / 3.0), 3),
            "up_bpw": round(ub * 8.0 / (tp / 3.0), 3),
            "down_bpw": round(db * 8.0 / (tp / 3.0), 3),
        }


def run_triton_kernel_benchmark():
    """
    Real Triton GPU Decode Kernel Microbenchmark for Qwen4-35B-A3B exact expert shape:
      top_k = 8 experts active per token, d_model = 2048, d_ff = 512 (Hot=160 INT4, Cold=352 INT2)
    Compares wall-clock microseconds & effective DRAM bandwidth:
      1) Dense FP16 cuBLAS (8 experts SwiGLU)
      2) Dense Packed INT4 Triton GEMV (all 512 rows INT4)
      3) OURS: Triton Row-Spliced Hot-INT4 (160) + Cold-INT2 (352) + Dynamic Cold-Only Gate-Skip!
    """
    import torch
    import torch.nn.functional as F
    import triton
    import triton.language as tl

    device = "cuda:0"
    E = 8          # 8 active experts per token (Qwen4 top_k=8)
    D = 2048       # d_model
    N_HOT = 160    # 31.25% Hot INT4 rows
    N_COLD = 352   # 68.75% Cold INT2 rows
    N_ALL = 512    # d_ff
    G = 32         # group size

    # Triton GEMV for packed INT4 (2 values per uint8: low nibble, high nibble)
    # W_packed: [E, N, D//2] uint8, scales: [E, N, D//G] fp16, zeros: [E, N, D//G] fp16
    @triton.jit
    def gemv_int4_kernel(
        x_ptr, w_ptr, s_ptr, z_ptr, out_ptr,
        N: tl.constexpr, D: tl.constexpr, G: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        x_base = x_ptr + pid_e * D
        w_row = w_ptr + (pid_e * N + pid_n) * (D // 2)
        s_row = s_ptr + (pid_e * N + pid_n) * (D // G)
        z_row = z_ptr + (pid_e * N + pid_n) * (D // G)

        acc = 0.0
        for k0 in range(0, D, BLOCK_K):
            offs_byte = k0 // 2 + tl.arange(0, BLOCK_K // 2)
            packed = tl.load(w_row + offs_byte).to(tl.int32)
            lo = (packed & 0xF).to(tl.float32)
            hi = ((packed >> 4) & 0xF).to(tl.float32)

            offs_even = k0 + 2 * tl.arange(0, BLOCK_K // 2)
            offs_odd = offs_even + 1
            x_even = tl.load(x_base + offs_even).to(tl.float32)
            x_odd = tl.load(x_base + offs_odd).to(tl.float32)

            g_idx = offs_even // G
            sc = tl.load(s_row + g_idx).to(tl.float32)
            zp = tl.load(z_row + g_idx).to(tl.float32)

            acc += tl.sum((lo * sc + zp) * x_even + (hi * sc + zp) * x_odd)

        tl.store(out_ptr + pid_e * N + pid_n, acc.to(tl.float16))

    # Triton SPARSE GEMV for packed INT2 (4 values per uint8) with Gate-Skip Mask!
    # If mask[e, n] == 0: EARLY EXIT -> ZERO DRAM READS FOR THAT ROW!
    @triton.jit
    def sparse_gemv_int2_kernel(
        x_ptr, w_ptr, s_ptr, z_ptr, mask_ptr, g_ptr, out_ptr,
        N: tl.constexpr, D: tl.constexpr, G: tl.constexpr,
        BLOCK_K: tl.constexpr,
        APPLY_GATE_MUL: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        idx = pid_e * N + pid_n

        # Dynamic Gate-Skip check: skip ALL DRAM weight reads when inactive!
        active = tl.load(mask_ptr + idx)
        if active == 0:
            tl.store(out_ptr + idx, 0.0)
            return

        x_base = x_ptr + pid_e * D
        w_row = w_ptr + idx * (D // 4)
        s_row = s_ptr + idx * (D // G)
        z_row = z_ptr + idx * (D // G)

        acc = 0.0
        for k0 in range(0, D, BLOCK_K):
            offs_b = k0 // 4 + tl.arange(0, BLOCK_K // 4)
            p = tl.load(w_row + offs_b).to(tl.int32)
            q0 = (p & 0x3).to(tl.float32)
            q1 = ((p >> 2) & 0x3).to(tl.float32)
            q2 = ((p >> 4) & 0x3).to(tl.float32)
            q3 = ((p >> 6) & 0x3).to(tl.float32)

            base_k = k0 + 4 * tl.arange(0, BLOCK_K // 4)
            x0 = tl.load(x_base + base_k).to(tl.float32)
            x1 = tl.load(x_base + base_k + 1).to(tl.float32)
            x2 = tl.load(x_base + base_k + 2).to(tl.float32)
            x3 = tl.load(x_base + base_k + 3).to(tl.float32)

            g_idx = base_k // G
            sc = tl.load(s_row + g_idx).to(tl.float32)
            zp = tl.load(z_row + g_idx).to(tl.float32)

            acc += tl.sum(
                (q0 * sc + zp) * x0
                + (q1 * sc + zp) * x1
                + (q2 * sc + zp) * x2
                + (q3 * sc + zp) * x3
            )

        if APPLY_GATE_MUL:
            gv = tl.load(g_ptr + idx).to(tl.float32)
            acc = acc * gv
        tl.store(out_ptr + idx, acc.to(tl.float16))

    # Triton Sparse Down-Proj (column-major / transposed [E, N_ALL, D] packed INT4/INT2 or FP16 scatter-reduce)
    # Here we benchmark W_gate + W_up (2/3 of expert, where row-splicing applies bit-for-bit!)
    torch.manual_seed(0)
    x = torch.randn(E, D, device=device, dtype=torch.float16)

    # Create packed INT4 weights for Dense INT4 (512 rows) and Hot INT4 (160 rows)
    def make_int4(rows):
        w_q = torch.randint(0, 16, (E, rows, D), device=device, dtype=torch.int32)
        packed = (w_q[:, :, 0::2] | (w_q[:, :, 1::2] << 4)).to(torch.uint8).contiguous()
        sc = (torch.rand(E, rows, D // G, device=device, dtype=torch.float16) * 0.02 + 0.005).contiguous()
        zp = (torch.randn(E, rows, D // G, device=device, dtype=torch.float16) * 0.05).contiguous()
        w_fp16 = (w_q.float() * sc.float().repeat_interleave(G, dim=-1) + zp.float().repeat_interleave(G, dim=-1)).to(torch.float16)
        return packed, sc, zp, w_fp16

    def make_int2(rows):
        w_q = torch.randint(0, 4, (E, rows, D), device=device, dtype=torch.int32)
        packed = (
            w_q[:, :, 0::4]
            | (w_q[:, :, 1::4] << 2)
            | (w_q[:, :, 2::4] << 4)
            | (w_q[:, :, 3::4] << 6)
        ).to(torch.uint8).contiguous()
        sc = (torch.rand(E, rows, D // G, device=device, dtype=torch.float16) * 0.04 + 0.01).contiguous()
        zp = (torch.randn(E, rows, D // G, device=device, dtype=torch.float16) * 0.05).contiguous()
        w_fp16 = (w_q.float() * sc.float().repeat_interleave(G, dim=-1) + zp.float().repeat_interleave(G, dim=-1)).to(torch.float16)
        return packed, sc, zp, w_fp16

    # Dense FP16
    w_gate_fp16 = torch.randn(E, N_ALL, D, device=device, dtype=torch.float16) * 0.02
    w_up_fp16 = torch.randn(E, N_ALL, D, device=device, dtype=torch.float16) * 0.02

    # Dense INT4 (all 512 rows)
    wg4, sg4, zg4, wg4_ref = make_int4(N_ALL)
    wu4, su4, zu4, wu4_ref = make_int4(N_ALL)

    # Row-Spliced Hot-INT4 (160) + Cold-INT2 (352)
    wg_h, sg_h, zg_h, wg_h_ref = make_int4(N_HOT)
    wu_h, su_h, zu_h, wu_h_ref = make_int4(N_HOT)
    wg_c, sg_c, zg_c, wg_c_ref = make_int2(N_COLD)
    wu_c, su_c, zu_c, wu_c_ref = make_int2(N_COLD)

    out_g4 = torch.empty(E, N_ALL, device=device, dtype=torch.float16)
    out_u4 = torch.empty(E, N_ALL, device=device, dtype=torch.float16)
    out_gh = torch.empty(E, N_HOT, device=device, dtype=torch.float16)
    out_uh = torch.empty(E, N_HOT, device=device, dtype=torch.float16)
    out_gc = torch.empty(E, N_COLD, device=device, dtype=torch.float16)
    out_uc = torch.empty(E, N_COLD, device=device, dtype=torch.float16)
    ones_cold = torch.ones(E, N_COLD, device=device, dtype=torch.int8)

    # Verify numerical accuracy first!
    gemv_int4_kernel[(E, N_HOT)](x, wg_h, sg_h, zg_h, out_gh, N=N_HOT, D=D, G=G, BLOCK_K=256)
    sparse_gemv_int2_kernel[(E, N_COLD)](x, wg_c, sg_c, zg_c, ones_cold, out_gc, out_gc, N=N_COLD, D=D, G=G, BLOCK_K=256, APPLY_GATE_MUL=False)
    ref_gh = torch.bmm(wg_h_ref, x.unsqueeze(-1)).squeeze(-1)
    ref_gc = torch.bmm(wg_c_ref, x.unsqueeze(-1)).squeeze(-1)
    err_int4 = float((out_gh.float() - ref_gh.float()).abs().max().item())
    err_int2 = float((out_gc.float() - ref_gc.float()).abs().max().item())

    # Benchmark helper using CUDA Events
    def bench_us(fn, warmup=30, iters=150):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters):
            fn()
        en.record()
        torch.cuda.synchronize()
        return st.elapsed_time(en) * 1000.0 / iters  # microseconds

    # 1) Dense FP16 cuBLAS (gate + up SwiGLU for 8 experts)
    def run_dense_fp16():
        g = torch.bmm(w_gate_fp16, x.unsqueeze(-1)).squeeze(-1)
        u = torch.bmm(w_up_fp16, x.unsqueeze(-1)).squeeze(-1)
        return F.silu(g) * u

    # 2) Dense Packed INT4 Triton (gate + up for 8 experts)
    def run_dense_int4():
        gemv_int4_kernel[(E, N_ALL)](x, wg4, sg4, zg4, out_g4, N=N_ALL, D=D, G=G, BLOCK_K=256)
        gemv_int4_kernel[(E, N_ALL)](x, wu4, su4, zu4, out_u4, N=N_ALL, D=D, G=G, BLOCK_K=256)
        return F.silu(out_g4) * out_u4

    us_fp16 = bench_us(run_dense_fp16)
    us_int4 = bench_us(run_dense_int4)

    # 3) OURS: Row-Spliced Hot-INT4 (160) + Cold-INT2 (352) + Dynamic Cold-Only Gate-Skip at 0%, 50%, 65% cold skip!
    ours_bench = {}
    for cold_skip_pct in (0, 50, 65):
        # Construct realistic dynamic mask where (100 - cold_skip_pct)% of cold rows are active
        mask_c = (torch.rand(E, N_COLD, device=device) >= (cold_skip_pct / 100.0)).to(torch.int8).contiguous()

        def run_ours(mc=mask_c):
            gemv_int4_kernel[(E, N_HOT)](x, wg_h, sg_h, zg_h, out_gh, N=N_HOT, D=D, G=G, BLOCK_K=256)
            sparse_gemv_int2_kernel[(E, N_COLD)](x, wg_c, sg_c, zg_c, ones_cold, out_gc, out_gc, N=N_COLD, D=D, G=G, BLOCK_K=256, APPLY_GATE_MUL=False)
            g_h_act = F.silu(out_gh)
            g_c_act = F.silu(out_gc)
            gemv_int4_kernel[(E, N_HOT)](x, wu_h, su_h, zu_h, out_uh, N=N_HOT, D=D, G=G, BLOCK_K=256)
            sparse_gemv_int2_kernel[(E, N_COLD)](x, wu_c, su_c, zu_c, mc, g_c_act, out_uc, N=N_COLD, D=D, G=G, BLOCK_K=256, APPLY_GATE_MUL=True)
            return g_h_act * out_uh, out_uc

        us_o = bench_us(run_ours)
        ours_bench[f"cold_skip_{cold_skip_pct}pct"] = {
            "latency_us": round(us_o, 2),
            "speedup_vs_fp16": round(us_fp16 / us_o, 2),
            "speedup_vs_dense_int4": round(us_int4 / us_o, 2),
        }

    return {
        "shape": f"8 experts x (gate+up: d_model={D}, d_ff={N_ALL}, hot={N_HOT} INT4, cold={N_COLD} INT2)",
        "max_abs_err_int4": round(err_int4, 5),
        "max_abs_err_int2": round(err_int2, 5),
        "dense_fp16_cublas_us": round(us_fp16, 2),
        "dense_int4_triton_us": round(us_int4, 2),
        "ours_spliced_gateskip": ours_bench,
    }


@app.function(
    image=image,
    gpu="H200",
    cpu=16.0,
    memory=196608,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_assembled_prototype():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    t_start = time.time()
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    MODEL_ID = "Qwen/Qwen4-35B-A3B"

    print("=" * 88, flush=True)
    print(f"ASSEMBLED PROTOTYPE: ULTRA-LOW-BIT SPLICE + REAL TEXT GEN + TRITON KERNEL", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print("=" * 88, flush=True)

    # 1. Run Real Triton Decode Kernel Microbenchmark first (fast ~10s, proves real wall-clock speedup!)
    print("\n[1/5] Running Real Triton GPU Decode Kernel Microbenchmark (8 experts x 2048 -> 512)...", flush=True)
    triton_res = run_triton_kernel_benchmark()
    print(f"  Numerical Check: err_int4={triton_res['max_abs_err_int4']} | err_int2={triton_res['max_abs_err_int2']}", flush=True)
    print(
        f"  Dense FP16 cuBLAS: {triton_res['dense_fp16_cublas_us']:.1f} us | "
        f"Dense INT4 Triton: {triton_res['dense_int4_triton_us']:.1f} us",
        flush=True,
    )
    for k, v in triton_res["ours_spliced_gateskip"].items():
        print(
            f"  OURS ({k:15s}): {v['latency_us']:6.1f} us | "
            f"vs FP16={v['speedup_vs_fp16']:.2f}x | vs Dense INT4={v['speedup_vs_dense_int4']:.2f}x",
            flush=True,
        )

    # 2. Download UD-IQ1_S (all others already cached in /vol/gguf_cache!)
    print("\n[2/5] Loading Official GGUF files (adding UD-IQ1_S to cached Unsloth & GSQ-RCO)...", flush=True)
    gguf_specs = {
        "unsloth_iq1_s":   ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"),
        "unsloth_iq2_xxs": ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
        "unsloth_q4_k_m":  ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
        "ista_iq2_s":      ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"),
        "ista_q4_k_s":     ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"),
    }
    gguf_readers = {}
    for key, (repo, fn) in gguf_specs.items():
        tk = time.time()
        p = hf_hub_download(repo_id=repo, filename=fn, cache_dir="/vol/gguf_cache")
        r = FastGGUFReader(p)
        gguf_readers[key] = r
        st = r.moe_byte_stats(40)
        print(
            f"  {key:16s} | MoE={st['total_moe_gb']:5.2f} GB ({st['avg_bpw']:4.2f} bpw | "
            f"g={st['gate_bpw']:.2f}, u={st['up_bpw']:.2f}, d={st['down_bpw']:.2f}) [{time.time()-tk:.1f}s]",
            flush=True,
        )
    vol.commit()

    # 3. Load cached BF16 model + calibrate Hot/Cold map & Gate thresholds
    print("\n[3/5] Loading cached BF16 Qwen4-35B-A3B & calibrating Hot/Cold map...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer-compat")
    model = Qwen4MoeForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "136GiB", "cpu": "160GiB"},
    )
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    num_experts = model.config.num_experts
    d_ff = model.config.moe_intermediate_size
    print(f"  Loaded in {time.time() - t0:.1f}s", flush=True)

    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_val_text = "\n\n".join([x for x in wt_val["text"] if len(x.strip()) > 30])
    wt_test_text = "\n\n".join([x for x in wt_test["text"] if len(x.strip()) > 30])

    def make_chunks(text: str, seq_len: int, max_chunks: int):
        ids = tokenizer.encode(text, add_special_tokens=False)
        out = []
        for i in range(0, len(ids) - seq_len, seq_len):
            out.append(torch.tensor([ids[i : i + seq_len]], dtype=torch.long))
            if len(out) >= max_chunks:
                break
        return out

    SEQ_LEN = 512
    cal_chunks = make_chunks(wt_val_text, SEQ_LEN, 8) + make_chunks(CODE_CORPUS, SEQ_LEN, 2) + make_chunks(THAI_CORPUS, SEQ_LEN, 2)
    test_en = make_chunks(wt_test_text, SEQ_LEN, 6)
    test_code = make_chunks(CODE_CORPUS[len(CODE_CORPUS) // 2 :], SEQ_LEN, 2)
    test_thai = make_chunks(THAI_CORPUS[len(THAI_CORPUS) // 2 :], SEQ_LEN, 2)

    class Controller:
        def __init__(self):
            self.mode = "normal"
            self.neuron_energy = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.float32)
            self.gate_samples = [[] for _ in range(num_layers)]
            self.prune_cfg = None
            self.hot_mask = None
            self.actual_pruned = 0
            self.actual_total = 0

    ctrl = Controller()

    def make_experts_forward(layer_idx: int):
        def instrumented_forward(self, hidden_states, top_k_index, top_k_weights):
            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

            g_buf = []
            for e_t in expert_hit:
                e_idx = int(e_t[0].item())
                if e_idx == self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                x = hidden_states[token_idx]
                gate, up = F.linear(x, self.gate_up_proj[e_idx]).chunk(2, dim=-1)
                g_act = self.act_fn(gate)
                z = g_act * up

                if ctrl.mode == "calibrate":
                    ctrl.neuron_energy[layer_idx, e_idx] += z.detach().float().pow(2).sum(dim=0).cpu()
                    if len(g_buf) < 64:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "prune" and ctrl.prune_cfg is not None:
                    pc = ctrl.prune_cfg
                    tau = pc["taus"][layer_idx]
                    if pc["type"] == "gate_threshold":
                        keep = g_act.abs() >= tau
                        ctrl.actual_pruned += int((~keep).sum().item())
                        ctrl.actual_total += keep.numel()
                        z = z * keep.to(z.dtype)
                    elif pc["type"] == "cold_only_gate_threshold":
                        hm = ctrl.hot_mask[layer_idx, e_idx]
                        keep = hm.unsqueeze(0) | (g_act.abs() >= tau)
                        ctrl.actual_pruned += int((~keep).sum().item())
                        ctrl.actual_total += keep.numel()
                        z = z * keep.to(z.dtype)

                out_e = F.linear(z, self.down_proj[e_idx])
                out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))

            if ctrl.mode == "calibrate" and g_buf:
                ctrl.gate_samples[layer_idx].append(torch.cat(g_buf))
            return final_hidden_states

        return instrumented_forward

    for l_idx, layer in enumerate(layers):
        layer.mlp.experts.forward = types.MethodType(make_experts_forward(l_idx), layer.mlp.experts)

    # Calibrate
    t0 = time.time()
    ctrl.mode = "calibrate"
    with torch.no_grad():
        for ch in cal_chunks:
            _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    gate_taus = {
        s: [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), s).item()) for l in range(num_layers)]
        for s in (0.40, 0.45, 0.55, 0.62)
    }
    ctrl.gate_samples = [[] for _ in range(num_layers)]
    print(f"  Calibrated in {time.time() - t0:.1f}s", flush=True)

    def build_hot_mask(k_hot: int):
        mask = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.bool)
        top_idx = torch.topk(ctrl.neuron_energy, k=k_hot, dim=-1).indices
        mask.scatter_(2, top_idx, True)
        return mask

    @torch.no_grad()
    def eval_ppl_all():
        out = {}
        for dname, chunks in (("en", test_en), ("code", test_code), ("thai", test_thai)):
            tot_nll, tot_tok = 0.0, 0
            for ch in chunks:
                inp = ch.to("cuda:0")
                logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
                targets = inp[:, 1:].to(logits.device)
                tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item())
                tot_tok += targets.numel()
            out[dname] = round(math.exp(tot_nll / tot_tok), 4)
        return out

    @torch.no_grad()
    def generate_all_prompts(max_new_tokens: int = 180):
        outputs = {}
        eos_ids = [tokenizer.eos_token_id]
        for extra in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(extra)
            if isinstance(tid, int) and tid not in eos_ids and tid >= 0:
                eos_ids.append(tid)

        for pname, prompt_text in REAL_PROMPTS:
            formatted = f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n<think></think>\n"
            inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            gen_ids = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_ids,
                pad_token_id=eos_ids[0],
            )
            new_tokens = gen_ids[0, inp["input_ids"].shape[1] :]
            txt = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            outputs[pname] = txt
        return outputs

    @torch.no_grad()
    def load_gguf(reader: FastGGUFReader):
        def fn(l_idx):
            g = reader.dequantize_tensor(f"blk.{l_idx}.ffn_gate_exps.weight")
            u = reader.dequantize_tensor(f"blk.{l_idx}.ffn_up_exps.weight")
            d = reader.dequantize_tensor(f"blk.{l_idx}.ffn_down_exps.weight")
            return l_idx, torch.cat([g, u], dim=1), d
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l_idx, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l_idx].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to(ex.gate_up_proj.device))
                ex.down_proj.data.copy_(dn.to(ex.down_proj.device))

    @torch.no_grad()
    def load_spliced(hot_r: FastGGUFReader, cold_r: FastGGUFReader, down_r: FastGGUFReader, hot_mask_cpu: torch.Tensor):
        def fn(l_idx):
            g_h = hot_r.dequantize_tensor(f"blk.{l_idx}.ffn_gate_exps.weight")
            u_h = hot_r.dequantize_tensor(f"blk.{l_idx}.ffn_up_exps.weight")
            g_c = cold_r.dequantize_tensor(f"blk.{l_idx}.ffn_gate_exps.weight")
            u_c = cold_r.dequantize_tensor(f"blk.{l_idx}.ffn_up_exps.weight")
            d_c = down_r.dequantize_tensor(f"blk.{l_idx}.ffn_down_exps.weight")
            m = hot_mask_cpu[l_idx].unsqueeze(-1)
            return l_idx, torch.cat([torch.where(m, g_h, g_c), torch.where(m, u_h, u_c)], dim=1), d_c
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l_idx, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l_idx].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to(ex.gate_up_proj.device))
                ex.down_proj.data.copy_(dn.to(ex.down_proj.device))

    def calc_stats(hot_r, cold_r, down_r, hot_frac):
        hs = hot_r.moe_byte_stats(40)
        cs = cold_r.moe_byte_stats(40)
        ds = down_r.moe_byte_stats(40)
        g_gb = hot_frac * hs["gate_gb"] + (1.0 - hot_frac) * cs["gate_gb"]
        u_gb = hot_frac * hs["up_gb"] + (1.0 - hot_frac) * cs["up_gb"]
        d_gb = ds["down_gb"]
        tot = g_gb + u_gb + d_gb
        tp = 40 * 256 * 3 * 512 * 2048
        return {
            "total_moe_gb": round(tot, 3),
            "avg_bpw": round(tot * 1e9 * 8.0 / tp, 3),
            "gate_bpw": round(g_gb * 1e9 * 8.0 / (tp / 3.0), 3),
            "up_bpw": round(u_gb * 1e9 * 8.0 / (tp / 3.0), 3),
            "down_bpw": ds["down_bpw"],
            "hot_up_bpw": hs["up_bpw"],
        }

    # 4. Run All 7 Models (PPL + REAL GENERATED TEXT!)
    print("\n[4/5] Running PPL + REAL Text Generation across 7 Models (including Ultra-Light Sub-2b!)...", flush=True)
    eval_records = []

    def run_eval_and_gen(mid, name, stats, prune_cfg=None, hot_mask_gpu=None, hot_frac=0.0):
        t1 = time.time()
        ctrl.actual_pruned = 0
        ctrl.actual_total = 0
        if prune_cfg is None:
            ctrl.mode = "normal"
            ctrl.prune_cfg = None
            ctrl.hot_mask = None
        else:
            ctrl.mode = "prune"
            ctrl.prune_cfg = prune_cfg
            ctrl.hot_mask = hot_mask_gpu

        ppls = eval_ppl_all()
        sp = (ctrl.actual_pruned / ctrl.actual_total) if ctrl.actual_total > 0 else 0.0
        # Generate real text WITH the exact same active pruning / weights!
        gens = generate_all_prompts(max_new_tokens=180)
        ctrl.mode = "normal"
        ctrl.hot_mask = None

        if prune_cfg is not None and prune_cfg["type"] == "cold_only_gate_threshold":
            cold_sp = min(1.0, sp / max(1.0 - hot_frac, 1e-6))
            cold_up_part = stats["up_bpw"] - hot_frac * stats.get("hot_up_bpw", stats["up_bpw"])
            eff_up = (stats["gate_bpw"] + (stats["up_bpw"] - cold_up_part * cold_sp) + stats["down_bpw"]) / 3.0
            eff_ud = (stats["gate_bpw"] + (stats["up_bpw"] - cold_up_part * cold_sp) + stats["down_bpw"] * (1.0 - sp)) / 3.0
        else:
            eff_up = (stats["gate_bpw"] + stats["up_bpw"] * (1.0 - sp) + stats["down_bpw"]) / 3.0
            eff_ud = (stats["gate_bpw"] + stats["up_bpw"] * (1.0 - sp) + stats["down_bpw"] * (1.0 - sp)) / 3.0

        rec = {
            "id": mid,
            "name": name,
            "moe_gb": stats["total_moe_gb"],
            "stored_bpw": stats["avg_bpw"],
            "eff_bpw_up": round(eff_up, 3),
            "eff_bpw_ud": round(eff_ud, 3),
            "sparsity_pct": round(sp * 100.0, 1),
            "ppl": ppls,
            "generations": gens,
        }
        eval_records.append(rec)
        print(
            f"  [{mid}] {name:56s} | MoE={stats['total_moe_gb']:5.2f}GB ({stats['avg_bpw']:4.2f}b) "
            f"Eff(up/ud)={eff_up:4.2f}/{eff_ud:4.2f}b (sp={sp*100:4.1f}%) | "
            f"EN={ppls['en']:6.3f} Code={ppls['code']:5.3f} TH={ppls['thai']:6.3f} [{time.time()-t1:.1f}s]",
            flush=True,
        )
        # Print short Thai preview to log
        print(f"      Thai preview: {gens['thai_tech'].replace(chr(10), ' ')[:140]}", flush=True)

    # A0: BF16 Ground Truth
    run_eval_and_gen(
        "A0", "BF16 Ground Truth",
        {"total_moe_gb": 64.42, "avg_bpw": 16.0, "gate_bpw": 16.0, "up_bpw": 16.0, "down_bpw": 16.0},
    )

    # A1: Official Unsloth UD-IQ2_XXS + A6: Drop-in Gate-Skip 40%
    load_gguf(gguf_readers["unsloth_iq2_xxs"])
    st_iq2 = gguf_readers["unsloth_iq2_xxs"].moe_byte_stats(40)
    run_eval_and_gen("A1", "OFFICIAL Unsloth UD-IQ2_XXS (Your Local File)", st_iq2)
    run_eval_and_gen(
        "A6", "OURS Drop-In: UD-IQ2_XXS + Gate-Skip 40% (Zero Change)",
        st_iq2, {"type": "gate_threshold", "taus": gate_taus[0.40]},
    )

    # A2: Official Unsloth UD-IQ1_S (Ultra-small baseline!)
    load_gguf(gguf_readers["unsloth_iq1_s"])
    st_iq1 = gguf_readers["unsloth_iq1_s"].moe_byte_stats(40)
    run_eval_and_gen("A2", "OFFICIAL Unsloth UD-IQ1_S (Ultra-Small Baseline)", st_iq1)

    # A3: OURS Sweet Spot (G11): GSQ-RCO 31%Q4 + 69%IQ2_S + Cold-Only Skip
    mask31 = build_hot_mask(160)
    load_spliced(gguf_readers["ista_q4_k_s"], gguf_readers["ista_iq2_s"], gguf_readers["ista_iq2_s"], mask31)
    st_a3 = calc_stats(gguf_readers["ista_q4_k_s"], gguf_readers["ista_iq2_s"], gguf_readers["ista_iq2_s"], 160 / 512)
    run_eval_and_gen(
        "A3", "OURS Sweet Spot: GSQ-RCO 31%Q4+69%IQ2_S + Cold-Skip",
        st_a3, {"type": "cold_only_gate_threshold", "taus": gate_taus[0.45]},
        hot_mask_gpu=mask31.to("cuda:0"), hot_frac=160 / 512,
    )

    # A4: OURS ULTRA-LIGHT (< UD-IQ2_XXS!!): GSQ-RCO 25%Q4 + 75% Unsloth IQ1_S (down=IQ1_S) + Cold-Only Skip!
    mask25 = build_hot_mask(128)
    load_spliced(gguf_readers["ista_q4_k_s"], gguf_readers["unsloth_iq1_s"], gguf_readers["unsloth_iq1_s"], mask25)
    st_a4 = calc_stats(gguf_readers["ista_q4_k_s"], gguf_readers["unsloth_iq1_s"], gguf_readers["unsloth_iq1_s"], 128 / 512)
    run_eval_and_gen(
        "A4", "OURS Ultra-Light: 25% GSQ-Q4 + 75% IQ1_S + Cold-Skip",
        st_a4, {"type": "cold_only_gate_threshold", "taus": gate_taus[0.45]},
        hot_mask_gpu=mask25.to("cuda:0"), hot_frac=128 / 512,
    )

    # A5: OURS EXTREME SUB-1.5b READ: 20% GSQ-Q4 + 80% IQ1_S + Aggressive Cold-Skip (~48% overall sp!)
    mask20 = build_hot_mask(102)
    load_spliced(gguf_readers["ista_q4_k_s"], gguf_readers["unsloth_iq1_s"], gguf_readers["unsloth_iq1_s"], mask20)
    st_a5 = calc_stats(gguf_readers["ista_q4_k_s"], gguf_readers["unsloth_iq1_s"], gguf_readers["unsloth_iq1_s"], 102 / 512)
    run_eval_and_gen(
        "A5", "OURS Extreme Sub-1.5b: 20% GSQ-Q4 + 80% IQ1_S + Aggr-Skip",
        st_a5, {"type": "cold_only_gate_threshold", "taus": gate_taus[0.55]},
        hot_mask_gpu=mask20.to("cuda:0"), hot_frac=102 / 512,
    )

    # 5. Save everything
    final = {
        "meta": {
            "model_id": MODEL_ID,
            "gpu": torch.cuda.get_device_name(0),
            "total_runtime_sec": round(time.time() - t_start, 1),
        },
        "triton_kernel_benchmark": triton_res,
        "models": eval_records,
    }
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/qwen4_assembled_prototype.json", "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    vol.commit()

    print("\n" + "=" * 88, flush=True)
    print(f"ASSEMBLED PROTOTYPE COMPLETE in {time.time() - t_start:.1f}s!", flush=True)
    print("=" * 88, flush=True)
    return final


@app.local_entrypoint()
def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
    res = run_assembled_prototype.remote()
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_assembled_prototype.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nSaved local results to: {out_path}")
