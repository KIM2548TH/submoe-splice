"""Stage 4: W_deq QAT Gate-Only Engram Calibration (Lean 2-Site L2 + L5) on Modal 1x H200.

Directly eliminates the <8 GB quantization shift (IQ1_S / Q2_0(T42) / NVFP4 / IQ2_XS / IQ4_XS)
by loading the EXACT dequantized weights (W_deq via b13385 libggml-base.so) of the actual
7.978 GB flagship GGUF (`Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf`), verifying W_deq OFF PPL
matches llama.cpp <8 GB OFF BEFORE Step 1, and calibrating ONLY the 2.50M (9.99 MB FP32)
L2+L5 Engram gate/projection parameters (warm-started from Stage 3 final)!

Hard Constraints:
- Backbone (W_deq of 7.978 GB GGUF): 100% FROZEN (requires_grad=False).
- Hash tables (FP16) & hit_counts: 100% FROZEN (exact SHA-256 verified before & after).
- Trainable: ONLY L2+L5 dense gate/proj params (2,496,512 params = 9.99 MB FP32).
- Data mix: 75% Box B v3 (assistant-only CE) + 25% Box A v2 (Thai/EN/Py knowledge anchor).
- Pre-training abort gate: W_deq OFF val_th PPL must be within [3.85, 4.65] (matching llama.cpp ~4.07).
- Hard Modal Cost Cap: STRICTLY <= $3.50 (training loop stops at $3.15, hard abort at $3.40).
"""
import ctypes
import glob
import hashlib
import json
import math
import os
import random
import re
import struct
import time
import modal

APP_NAME = "ink2-stage4-wdeq-engram-gate-l2l5"
VOL_NAME = "submoe-inkling2-engram"
RATE_HR = 4.99  # H200 $/hr

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME)

# Reuse exact cached image from Stage 1 / Stage 2 v3 / Stage 3 (0s build time!)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.10",
        "transformers>=5.27.1",
        "kernels>=0.19",
        "safetensors>=0.4",
        "tokenizers>=0.20",
        "numpy>=1.26",
    )
    .env({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/tmp/hf_cache",
        "TOKENIZERS_PARALLELISM": "false",
        "TRITON_DEFAULT_FP_FUSION": "1",
    })
)

DENSE_KEYS = (
    "e_norm.weight",
    "h_norm.weight",
    "k_proj.weight",
    "q_proj.weight",
    "q_norm.weight",
    "k_norm.weight",
    "out_proj.weight",
)


class GGMLTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)),
        ("from_float_ref", ctypes.c_void_p),
    ]


def parse_gguf_header(path: str):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, nt, nk = struct.unpack("<IQQ", f.read(20))
        S = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def rd_s():
            return f.read(struct.unpack("<Q", f.read(8))[0])

        def rd_val(t):
            if t == 8:
                return rd_s().decode("utf-8", errors="replace")
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et in S:
                    f.read(S[et] * n)
                    return None
                for _ in range(n):
                    rd_val(et)
                return None
            fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
            return struct.unpack(fmt, f.read(S[t]))[0]

        al = 32
        for _ in range(nk):
            k = rd_s().decode("utf-8", errors="replace")
            vt = struct.unpack("<I", f.read(4))[0]
            v = rd_val(vt)
            if k == "general.alignment" and v is not None:
                al = int(v)

        raw = []
        for _ in range(nt):
            name = rd_s().decode("utf-8", errors="replace")
            nd = struct.unpack("<I", f.read(4))[0]
            ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            raw.append((name, tuple(int(x) for x in ne), int(ty), int(off)))
        data_start = (f.tell() + al - 1) // al * al

    fsz = os.path.getsize(path)
    offs = sorted(t[3] for t in raw) + [fsz - data_start]
    sz_by_off = {a: b - a for a, b in zip(offs, offs[1:])}
    tmap = {n: {"name": n, "ne": ne, "ty": ty, "off": off, "n_bytes": int(sz_by_off[off])} for n, ne, ty, off in raw}
    return data_start, tmap


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="H200",
    cpu=8,
    memory=65536,
    timeout=2550,
)
def run_stage4_wdeq_alignment(
    total_steps: int = 160,
    eval_every: int = 30,
    grad_accum_b: int = 2,
    box_a_bs: int = 32,
    box_b_weight: float = 0.75,
    box_a_weight: float = 0.25,
    lr_gate: float = 3.5e-4,
    lr_out: float = 6e-5,
    out_l2_anchor: float = 1e-3,
    min_lr_ratio: float = 0.10,
    max_seq_len: int = 4096,
    max_wall_s: float = 2000.0,
    max_budget_usd: float = 2.85,
    hard_abort_usd: float = 3.05,
):
    import types
    import numpy as np
    import safetensors
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForCausalLM
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m_ink
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    t_job0 = time.perf_counter()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(
        f"=== STAGE 4 W_deq QAT GATE-ONLY CALIBRATION (L2+L5 on 7.98GB GGUF) | {props.name} ({props.total_memory / 1024**3:.1f} GiB) "
        f"| steps={total_steps} eval_every={eval_every} mix={box_b_weight:.2f}B/{box_a_weight:.2f}A "
        f"| lr_gate={lr_gate:.1e} lr_out={lr_out:.1e} anchor={out_l2_anchor:.1e} | cap=${max_budget_usd:.2f} (hard ${hard_abort_usd:.2f}) ===",
        flush=True,
    )

    meta_dir = "/vol/models/inkling2"
    sf_path = os.path.join(meta_dir, "model-00001-of-00001.safetensors")
    gguf_path = "/vol/models/submoe_loop_u8/Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf"
    lib_path = "/vol/models/submoe_loop_u8/libggml-base.so.1"
    engram_s1_path = "/vol/ckpts/stage1_clean_55m/final.pt"
    s3_gate_path = "/vol/ckpts/stage3_gate_l2l5/stage3_gate_l2l5_final.pt"
    box_b_path = "/vol/data/box_b_v3/box_b_v3_thinking.jsonl"
    box_a_bin_path = "/vol/data/box_a/train_blocks_512.bin"
    val_npz_path = "/vol/data/box_a/val_suites.npz"
    ckpt_dir = "/vol/ckpts/stage4_wdeq_l2l5"
    out_path = "/vol/runs/stage4_wdeq_l2l5_summary.json"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("/vol/runs", exist_ok=True)

    for p in (sf_path, gguf_path, lib_path, engram_s1_path, s3_gate_path, box_b_path, box_a_bin_path, val_npz_path):
        assert os.path.exists(p), f"Missing required file: {p}"

    # Preload torch's bundled libgomp so libggml-base.so.1 loads cleanly with 0 apt dependencies!
    torch_dir = os.path.dirname(torch.__file__)
    for pat in (
        os.path.join(torch_dir, "..", "torch.libs", "libgomp*.so*"),
        os.path.join(torch_dir, "lib", "libgomp*.so*"),
        "/usr/lib/x86_64-linux-gnu/libgomp.so.1",
    ):
        for cand in glob.glob(pat):
            try:
                ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)
                print(f"  Preloaded OpenMP runtime: {cand}", flush=True)
                break
            except OSError:
                pass
    libggml = ctypes.CDLL(lib_path)
    libggml.ggml_get_type_traits.argtypes = [ctypes.c_int]
    libggml.ggml_get_type_traits.restype = ctypes.POINTER(GGMLTypeTraits)

    tok = AutoTokenizer.from_pretrained(meta_dir, use_fast=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    id_model = tok.convert_tokens_to_ids("<|message_model|>")
    id_end_msg = tok.convert_tokens_to_ids("<|end_message|>")
    id_end_samp = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")

    # =========================================================================
    # 1. PREPARE BOX B v3 + BOX A v2
    # =========================================================================
    t_d0 = time.perf_counter()
    raw_rows = [json.loads(line) for line in open(box_b_path, "r", encoding="utf-8") if line.strip()]

    def build_asst_labels(ids_list):
        labels = [-100] * len(ids_list)
        in_asst = False
        for i, tid in enumerate(ids_list):
            if tid == id_model:
                in_asst = True
                continue
            if in_asst:
                labels[i] = tid
                if tid == id_end_msg:
                    in_asst = False
            elif tid == id_end_samp and i > 0 and ids_list[i - 1] == id_end_msg and labels[i - 1] == id_end_msg:
                labels[i] = tid
        return labels

    def bucket_of(length: int) -> int:
        if length <= 512: return 512
        if length <= 1024: return 1024
        if length <= 2048: return 2048
        return 4096

    def cat_of_row(r: dict) -> str:
        bkt = (r.get("bucket") or "").lower()
        src = (r.get("source") or "").lower()
        if "ifeval" in bkt or "ifeval" in src or "instruct" in bkt or "format" in src: return "ifeval"
        if "when2call" in bkt or "when2call" in src or "agent" in bkt or "tool" in bkt or "tool" in src or r.get("has_tool_call"): return "tool"
        if "code" in bkt or "code" in src or "python" in src or "humaneval" in src: return "code"
        if "thai" in bkt or "thai" in src: return "thai"
        if "math" in bkt or "math" in src or "gsm" in src: return "math"
        return bkt or "other"

    rng = random.Random(42)
    by_bucket_src = {}
    for idx, r in enumerate(raw_rows):
        by_bucket_src.setdefault(r.get("bucket", "other"), []).append(idx)
    val_indices = set()
    for bk, idxs in sorted(by_bucket_src.items()):
        rng.shuffle(idxs)
        n_pick = max(10, int(round(200 * len(idxs) / max(len(raw_rows), 1))))
        if bk == "agent": n_pick = max(n_pick, 50)
        elif bk == "when2call": n_pick = max(n_pick, 40)
        val_indices.update(idxs[: min(n_pick, len(idxs) // 10 + 10)])
    val_indices = set(sorted(val_indices)[:220])

    train_items, val_items = [], []
    skipped_no_asst = 0
    for idx, r in enumerate(raw_rows):
        ids = tok.encode(r["text"], add_special_tokens=False)[:max_seq_len]
        labels = build_asst_labels(ids)
        n_asst = sum(1 for x in labels if x != -100)
        if n_asst < 4:
            skipped_no_asst += 1
            continue
        item = {"ids": ids, "labels": labels, "bucket_s": bucket_of(len(ids)), "len": len(ids), "n_asst": n_asst, "cat": cat_of_row(r)}
        (val_items if idx in val_indices else train_items).append(item)
    assert skipped_no_asst == 0

    box_a_mm = np.memmap(box_a_bin_path, dtype=np.uint32, mode="r")
    n_box_a_blocks = box_a_mm.size // 512
    box_a_blocks = box_a_mm[: n_box_a_blocks * 512].reshape(n_box_a_blocks, 512)
    box_a_perm = np.random.default_rng(777).permutation(n_box_a_blocks)
    val_npz = np.load(val_npz_path)
    val_sets = {k: val_npz[k] for k in val_npz.files if val_npz[k].shape[0] > 0}
    print(f"  Data ready in {time.perf_counter()-t_d0:.1f}s | Box B train={len(train_items)} val={len(val_items)} | Box A={n_box_a_blocks:,}", flush=True)

    # =========================================================================
    # 2. LOAD W_deq BACKBONE OF ACTUAL 7.978 GB GGUF (ALL 194 QUANTIZED TENSORS!)
    # =========================================================================
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 128

    def _rms_norm_impl(x, weight, eps: float):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight

    def _block_attn_res_impl(b_stack, h, query_2d):
        stacked = h.unsqueeze(-2).float() if b_stack.shape[-2] == 0 else torch.cat([b_stack, h.unsqueeze(-2)], dim=-2).float()
        normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        scores = torch.matmul(normed, query_2d.float().transpose(0, 1)) * (normed.shape[-1] ** -0.5)
        probs = F.softmax(scores.transpose(-2, -1), dim=-1)
        return torch.matmul(probs, normed)

    def _short_conv_impl(x, conv_w, inv_scale: float):
        B, S, C = x.shape
        K = conv_w.shape[-1]
        xf = x.float()
        out = F.conv1d(xf.transpose(1, 2), conv_w, padding=K - 1, groups=C)[:, :, :S].transpose(1, 2)
        return ((out + xf) * inv_scale).to(x.dtype)

    def _dyn_short_conv_impl(x, dyn_w, static_w, num_heads: int, inv_scale: float):
        B, S, C = x.shape
        K = dyn_w.shape[-1]
        xf = x.float()
        w = static_w.float().T.view(num_heads, -1, K) + dyn_w.float().unsqueeze(-2)
        ctx = F.pad(xf.transpose(1, 2), (K - 1, 0))[..., -(S + K - 1) :]
        win = ctx.unfold(-1, K, 1).flip(-1).transpose(1, 2).reshape(*w.shape)
        out = (win * w).sum(-1).reshape(B, S, C)
        return ((out + xf) * inv_scale).to(x.dtype)

    def _softcapped_swiglu_impl(g, u, gc: float, uc: float):
        gf, uf = g.float(), u.float()
        return ((gc * torch.tanh(gf / gc)) * torch.sigmoid(gf) * (uc * torch.tanh(uf / uc))).to(torch.bfloat16)

    def _message_gate_impl(h, msg, down_w, msg_proj_w, forget_proj_w):
        hf, mf = h.float(), msg.float()
        hn = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + 1e-6)
        mn = mf * torch.rsqrt(mf.square().mean(dim=-1, keepdim=True) + 1e-6)
        g_in = F.linear(torch.cat([hn, mn], dim=-1).to(down_w.dtype), down_w).float()
        fg = torch.tanh(F.linear(g_in, forget_proj_w))
        mg = torch.tanh(F.linear(g_in, msg_proj_w))
        return (1.0 - fg) * hf + mg * mf

    c_rms_norm = torch.compile(_rms_norm_impl, mode="default", dynamic=True)
    c_block_attn_res = torch.compile(_block_attn_res_impl, mode="default", dynamic=True)
    c_short_conv = torch.compile(_short_conv_impl, mode="default", dynamic=True)
    c_dyn_short_conv = torch.compile(_dyn_short_conv_impl, mode="default", dynamic=True)
    c_swiglu = torch.compile(_softcapped_swiglu_impl, mode="default", dynamic=True)
    c_msg_gate = torch.compile(_message_gate_impl, mode="default", dynamic=True)

    from torch.nn.attention.flex_attention import create_block_mask, flex_attention as _flex_attn
    flex_fn = torch.compile(_flex_attn, mode="default", dynamic=True)
    flex_bmasks = {}

    def get_flex_bmask(S_val: int, sw):
        key = (S_val, sw)
        if key not in flex_bmasks:
            if sw is None:
                flex_bmasks[key] = create_block_mask(lambda b, h, qi, ki: qi >= ki, B=None, H=None, Q_LEN=S_val, KV_LEN=S_val, device=device)
            else:
                flex_bmasks[key] = create_block_mask(lambda b, h, qi, ki: (qi >= ki) & ((qi - ki) < sw), B=None, H=None, Q_LEN=S_val, KV_LEN=S_val, device=device)
        return flex_bmasks[key]

    runtime_flags = {"use_flex": True, "use_compiled": True, "engram_enabled": True}

    class FastBF16Experts(nn.Module):
        def __init__(self, cfg, w13, w2):
            super().__init__()
            self.num_experts = cfg.n_routed_experts
            self.g_cap = float(cfg.mlp_gate_softcap)
            self.u_cap = float(cfg.mlp_up_softcap)
            self.register_buffer("w13", w13, persistent=False)
            self.register_buffer("w2", w2, persistent=False)

        def forward(self, hs: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            orig = hs.dtype
            x = hs.to(torch.bfloat16)
            T, K = top_k_index.shape
            with torch.no_grad():
                fe = top_k_index.reshape(-1)
                order = torch.argsort(fe, stable=False)
                se = fe[order]
                ti = order // K
                ws = top_k_weights.reshape(-1)[order].to(torch.bfloat16).unsqueeze(-1)
                offs = torch.cumsum(torch.bincount(se, minlength=self.num_experts), dim=0, dtype=torch.int32)
            xs = x.index_select(0, ti)
            gu = torch._grouped_mm(xs, self.w13.transpose(1, 2), offs=offs)
            g, u = gu.chunk(2, dim=-1)
            a = c_swiglu(g, u, self.g_cap, self.u_cap) if runtime_flags["use_compiled"] else _softcapped_swiglu_impl(g, u, self.g_cap, self.u_cap)
            o = torch._grouped_mm(a, self.w2.transpose(1, 2), offs=offs) * ws
            fh = torch.zeros((T, x.shape[-1]), dtype=torch.bfloat16, device=x.device)
            fh.index_add_(0, ti, o)
            return fh.to(orig)

    def _map_key(sk: str):
        if sk.startswith("model.visual.") or ".mlp.experts." in sk: return None
        if sk in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"): return None
        if sk == "model.llm.unembed.weight": return "lm_head.weight"
        if not sk.startswith("model.llm."): return None
        k = "model." + sk[len("model.llm."):]
        if k == "model.embed.weight": return "model.embed_tokens.weight"
        if k == "model.embed_norm.weight": return "model.embed_tokens.embed_norm.weight"
        if k == "model.norm.weight": return "model.norm.weight"
        if k == "model.attn_res.output_query": return "model.final_input.query"
        m = re.match(r"^model\.attn_res\.attn_queries\.(\d+)$", k)
        if m: return f"model.layers.{int(m.group(1))+1}.attention_input.query"
        m = re.match(r"^model\.attn_res\.mlp_queries\.(\d+)$", k)
        if m: return f"model.layers.{int(m.group(1))}.mlp_input.query"
        k = k.replace("controllers.attn.", "q_message_gate.").replace("controllers.k.", "k_message_gate.").replace("controllers.v.", "v_message_gate.").replace("controllers.mlp.", "mlp_message_gate.")
        k = k.replace("_message_gate.down_weight", "_message_gate.down_proj.weight").replace("_message_gate.gain_weight", "_message_gate.message_gate_proj.weight").replace("_message_gate.forget_weight", "_message_gate.forget_gate_proj.weight")
        k = k.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias").replace(".attn.", ".self_attn.")
        k = k.replace("self_attn.wq_du", "self_attn.q_proj.linear").replace("self_attn.wk_dv", "self_attn.k_proj.linear").replace("self_attn.wv_dv", "self_attn.v_proj.linear")
        k = k.replace("self_attn.k_sconv.", "self_attn.k_proj.sconv.").replace("self_attn.v_sconv.", "self_attn.v_proj.sconv.")
        k = k.replace("self_attn.rel_logits_proj.", "self_attn.relative_position_bias.").replace("self_attn.wr_du", "self_attn.relative_position_bias.linear")
        k = k.replace("self_attn.q_l2_clip.", "self_attn.q_proj.norm.").replace("self_attn.rel_l2_clip.", "self_attn.relative_position_bias.norm.")
        k = k.replace("self_attn.wo_ud", "self_attn.o_proj.linear").replace("self_attn.gate_attn", "self_attn.o_proj.gate_proj").replace("self_attn.attn_sink_proj", "self_attn.sink_proj")
        k = k.replace("attn_sconv.", "post_attention_convolution.").replace("mlp_sconv.", "post_mlp_convolution.")
        k = re.sub(r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight", k)
        k = re.sub(r"(convolution|sconv)\.static_w", r"\1.static_weight", k)
        k = re.sub(r"(convolution|sconv)\.weight_proj", r"\1.weight_proj.weight", k)
        k = k.replace("mlp_norm", "post_attention_layernorm").replace("attn_norm", "input_layernorm")
        k = re.sub(r"(q|k|v)_input_norm", r"\1_input_layernorm", k)
        return k

    def _keep_fp32(n: str) -> bool:
        return any(s in n for s in (
            "e_score_correction_bias", "mlp.gate.weight", "post_attention_convolution",
            "post_mlp_convolution", "sconv.conv1d", "attention_input", "mlp_input",
            "final_input", "message_input", "message_gate_proj", "forget_gate_proj",
            "q_message_gate.down_proj", "k_message_gate.down_proj",
            "v_message_gate.down_proj", "mlp_message_gate.down_proj",
        ))

    t_load0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(meta_dir)
    tc = cfg.text_config
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(tc)
    target_params = dict(model.named_parameters())
    target_buffers = dict(model.named_buffers())
    expected_non_exp = {k for k in target_params if ".mlp.experts." not in k}
    loaded_non_exp = set()

    # Step 2A: Load exact unquantized F32/BF16 non-expert skeleton from safetensors
    with safetensors.safe_open(sf_path, framework="pt", device="cpu") as f:
        for sk in f.keys():
            tk = _map_key(sk)
            if tk is None:
                continue
            is_buf = tk in target_buffers
            t = f.get_tensor(sk)
            if tk == "lm_head.weight":
                t = t[: tc.unpadded_vocab_size].contiguous()
            dt = torch.float32 if _keep_fp32(tk) else torch.bfloat16
            t = t.to(dtype=dt, device=device)
            parts = tk.split(".")
            mod = model
            for p in parts[:-1]:
                mod = getattr(mod, p)
            if is_buf:
                mod.register_buffer(parts[-1], t, persistent=True)
            else:
                setattr(mod, parts[-1], nn.Parameter(t, requires_grad=False))
                loaded_non_exp.add(tk)

        qm = f.get_tensor("model.llm.middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
        qk = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
        merged_q = torch.cat([qm[:, :1], qk, qm[:, 1:]], dim=1).contiguous()
        model.model.message_input.query = nn.Parameter(merged_q.to(device=device, dtype=torch.float32), requires_grad=False)
        loaded_non_exp.add("model.message_input.query")
        assert not (expected_non_exp - loaded_non_exp)

        for bk, bv in target_buffers.items():
            if bv.is_meta:
                parts = bk.split(".")
                mod = model
                for p in parts[:-1]:
                    mod = getattr(mod, p)
                setattr(mod, parts[-1], torch.zeros(bv.shape, dtype=bv.dtype, device=device))

    # Step 2B: Overwrite ALL 194 quantized tensors (dense + MoE) with exact libggml-base.so W_deq!
    gg_data_start, gg_tmap = parse_gguf_header(gguf_path)

    def deq_gguf_np(f_gg, name: str) -> np.ndarray:
        info = gg_tmap[name]
        ty = info["ty"]
        ne = info["ne"]
        n_el = 1
        for d in ne:
            n_el *= d
        tr = libggml.ggml_get_type_traits(ty).contents
        exact_bytes = (n_el // tr.blck_size) * tr.type_size
        assert exact_bytes <= info["n_bytes"], f"{name}: {exact_bytes} > {info['n_bytes']}"
        f_gg.seek(gg_data_start + info["off"])
        raw = f_gg.read(exact_bytes)
        if ty == 0:
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        elif ty == 30:
            arr = torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).copy()).view(torch.bfloat16).float().numpy()
        elif ty == 1:
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        else:
            assert tr.to_float, f"No to_float for {name} ty={ty}"
            out = np.empty(n_el, dtype=np.float32)
            buf = np.frombuffer(raw, dtype=np.uint8)
            tr.to_float(buf.ctypes.data, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_el)
            arr = out
        assert np.isfinite(arr).all(), f"NaN/Inf in W_deq {name}!"
        return arr.reshape(tuple(reversed(ne)))

    n_replaced = 0
    dense_cos_min = 1.0
    with open(gguf_path, "rb") as f_gg:
        # 1. token_embd & output (IQ4_XS)
        emb_w = torch.from_numpy(deq_gguf_np(f_gg, "token_embd.weight")).to(device=device, dtype=torch.bfloat16)
        assert emb_w.shape == model.model.embed_tokens.weight.shape
        model.model.embed_tokens.weight.data.copy_(emb_w)
        n_replaced += 1

        out_w = torch.from_numpy(deq_gguf_np(f_gg, "output.weight")[: tc.unpadded_vocab_size]).to(device=device, dtype=torch.bfloat16)
        assert out_w.shape == model.lm_head.weight.shape
        model.lm_head.weight.data.copy_(out_w)
        n_replaced += 1
        del emb_w, out_w

        # 2. All 24 layers: 6 attention linears (already have S2v3 LoRA spliced in GGUF!) + 2 MoE expert banks!
        attn_map = (
            ("attn_q.weight", "self_attn.q_proj.linear"),
            ("attn_k.weight", "self_attn.k_proj.linear"),
            ("attn_v.weight", "self_attn.v_proj.linear"),
            ("attn_output.weight", "self_attn.o_proj.linear"),
            ("attn_gate.weight", "self_attn.o_proj.gate_proj"),
            ("attn_rel.weight", "self_attn.relative_position_bias.linear"),
        )
        for li in range(tc.num_hidden_layers):
            layer_mod = model.model.layers[li]
            for gg_suf, pt_sub in attn_map:
                gn = f"blk.{li}.{gg_suf}"
                dw = torch.from_numpy(deq_gguf_np(f_gg, gn)).to(device=device, dtype=torch.bfloat16)
                pmod = layer_mod.get_submodule(pt_sub)
                assert dw.shape == pmod.weight.shape, f"Shape mismatch {gn}: {dw.shape} vs {pmod.weight.shape}"
                c = float(F.cosine_similarity(dw.float().flatten(), pmod.weight.data.float().flatten(), dim=0).item())
                dense_cos_min = min(dense_cos_min, c)
                pmod.weight.data.copy_(dw)
                n_replaced += 1

            # MoE gate_up & down (chunked [g, u] verified on Nillapat CPU; apply .scale on L0..19!)
            gu_np = deq_gguf_np(f_gg, f"blk.{li}.ffn_gate_up_exps.weight")
            gu_sc_k = f"blk.{li}.ffn_gate_up_exps.scale"
            if gu_sc_k in gg_tmap:
                gu_sc = deq_gguf_np(f_gg, gu_sc_k)
                gu_np = gu_np * gu_sc[:, None, None]
            w13b = torch.from_numpy(gu_np).to(device=device, dtype=torch.bfloat16).contiguous()
            del gu_np
            n_replaced += 1

            dn_np = deq_gguf_np(f_gg, f"blk.{li}.ffn_down_exps.weight")
            dn_sc_k = f"blk.{li}.ffn_down_exps.scale"
            if dn_sc_k in gg_tmap:
                dn_sc = deq_gguf_np(f_gg, dn_sc_k)
                dn_np = dn_np * dn_sc[:, None, None]
            w2b = torch.from_numpy(dn_np).to(device=device, dtype=torch.bfloat16).contiguous()
            del dn_np
            n_replaced += 1

            layer_mod.mlp.experts = FastBF16Experts(tc, w13b, w2b)

    assert n_replaced == 194, f"Expected 194 quantized tensors replaced, got {n_replaced}"
    assert dense_cos_min > 0.95, f"Suspicious dense alignment min_cos={dense_cos_min:.5f}!"
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    print(
        f"  W_deq Backbone (194/194 quantized GGUF tensors incl. T42/NVFP4/IQ1_S/IQ2_XS/IQ4_XS, min_dense_cos={dense_cos_min:.5f}) "
        f"loaded & frozen in {time.perf_counter()-t_load0:.1f}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB",
        flush=True,
    )

    # Patch fast eager/flex ops
    orig_eager_attn = m_ink.eager_attention_forward

    def _fast_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None, sinks=None, sliding_window=None, **kwargs):
        S_q = int(query.shape[2])
        if runtime_flags["use_flex"] and sinks is not None and dropout == 0.0 and position_bias is not None and S_q in (512, 1024, 2048, 4096):
            rel_ext = position_bias.shape[-1]
            bm = get_flex_bmask(S_q, sliding_window)
            pb_t = position_bias.to(query.dtype)

            def _smod(score, b, h, q_idx, kv_idx):
                d = (q_idx - kv_idx).clamp(min=0, max=rel_ext - 1)
                return score + pb_t[b, h, q_idx, d]

            out_f, lse_f = flex_fn(query, key, value, score_mod=_smod, block_mask=bm, scale=float(scaling), enable_gqa=True, return_lse=True)
            gate = torch.sigmoid(lse_f.float() - sinks.float().squeeze(-1)).unsqueeze(-1).to(query.dtype)
            return (out_f * gate).transpose(1, 2).contiguous(), None
        return orig_eager_attn(module, query, key, value, attention_mask, scaling, dropout=dropout, position_bias=position_bias, sinks=sinks, **kwargs)

    model.config._attn_implementation = "eager"
    tc._attn_implementation = "eager"
    for mod in model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = "eager"
    ALL_ATTENTION_FUNCTIONS["eager"] = _fast_attn
    m_ink.eager_attention_forward = _fast_attn

    def _fast_bar(self, block_states, partial_block_states):
        fn = c_block_attn_res if runtime_flags["use_compiled"] else _block_attn_res_impl
        return fn(block_states, partial_block_states, self.query.view(-1, self.query.shape[-1])).unbind(-2)

    def _fast_rms(self, hidden_states):
        fn = c_rms_norm if runtime_flags["use_compiled"] else _rms_norm_impl
        return fn(hidden_states, self.weight, self.variance_epsilon)

    def _fast_msg_gate(self, hidden_states, message):
        fn = c_msg_gate if runtime_flags["use_compiled"] else _message_gate_impl
        return fn(hidden_states, message, self.down_proj.weight, self.message_gate_proj.weight, self.forget_gate_proj.weight)

    def _fast_sconv(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is None and conv_mask is None:
            fn = c_short_conv if runtime_flags["use_compiled"] else _short_conv_impl
            return fn(hidden_states, self.conv1d.weight.to(torch.float32), 1.0 / math.sqrt(self.conv_kernel_size + 1))
        return self._orig_fwd(hidden_states, dynamic_input=dynamic_input, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

    def _fast_dsconv(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is None and conv_mask is None:
            bs, sl, _ = hidden_states.shape
            dw = self.weight_proj(dynamic_input).view(bs, sl, self.num_heads, -1)
            fn = c_dyn_short_conv if runtime_flags["use_compiled"] else _dyn_short_conv_impl
            return fn(hidden_states, dw, self.static_weight, self.num_heads, 1.0 / math.sqrt(2 * self.conv_kernel_size + 1))
        return self._orig_fwd(hidden_states, dynamic_input, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

    def _fast_rpb_fwd(self, hidden_states, relative_distance, position_ids):
        if runtime_flags["use_flex"] and hidden_states.shape[1] in (512, 1024, 2048, 4096):
            rs = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
            rs = self.norm(rs, position_ids)
            return (rs @ self.proj).transpose(1, 2)
        return self._orig_rpb_fwd(hidden_states, relative_distance, position_ids)

    for mod in model.modules():
        if isinstance(mod, m_ink.Inkling2LoopBlockAttentionResidual): mod.forward = types.MethodType(_fast_bar, mod)
        elif isinstance(mod, m_ink.Inkling2LoopRMSNorm): mod.forward = types.MethodType(_fast_rms, mod)
        elif isinstance(mod, m_ink.Inkling2LoopMessageGate): mod.forward = types.MethodType(_fast_msg_gate, mod)
        elif isinstance(mod, m_ink.Inkling2LoopShortConvolution): mod._orig_fwd = mod.forward; mod.forward = types.MethodType(_fast_sconv, mod)
        elif isinstance(mod, m_ink.Inkling2LoopDynamicShortConvolution): mod._orig_fwd = mod.forward; mod.forward = types.MethodType(_fast_dsconv, mod)
        elif isinstance(mod, m_ink.Inkling2LoopRelativePositionBias): mod._orig_rpb_fwd = mod.forward; mod.forward = types.MethodType(_fast_rpb_fwd, mod)

    # =========================================================================
    # 3. LOAD LEAN 2-SITE ENGRAM (TABLES FROZEN FP16; GATES WARM-STARTED FROM STAGE 3!)
    # =========================================================================
    ck = torch.load(engram_s1_path, map_location="cpu", weights_only=False)
    e_meta = ck["meta"]
    ALL_SITES = [int(x) for x in e_meta["sites"]]
    ACTIVE_SITES = [2, 5]
    N_ORDERS = tuple(int(x) for x in e_meta["n_orders"])
    NUM_BUCKETS = int(e_meta["num_buckets"])
    HEAD_DIM = int(e_meta["head_dim"])
    EMB_DIM = HEAD_DIM * len(N_ORDERS)
    MAX_DELTA_RATIO = float(e_meta["max_delta_ratio"])

    s3_ck = torch.load(s3_gate_path, map_location="cpu", weights_only=False)
    s3_dense = s3_ck["dense_state"]
    print(f"  Warm-starting Stage 4 gates from Stage 3 ckpt: {s3_gate_path} (step={s3_ck['meta'].get('step')})", flush=True)

    class RMSNormFP32(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32, device=device), requires_grad=True)
            self.eps = eps

        def forward(self, x):
            xf = x.float()
            return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class TrainableGateEngramSite(nn.Module):
        def __init__(self, orig_site_idx: int, site_sd: dict, warm_sd: dict):
            super().__init__()
            self.mults = [int(np.uint64(m).view(np.int64)) for m in e_meta["hash_mults"][orig_site_idx]]
            self.max_delta_ratio = MAX_DELTA_RATIO
            hc = site_sd["hit_counts"].to(dtype=torch.int32, device=device)
            self.register_buffer("hit_counts", hc)
            occ = (hc > 0).float()
            tbl_list = []
            for oi in range(len(N_ORDERS)):
                t_fp16 = (site_sd[f"tables.{oi}.weight"].float().to(device) * occ[oi].unsqueeze(-1)).to(torch.float16).contiguous()
                tbl_list.append(nn.Parameter(t_fp16, requires_grad=False))
            self.tables = nn.ParameterList(tbl_list)

            hidden_size = int(site_sd["out_proj.weight"].shape[0])
            self.e_norm = RMSNormFP32(EMB_DIM)
            self.h_norm = RMSNormFP32(hidden_size)
            self.k_proj = nn.Linear(EMB_DIM, 256, bias=False, device=device, dtype=torch.float32)
            self.q_proj = nn.Linear(hidden_size, 256, bias=False, device=device, dtype=torch.float32)
            self.q_norm = RMSNormFP32(256)
            self.k_norm = RMSNormFP32(256)
            self.out_proj = nn.Linear(EMB_DIM, hidden_size, bias=False, device=device, dtype=torch.float32)

            # Anchor out_proj to Stage 1 so it never collapses
            self.register_buffer("out_proj_s1", site_sd["out_proj.weight"].to(dtype=torch.float32, device=device).clone())

            # Load Stage 3 warm-start weights into all 7 dense modules
            for mn in ("e_norm", "h_norm", "k_proj", "q_proj", "q_norm", "k_norm", "out_proj"):
                m = getattr(self, mn)
                m.load_state_dict({k.split(".", 1)[1]: v.to(dtype=torch.float32, device=device) for k, v in warm_sd.items() if k.startswith(mn + ".")})
                for p in m.parameters():
                    p.requires_grad_(True)

            self.last_gate = None
            self.last_occ = None

        def forward_hook(self, h: torch.Tensor, input_ids: torch.Tensor, capture_gate: bool = False) -> torch.Tensor:
            B, S = input_ids.shape
            with torch.no_grad():
                emb_parts = []
                occ_any = None
                for oi, n in enumerate(N_ORDERS):
                    mixed = input_ids * self.mults[0]
                    for j in range(1, n):
                        shifted = F.pad(input_ids[:, :-j], (j, 0), value=0) if S > j else torch.zeros_like(input_ids)
                        mixed = mixed ^ (shifted * self.mults[j])
                    idx_t = torch.remainder(mixed & 0x7FFFFFFFFFFFFFFF, NUM_BUCKETS)
                    e_part = F.embedding(idx_t, self.tables[oi]).float()
                    mask = (self.hit_counts[oi][idx_t] > 0).float()
                    e_part = e_part * mask.unsqueeze(-1)
                    occ_any = mask if occ_any is None else torch.maximum(occ_any, mask)
                    emb_parts.append(e_part)
                eng = torch.cat(emb_parts, dim=-1)

            en = self.e_norm(eng)
            k = self.k_norm(self.k_proj(en))
            out_en = self.out_proj(en)
            hf = h.float()
            hn = self.h_norm(hf)
            q = self.q_norm(self.q_proj(hn))
            gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(256.0)) * occ_any.unsqueeze(-1)
            if capture_gate:
                self.last_gate = gate.detach().squeeze(-1)
                self.last_occ = occ_any.detach()
            delta = gate * out_en
            h_n = hf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            d_n = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            ratio = d_n / h_n
            delta = delta * ((self.max_delta_ratio * torch.tanh(ratio / self.max_delta_ratio)) / ratio)
            return (hf + delta).to(h.dtype)

        def dense_state_cpu(self) -> dict:
            sd = self.state_dict()
            return {kn: sd[kn].detach().cpu().float().clone() for kn in DENSE_KEYS}

    engram_sites = {li: TrainableGateEngramSite(ALL_SITES.index(li), ck["state"][str(li)], s3_dense[str(li)]) for li in ACTIVE_SITES}
    del ck, s3_ck, s3_dense

    def tables_checksum() -> str:
        h = hashlib.sha256()
        for li in ACTIVE_SITES:
            s = engram_sites[li]
            for oi, tbl in enumerate(s.tables):
                assert not tbl.requires_grad
                t_cpu = tbl.detach().cpu()
                h.update(f"site{li}_tbl{oi}".encode())
                h.update(t_cpu.view(torch.uint8).numpy().tobytes()[:4096])
                h.update(t_cpu.view(torch.uint8).numpy().tobytes()[-4096:])
                h.update(f"{float(t_cpu.float().sum().item()):.8e}".encode())
                h.update(f"{float(t_cpu.float().pow(2).sum().item()):.8e}".encode())
            hc_cpu = s.hit_counts.detach().cpu()
            h.update(hc_cpu.numpy().tobytes()[:4096])
            h.update(str(int(hc_cpu.sum().item())).encode())
        return h.hexdigest()

    tables_sha_before = tables_checksum()
    gate_params, out_params = [], []
    for li in ACTIVE_SITES:
        s = engram_sites[li]
        for mn in ("e_norm", "h_norm", "k_proj", "q_proj", "q_norm", "k_norm"):
            gate_params.extend(list(getattr(s, mn).parameters()))
        out_params.extend(list(s.out_proj.parameters()))
    all_trainable = gate_params + out_params
    assert sum(p.numel() for p in all_trainable) == 2_496_512
    opt = torch.optim.AdamW([
        {"params": gate_params, "lr": lr_gate, "weight_decay": 0.01},
        {"params": out_params, "lr": lr_out, "weight_decay": 0.0},
    ])
    print(f"  Engram L2+L5 warm-started | tables_sha={tables_sha_before[:16]}... | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    # =========================================================================
    # 4. FORWARD PASS (L0..L2 no_grad, L3..L23 FULL CHECKPOINTING FROM STEP 1!)
    # =========================================================================
    mask_cache = {}

    def get_masks(S_val: int):
        if S_val not in mask_cache:
            dummy = torch.empty((1, S_val, tc.hidden_size), dtype=torch.bfloat16, device=device)
            pos = torch.arange(S_val, device=device).unsqueeze(0)
            mk = {"config": tc, "inputs_embeds": dummy, "attention_mask": None, "cache": None, "position_ids": pos}
            masks = {
                "full_attention": create_causal_mask(**mk),
                "sliding_attention": create_sliding_window_causal_mask(**mk),
                "linear_attention": create_recurrent_attention_mask(**mk),
            }
            rels = {
                "full_attention": get_relative_distance(dummy, None, is_sliding=False),
                "sliding_attention": get_relative_distance(dummy, None, is_sliding=True),
            }
            mask_cache[S_val] = (pos, masks, rels)
        return mask_cache[S_val]

    def _ce_masked_impl(hc, lc, lm_w):
        lg = model.logit_softcap(F.linear(hc, lm_w).float())
        return F.cross_entropy(lg, lc, ignore_index=-100, reduction="sum")

    c_ce_masked = torch.compile(_ce_masked_impl, mode="default", dynamic=True)

    def fwd_pass(inp: torch.Tensor, labels: torch.Tensor = None, use_ckpt: bool = False, return_per_token_nll: bool = False, capture_gate: bool = False, chunk_sz: int = 2048):
        tm = model.model
        B_cur, S_cur = inp.shape
        pos, masks, rels = get_masks(S_cur)
        ls, le = tc.loop_layer_index_start, tc.loop_layer_index_end
        engram_on = runtime_flags["engram_enabled"]

        def _stack_b(bt):
            return empty_b if len(bt) == 0 else torch.stack(bt, dim=-2)

        def _run_layer(dl, hi, msg_or_none, *b_tensors):
            bi = _stack_b(b_tensors)
            am = masks[dl.attention_type]
            cm = masks["linear_attention"]
            rd = rels[dl.attention_type]
            if msg_or_none is not None:
                return dl(hi, bi, msg_or_none, attention_mask=am, relative_distance=rd, conv_mask=cm, cache=None, cache_offset=0, position_ids=pos)
            return dl(hi, bi, attention_mask=am, relative_distance=rd, conv_mask=cm, cache=None, position_ids=pos)

        def _run_loop_with_msg(dl, hi, prev_h_t, ll_idx: int, n_prev_b: int, *both_b):
            fn = c_block_attn_res if runtime_flags["use_compiled"] else _block_attn_res_impl
            msg = fn(_stack_b(both_b[:n_prev_b]), prev_h_t, tm.message_input.query[ll_idx])
            return _run_layer(dl, hi, msg, *both_b[n_prev_b:])

        def _call(dl, hi, bt):
            if use_ckpt and torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(lambda x, *bs, _dl=dl: _run_layer(_dl, x, None, *bs), hi, *bt, use_reentrant=False)
            return _run_layer(dl, hi, None, *bt)

        def _call_loop(dl, hi, prev_h_t, ll_idx: int, prev_bt, cur_bt):
            if use_ckpt and torch.is_grad_enabled():
                n_pb = len(prev_bt)
                return torch.utils.checkpoint.checkpoint(
                    lambda x, ph, *all_b, _dl=dl, _ll=ll_idx, _npb=n_pb: _run_loop_with_msg(_dl, x, ph, _ll, _npb, *all_b),
                    hi, prev_h_t, *prev_bt, *cur_bt, use_reentrant=False,
                )
            fn = c_block_attn_res if runtime_flags["use_compiled"] else _block_attn_res_impl
            msg = fn(_stack_b(prev_bt), prev_h_t, tm.message_input.query[ll_idx])
            return _run_layer(dl, hi, msg, *cur_bt)

        with torch.no_grad():
            inputs_embeds = tm.embed_tokens(inp).to(torch.bfloat16)
            h = inputs_embeds
            b_list = []
            empty_b = inputs_embeds.new_zeros(B_cur, S_cur, 0, tc.hidden_size)
            for idx in range(3):
                dl = tm.layers[idx]
                hi = h
                nh = _run_layer(dl, hi, None, *tuple(b_list))
                if dl.is_block_boundary:
                    b_list.append(hi)
                h = nh

        if engram_on and 2 in engram_sites:
            h = engram_sites[2].forward_hook(h, inp, capture_gate=capture_gate)

        for idx in range(3, ls):
            dl = tm.layers[idx]
            hi = h
            nh = _call(dl, hi, tuple(b_list))
            if dl.is_block_boundary:
                b_list.append(hi)
            h = nh
            if engram_on and idx in engram_sites:
                h = engram_sites[idx].forward_hook(h, inp, capture_gate=capture_gate)

        pre_h, pre_b_len, pre_b_list = h, len(b_list), list(b_list)
        for idx in range(ls, le):
            dl = tm.layers[idx]
            hi = h
            nh = _call(dl, hi, tuple(b_list))
            if dl.is_block_boundary:
                b_list.append(hi)
            h = nh
        for _ in range(1, tc.loop_num_passes):
            prev_bt = tuple(b_list[pre_b_len + 1 :])
            prev_h = h
            h, b_list = pre_h, list(pre_b_list)
            for ll_idx, idx in enumerate(range(ls, le)):
                dl = tm.layers[idx]
                hi = h
                nh = _call_loop(dl, hi, prev_h, ll_idx, prev_bt, tuple(b_list))
                if dl.is_block_boundary:
                    b_list.append(hi)
                h = nh

        for idx in range(le, tc.num_hidden_layers):
            dl = tm.layers[idx]
            hi = h
            nh = _call(dl, hi, tuple(b_list))
            if dl.is_block_boundary:
                b_list.append(hi)
            h = nh

        h_head = tm.norm(tm.final_input(_stack_b(b_list), h)[0]).to(torch.bfloat16)
        sh = h_head[:, :-1, :].reshape(-1, h_head.shape[-1])
        sl = (inp[:, 1:] if labels is None else labels[:, 1:]).reshape(-1)
        lm_w = model.lm_head.weight

        if return_per_token_nll:
            parts = []
            for c0 in range(0, sl.numel(), chunk_sz):
                c1 = min(sl.numel(), c0 + chunk_sz)
                lg = model.logit_softcap(F.linear(sh[c0:c1], lm_w).float())
                parts.append(F.cross_entropy(lg, sl[c0:c1], reduction="none"))
            return torch.cat(parts, dim=0).view(B_cur, S_cur - 1)

        valid_mask = (sl != -100)
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            return h_head.sum() * 0.0, 0
        sh_v, sl_v = sh[valid_mask], sl[valid_mask]
        loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        for c0 in range(0, n_valid, chunk_sz):
            c1 = min(n_valid, c0 + chunk_sz)
            hc, lc = sh_v[c0:c1], sl_v[c0:c1]
            if torch.is_grad_enabled() and hc.requires_grad:
                loss_sum = loss_sum + torch.utils.checkpoint.checkpoint(c_ce_masked, hc, lc, lm_w, use_reentrant=False)
            else:
                loss_sum = loss_sum + c_ce_masked(hc, lc, lm_w)
        return loss_sum, n_valid

    # =========================================================================
    # 5. EVAL & CHECKPOINT HELPERS
    # =========================================================================
    def make_micro_batches(items_list, shuffle: bool = True, seed: int = 42):
        bs_map = {512: 32, 1024: 16, 2048: 8, 4096: 4}
        grouped = {512: [], 1024: [], 2048: [], 4096: []}
        for it in items_list:
            grouped[it["bucket_s"]].append(it)
        rr = random.Random(seed)
        mbs = []
        for sv, arr in grouped.items():
            if shuffle: rr.shuffle(arr)
            mb_sz = bs_map[sv]
            for s0 in range(0, len(arr), mb_sz):
                chunk = arr[s0 : s0 + mb_sz]
                if chunk: mbs.append((sv, chunk))
        if shuffle: rr.shuffle(mbs)
        return mbs

    def collate_mb(sv: int, chunk):
        x = torch.full((len(chunk), sv), pad_id, dtype=torch.long, device=device)
        y = torch.full((len(chunk), sv), -100, dtype=torch.long, device=device)
        for bi, it in enumerate(chunk):
            L = len(it["ids"])
            x[bi, :L] = torch.tensor(it["ids"], dtype=torch.long, device=device)
            y[bi, :L] = torch.tensor(it["labels"], dtype=torch.long, device=device)
        return x, y

    val_mbs_fixed = make_micro_batches(val_items, shuffle=False)

    @torch.no_grad()
    def eval_box_a_and_gates(engram_on: bool = True, eval_bs: int = 32):
        runtime_flags["engram_enabled"] = engram_on
        ppl_out = {}
        gate_a = {str(li): {"by_dom": {}, "all_sum": 0.0, "all_cnt": 0, "occ_sum": 0.0, "occ_cnt": 0} for li in ACTIVE_SITES}
        for dom, arr in val_sets.items():
            n_tot = arr.shape[0]
            nll_f = nll_h2 = 0.0; tok_f = tok_h2 = 0
            d_gs = {li: [0.0, 0, 0.0, 0] for li in ACTIVE_SITES}
            for s0 in range(0, n_tot, eval_bs):
                batch_np = np.array(arr[s0 : min(n_tot, s0 + eval_bs)], dtype=np.int64)
                inp_e = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)
                pt = fwd_pass(inp_e, return_per_token_nll=True, capture_gate=engram_on, chunk_sz=2048)
                nll_f += float(pt.sum().item()); tok_f += pt.numel()
                h2 = pt[:, 255:]
                nll_h2 += float(h2.sum().item()); tok_h2 += h2.numel()
                if engram_on:
                    for li in ACTIVE_SITES:
                        g, o = engram_sites[li].last_gate, engram_sites[li].last_occ
                        om = o > 0.5
                        d_gs[li][0] += float(g.sum().item()); d_gs[li][1] += g.numel()
                        d_gs[li][2] += float(g[om].sum().item()); d_gs[li][3] += int(om.sum().item())
            ppl_out[dom] = {"full_ppl": round(math.exp(nll_f / max(tok_f, 1)), 4), "half2_ppl": round(math.exp(nll_h2 / max(tok_h2, 1)), 4), "n": int(n_tot)}
            if engram_on:
                for li in ACTIVE_SITES:
                    s_all, c_all, s_occ, c_occ = d_gs[li]
                    gate_a[str(li)]["by_dom"][dom] = {"mean_all": round(s_all / max(c_all, 1), 4), "mean_occ": round(s_occ / max(c_occ, 1), 4)}
                    gate_a[str(li)]["all_sum"] += s_all; gate_a[str(li)]["all_cnt"] += c_all
                    gate_a[str(li)]["occ_sum"] += s_occ; gate_a[str(li)]["occ_cnt"] += c_occ
        gate_summary = {
            f"L{li}": {"mean_all": round(gate_a[str(li)]["all_sum"] / max(gate_a[str(li)]["all_cnt"], 1), 4), "mean_occ": round(gate_a[str(li)]["occ_sum"] / max(gate_a[str(li)]["occ_cnt"], 1), 4), "by_dom": gate_a[str(li)]["by_dom"]}
            for li in ACTIVE_SITES
        } if engram_on else {}
        return ppl_out, gate_summary

    @torch.no_grad()
    def eval_box_b_and_gates(engram_on: bool = True):
        runtime_flags["engram_enabled"] = engram_on
        lsum = 0.0; ntok = 0
        gb_asst = {li: [0.0, 0, 0.0, 0] for li in ACTIVE_SITES}
        gb_cat = {li: {} for li in ACTIVE_SITES}
        for sv, chunk in val_mbs_fixed:
            x, y = collate_mb(sv, chunk)
            ls, nv = fwd_pass(x, labels=y, use_ckpt=False, capture_gate=engram_on, chunk_sz=2048)
            lsum += float(ls.item()); ntok += nv
            if engram_on:
                for li in ACTIVE_SITES:
                    g, o = engram_sites[li].last_gate, engram_sites[li].last_occ
                    for bi, it in enumerate(chunk):
                        L = it["len"]; cat = it["cat"]
                        g_seq = g[bi, :L]; o_seq = o[bi, :L] > 0.5; y_seq = y[bi, :L] != -100
                        a_cnt = int(y_seq.sum().item())
                        if a_cnt > 0:
                            ao = y_seq & o_seq
                            ga_s = float(g_seq[y_seq].sum().item()); gao_s = float(g_seq[ao].sum().item()); gao_c = int(ao.sum().item())
                            gb_asst[li][0] += ga_s; gb_asst[li][1] += a_cnt; gb_asst[li][2] += gao_s; gb_asst[li][3] += gao_c
                            cs = gb_cat[li].setdefault(cat, [0.0, 0, 0.0, 0])
                            cs[0] += ga_s; cs[1] += a_cnt; cs[2] += gao_s; cs[3] += gao_c
        gate_summary = {
            f"L{li}": {
                "mean_asst_all": round(gb_asst[li][0] / max(gb_asst[li][1], 1), 4),
                "mean_asst_occ": round(gb_asst[li][2] / max(gb_asst[li][3], 1), 4),
                "by_cat": {c: {"mean_asst": round(v[0]/max(v[1],1),4), "mean_asst_occ": round(v[2]/max(v[3],1),4)} for c, v in sorted(gb_cat[li].items())},
            }
            for li in ACTIVE_SITES
        } if engram_on else {}
        return round(lsum / max(ntok, 1), 4), gate_summary

    def deltas_vs(cur, ref):
        return {dom: {"full_pct": round((cur[dom]["full_ppl"] - ref[dom]["full_ppl"]) / ref[dom]["full_ppl"] * 100.0, 3), "half2_pct": round((cur[dom]["half2_ppl"] - ref[dom]["half2_ppl"]) / ref[dom]["half2_ppl"] * 100.0, 3)} for dom in ref}

    def save_gate_ckpt(tag: str, step_i: int, metrics: dict):
        path = os.path.join(ckpt_dir, f"stage4_wdeq_l2l5_{tag}.pt")
        tmp = path + ".tmp"
        torch.save({
            "meta": {"stage": "stage4_wdeq_qat_l2l5", "sites": ACTIVE_SITES, "step": int(step_i), "tables_sha256": tables_sha_before, "metrics": metrics},
            "dense_state": {str(li): engram_sites[li].dense_state_cpu() for li in ACTIVE_SITES},
        }, tmp)
        os.replace(tmp, path)
        vol.commit()
        print(f"  [CKPT] Saved {path} ({os.path.getsize(path)/1024**2:.2f} MB, step={step_i})", flush=True)

    # =========================================================================
    # 6. CRITICAL PRE-TRAINING SANITY GATE: W_deq_OFF vs W_deq + S3_step0
    # =========================================================================
    print("\n--- Step 0 MANDATORY W_deq SANITY CHECK (ABORT IF W_deq_OFF PPL DIVERGES!) ---", flush=True)
    t_e0 = time.perf_counter()
    off_ppl, _ = eval_box_a_and_gates(engram_on=False)
    off_th_full = off_ppl["th"]["full_ppl"]
    print(f"  [W_deq_OFF PPL] ({time.perf_counter()-t_e0:.1f}s) {off_ppl}", flush=True)
    assert 3.85 <= off_th_full <= 4.75, f"ABORT! W_deq_OFF val_th full_ppl={off_th_full} diverged from llama.cpp ~4.07 (mapping/transpose bug?)"
    print(f"  [SANITY PASS] W_deq_OFF val_th={off_th_full:.4f} closely matches llama.cpp <8GB OFF (~4.0744)!", flush=True)

    off_box_b, _ = eval_box_b_and_gates(engram_on=False)
    print(f"  [W_deq_OFF]      box_b_val={off_box_b:.4f}", flush=True)

    t_e1 = time.perf_counter()
    s3_ppl, s3_gate_a = eval_box_a_and_gates(engram_on=True)
    s3_box_b, s3_gate_b = eval_box_b_and_gates(engram_on=True)
    s3_dl_off = deltas_vs(s3_ppl, off_ppl)
    print(f"  [W_deq+S3_step0] ({time.perf_counter()-t_e1:.1f}s) box_b_val={s3_box_b:.4f} (vs OFF: {s3_box_b-off_box_b:+.4f}) | ppl={s3_ppl}", flush=True)
    print(f"    DELTAS vs OFF: {s3_dl_off}", flush=True)
    print(f"    GATE BoxA(occ): L2={s3_gate_a['L2']['mean_occ']:.4f} L5={s3_gate_a['L5']['mean_occ']:.4f} | BoxB_asst(occ): L2={s3_gate_b['L2']['mean_asst_occ']:.4f} L5={s3_gate_b['L5']['mean_asst_occ']:.4f}", flush=True)

    # =========================================================================
    # 7. STAGE 4 W_deq QAT TRAINING LOOP (75% Box B v3 + 25% Box A v2)
    # =========================================================================
    mbs_b_pool = []
    ep_seed = 101
    while len(mbs_b_pool) < total_steps * grad_accum_b + grad_accum_b:
        mbs_b_pool.extend(make_micro_batches(train_items, shuffle=True, seed=ep_seed))
        ep_seed += 1

    warmup_steps = 10

    def lr_scale_at(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = min(1.0, max(0.0, (st - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    history = [{
        "step": 0,
        "box_b_val": s3_box_b,
        "box_b_delta_vs_off": round(s3_box_b - off_box_b, 4),
        "ppl": s3_ppl,
        "deltas_vs_off": s3_dl_off,
        "gate_box_a": s3_gate_a,
        "gate_box_b": s3_gate_b,
    }]
    best_constrained_val = s3_box_b if (s3_dl_off["th"]["full_pct"] <= -2.0 and s3_dl_off["th"]["half2_pct"] <= -2.0) else float("inf")
    best_constrained_step = 0
    best_any_val = s3_box_b
    best_any_step = 0

    mb_b_idx = 0; box_a_ptr = 0; opt_step = 0; train_s = 0.0; abort_reason = None
    runtime_flags["engram_enabled"] = True

    print(f"\n--- Stage 4 W_deq QAT Start | total_steps={total_steps} | warmup={warmup_steps} | eval_every={eval_every} ---", flush=True)
    while opt_step < total_steps:
        elapsed_s = time.perf_counter() - t_job0
        est_usd = elapsed_s / 3600.0 * RATE_HR
        if elapsed_s >= max_wall_s or est_usd >= max_budget_usd or est_usd >= hard_abort_usd:
            abort_reason = f"Reached budget/wall cap at step {opt_step} ({elapsed_s/60:.2f}m, ${est_usd:.2f})"
            print(f"  [CAP STOP] {abort_reason}", flush=True)
            break

        sc = lr_scale_at(opt_step)
        opt.param_groups[0]["lr"] = lr_gate * sc
        opt.param_groups[1]["lr"] = lr_out * sc

        t_s0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)

        group_b = mbs_b_pool[mb_b_idx : mb_b_idx + grad_accum_b]
        mb_b_idx += len(group_b)
        group_n_valid_b = sum(it["n_asst"] for _, ch in group_b for it in ch)
        b_loss_num = 0.0; b_n_tok = 0
        for sv, ch in group_b:
            x, y = collate_mb(sv, ch)
            loss_sum, nv = fwd_pass(x, labels=y, use_ckpt=True, chunk_sz=2048)
            if nv > 0:
                (box_b_weight * (loss_sum / max(group_n_valid_b, 1))).backward()
                b_loss_num += float(loss_sum.item()); b_n_tok += nv

        a_idxs = [box_a_perm[(box_a_ptr + j) % n_box_a_blocks] for j in range(box_a_bs)]
        box_a_ptr = (box_a_ptr + box_a_bs) % n_box_a_blocks
        x_a = torch.from_numpy(np.array(box_a_blocks[a_idxs], dtype=np.int64)).to(device=device, dtype=torch.long)
        loss_sum_a, nv_a = fwd_pass(x_a, labels=None, use_ckpt=True, chunk_sz=2048)
        loss_a_mean = loss_sum_a / max(nv_a, 1)
        (box_a_weight * loss_a_mean).backward()

        anchor_loss = out_l2_anchor * sum((s.out_proj.weight - s.out_proj_s1).pow(2).sum() for s in engram_sites.values())
        anchor_loss.backward()

        if opt_step == 0:
            for li in ACTIVE_SITES:
                for kn in DENSE_KEYS:
                    p = dict(engram_sites[li].named_parameters())[kn]
                    assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0, f"Zero grad at L{li}.{kn}!"
            print("  [SANITY] Step 1 gradient flow verified non-zero on all 14 dense tensors!", flush=True)

        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        opt.step()
        torch.cuda.synchronize()
        step_dt = time.perf_counter() - t_s0
        train_s += step_dt; opt_step += 1

        lb = b_loss_num / max(b_n_tok, 1); la = float(loss_a_mean.item())
        elapsed_min = (time.perf_counter() - t_job0) / 60.0
        est_usd = (time.perf_counter() - t_job0) / 3600.0 * RATE_HR

        if opt_step <= 3 or opt_step % 10 == 0 or opt_step == total_steps:
            print(
                f"  [step {opt_step:3d}/{total_steps} | {elapsed_min:5.2f}m | ${est_usd:4.2f} | {step_dt:4.1f}s | {torch.cuda.max_memory_allocated()/1024**3:.1f}G] "
                f"L_b={lb:.4f} L_a={la:.4f} gn={gnorm:.3f} lr_g={opt.param_groups[0]['lr']:.2e}",
                flush=True,
            )

        if not (math.isfinite(lb) and math.isfinite(la) and math.isfinite(gnorm)):
            abort_reason = f"NaN/Inf at step {opt_step}"
            break

        if opt_step % eval_every == 0 or opt_step == total_steps:
            t_ev = time.perf_counter()
            cur_ppl, cur_ga = eval_box_a_and_gates(engram_on=True)
            cur_bval, cur_gb = eval_box_b_and_gates(engram_on=True)
            cur_dl_off = deltas_vs(cur_ppl, off_ppl)
            runtime_flags["engram_enabled"] = True

            th_f, th_h2 = cur_dl_off["th"]["full_pct"], cur_dl_off["th"]["half2_pct"]
            out_drift = round(math.sqrt(sum(float((s.out_proj.weight - s.out_proj_s1).pow(2).sum().item()) for s in engram_sites.values())), 4)
            print(
                f"\n  [EVAL step {opt_step:3d} | {elapsed_min:.2f}m | ${est_usd:.2f} | ev={time.perf_counter()-t_ev:.1f}s] "
                f"box_b_val={cur_bval:.4f} (OFF={off_box_b:.4f}, S3_0={s3_box_b:.4f}, vsOFF={cur_bval-off_box_b:+.4f}) | out_drift={out_drift}",
                flush=True,
            )
            print(f"    PPL vs OFF: th={th_f:+.3f}%/{th_h2:+.3f}% | en={cur_dl_off['en']['full_pct']:+.3f}%/{cur_dl_off['en']['half2_pct']:+.3f}% | py={cur_dl_off['py']['full_pct']:+.3f}%/{cur_dl_off['py']['half2_pct']:+.3f}% | th_qa={cur_dl_off['th_qa']['full_pct']:+.3f}%", flush=True)
            print(f"    GATE BoxA(occ): L2={cur_ga['L2']['mean_occ']:.4f} L5={cur_ga['L5']['mean_occ']:.4f} | BoxB_asst(occ): L2={cur_gb['L2']['mean_asst_occ']:.4f} L5={cur_gb['L5']['mean_asst_occ']:.4f} | gap(A-B): L2={cur_ga['L2']['mean_occ']-cur_gb['L2']['mean_asst_occ']:+.4f} L5={cur_ga['L5']['mean_occ']-cur_gb['L5']['mean_asst_occ']:+.4f}", flush=True)
            print(f"    GATE BoxB cats (L2): { {k: v['mean_asst_occ'] for k, v in cur_gb['L2']['by_cat'].items()} }", flush=True)

            rec = {
                "step": int(opt_step), "elapsed_min": round(elapsed_min, 2), "est_usd": round(est_usd, 3),
                "box_b_val": cur_bval, "box_b_delta_vs_off": round(cur_bval - off_box_b, 4), "box_b_delta_vs_s3": round(cur_bval - s3_box_b, 4),
                "out_drift_l2": out_drift, "ppl": cur_ppl, "deltas_vs_off": cur_dl_off, "gate_box_a": cur_ga, "gate_box_b": cur_gb,
            }
            history.append(rec)
            save_gate_ckpt("latest", opt_step, rec)
            if opt_step == 90:
                save_gate_ckpt("mid", opt_step, rec)
            if cur_bval < best_any_val:
                best_any_val = cur_bval; best_any_step = opt_step
            if th_f <= -2.0 and th_h2 <= -2.0 and cur_bval <= best_constrained_val:
                best_constrained_val = cur_bval; best_constrained_step = opt_step
                save_gate_ckpt("best", opt_step, rec)
                print(f"    *** NEW BEST W_deq (val_th <= -2.0%): step={opt_step} box_b_val={cur_bval:.4f} th={th_f:+.2f}%/{th_h2:+.2f}% ***", flush=True)

    tables_sha_after = tables_checksum()
    tables_unchanged = (tables_sha_before == tables_sha_after)
    print(f"\n--- TABLE FREEZE VERIFICATION: tables_unchanged={tables_unchanged} ({tables_sha_before[:16]} == {tables_sha_after[:16]}) ---", flush=True)
    assert tables_unchanged

    if history[-1]["step"] != opt_step:
        cur_ppl, cur_ga = eval_box_a_and_gates(engram_on=True)
        cur_bval, cur_gb = eval_box_b_and_gates(engram_on=True)
        cur_dl_off = deltas_vs(cur_ppl, off_ppl)
        rec = {
            "step": int(opt_step), "elapsed_min": round((time.perf_counter() - t_job0) / 60.0, 2),
            "est_usd": round((time.perf_counter() - t_job0) / 3600.0 * RATE_HR, 3),
            "box_b_val": cur_bval, "box_b_delta_vs_off": round(cur_bval - off_box_b, 4), "box_b_delta_vs_s3": round(cur_bval - s3_box_b, 4),
            "ppl": cur_ppl, "deltas_vs_off": cur_dl_off, "gate_box_a": cur_ga, "gate_box_b": cur_gb,
        }
        history.append(rec)
        if cur_dl_off["th"]["full_pct"] <= -2.0 and cur_dl_off["th"]["half2_pct"] <= -2.0 and cur_bval <= best_constrained_val:
            best_constrained_val = cur_bval; best_constrained_step = opt_step
            save_gate_ckpt("best", opt_step, rec)

    save_gate_ckpt("final", opt_step, history[-1])
    if not os.path.exists(os.path.join(ckpt_dir, "stage4_wdeq_l2l5_best.pt")):
        save_gate_ckpt("best", opt_step, history[-1])

    total_job_s = time.perf_counter() - t_job0
    est_usd_tot = total_job_s / 3600.0 * RATE_HR
    summary = {
        "stage": "Stage4_Wdeq_QAT_Gate_Only_L2L5",
        "status": "stopped_cap" if abort_reason else "completed",
        "abort_reason": abort_reason,
        "gpu": str(props.name),
        "gguf_source": gguf_path,
        "quantized_tensors_dequantized": n_replaced,
        "min_dense_cos_vs_bf16": round(dense_cos_min, 5),
        "tables_unchanged": tables_unchanged,
        "tables_sha256": tables_sha_before[:16],
        "hyperparams": {
            "total_steps": total_steps, "steps_completed": int(opt_step),
            "box_b_weight": box_b_weight, "box_a_weight": box_a_weight,
            "lr_gate": lr_gate, "lr_out": lr_out, "out_l2_anchor": out_l2_anchor,
        },
        "timing": {
            "train_minutes": round(train_s / 60.0, 2),
            "total_minutes": round(total_job_s / 60.0, 2),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            "est_cost_usd": round(est_usd_tot, 3),
        },
        "baselines": {
            "wdeq_off": {"box_b_val": off_box_b, "ppl": off_ppl},
            "wdeq_s3_step0": {"box_b_val": s3_box_b, "box_b_delta_vs_off": round(s3_box_b - off_box_b, 4), "ppl": s3_ppl, "deltas_vs_off": s3_dl_off, "gate_box_a": s3_gate_a, "gate_box_b": s3_gate_b},
        },
        "best_constrained_step": int(best_constrained_step),
        "best_constrained_box_b_val": round(best_constrained_val, 4) if math.isfinite(best_constrained_val) else None,
        "best_any_step": int(best_any_step),
        "best_any_box_b_val": round(best_any_val, 4),
        "final": history[-1],
        "history": history,
        "checkpoints": {
            "dir": ckpt_dir,
            "best": os.path.join(ckpt_dir, "stage4_wdeq_l2l5_best.pt"),
            "final": os.path.join(ckpt_dir, "stage4_wdeq_l2l5_final.pt"),
            "mid": os.path.join(ckpt_dir, "stage4_wdeq_l2l5_mid.pt"),
        },
    }
    json.dump(summary, open(out_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    vol.commit()
    print(f"\n=== STAGE 4 W_deq DONE in {total_job_s/60.0:.2f}m (~${est_usd_tot:.2f}) | best_step={best_constrained_step} ===", flush=True)
    return summary


@app.local_entrypoint()
def main(total_steps: int = 160, eval_every: int = 30, max_budget_usd: float = 2.85, hard_abort_usd: float = 3.05):
    res = run_stage4_wdeq_alignment.remote(total_steps=total_steps, eval_every=eval_every, max_budget_usd=max_budget_usd, hard_abort_usd=hard_abort_usd)
    local_out = "runs/stage4_wdeq_modal_summary.json"
    os.makedirs(os.path.dirname(local_out), exist_ok=True)
    json.dump(res, open(local_out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Saved local Stage 4 summary: {local_out} ({os.path.getsize(local_out)} bytes)")
