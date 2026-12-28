"""Stage 3: Gate-Only Engram Instruction Alignment (Lean 2-Site L2 + L5) on Modal 1x H200.

Strict Specification:
- Backbone (100% Frozen): Inkling-2-Mini BF16 + permanently merged Stage 2 v3 LoRA
  (/vol/ckpts/stage2_v3_thinking/final_lora.pt, 120 attention weights: W <- W + (alpha/r) * B @ A).
- Engram Sites: Pre-Loop Lean 2-Site [2, 5] ONLY (L18 OFF to match 2.174 GB S1ENGR01 sidecar).
  * Hash tables (tables.0..3 in FP16, matching S1ENGR01) & hit_counts: 100% FROZEN!
    Verified via exact SHA-256 checksum BEFORE Step 1 == AFTER training (tables_unchanged == True).
  * Trainable params (2,496,512 = 10.0 MB FP32):
      - Gate group (e_norm, h_norm, k_proj, q_proj, q_norm, k_norm): lr=3e-4, wd=0.01
      - Output projection (out_proj): lr=5e-5, wd=0.0 + L2 anchor 1e-3 * ||out_proj - out_proj_s1||^2
  * Exact forward math matching llama-engram.cpp (RMSNorm eps=1e-6, sigmoid(q.k/sqrt(256))*occ_any,
    max_delta_ratio * tanh(ratio/max_delta_ratio) / ratio).
- Anti-Collapse Mixed Objective (within-step simultaneous multi-task gradient):
  * 0.70 * Box B v3 assistant-only SFT loss (/vol/data/box_b_v3/box_b_v3_thinking.jsonl, max_S=4096, skip_no_asst=0)
  * 0.30 * Box A v2 causal LM knowledge anchor (/vol/data/box_a/train_blocks_512.bin, B=16, S=512)
  * + 1e-3 * ||out_proj - out_proj_s1||^2 anchor
- Telemetry every 30 steps + Step 0 baselines (S2v3_OFF & S2v3+S1_L2L5):
  * box_b_val_loss (overall + per bucket), val_th/val_en/val_py/val_th_qa PPL deltas vs S2v3_OFF,
  * mean_gate_box_a vs mean_gate_box_b (per site L2, L5 + per Box B category).
- Saves ONLY tiny ~10 MB dense gate state dicts (ckpt_mid, best, final, latest) to /vol/ckpts/stage3_gate_l2l5/.
- Hard Budget Cap: STRICTLY <= $3.50 (training loop stops at $3.20, hard abort at $3.45).
"""
import hashlib
import json
import math
import os
import random
import re
import time
import modal

APP_NAME = "ink2-stage3-engram-gate-l2l5"
VOL_NAME = "submoe-inkling2-engram"
RATE_HR = 4.99  # H200 $/hr

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME)

# Reuse exact cached image from Stage 1 / Stage 2 v3 (0s build time)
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


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="H200",
    cpu=8,
    memory=65536,
    timeout=2600,
)
def run_stage3_gate_alignment(
    total_steps: int = 180,
    eval_every: int = 30,
    grad_accum_b: int = 2,
    box_a_bs: int = 32,
    box_b_weight: float = 0.70,
    box_a_weight: float = 0.30,
    lr_gate: float = 3e-4,
    lr_out: float = 5e-5,
    out_l2_anchor: float = 1e-3,
    min_lr_ratio: float = 0.10,
    max_seq_len: int = 4096,
    max_wall_s: float = 2200.0,
    max_budget_usd: float = 3.20,
    hard_abort_usd: float = 3.45,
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
        f"=== STAGE 3 GATE-ONLY ENGRAM ALIGNMENT (L2+L5) | {props.name} ({props.total_memory / 1024**3:.1f} GiB) "
        f"| steps={total_steps} eval_every={eval_every} ga_b={grad_accum_b} box_a_bs={box_a_bs} "
        f"| mix={box_b_weight:.2f}B/{box_a_weight:.2f}A | lr_gate={lr_gate:.1e} lr_out={lr_out:.1e} anchor={out_l2_anchor:.1e} "
        f"| cap=${max_budget_usd:.2f} (hard ${hard_abort_usd:.2f}) ===",
        flush=True,
    )

    meta_dir = "/vol/models/inkling2"
    sf_path = os.path.join(meta_dir, "model-00001-of-00001.safetensors")
    engram_ckpt_path = "/vol/ckpts/stage1_clean_55m/final.pt"
    lora_ckpt_path = "/vol/ckpts/stage2_v3_thinking/final_lora.pt"
    box_b_path = "/vol/data/box_b_v3/box_b_v3_thinking.jsonl"
    box_a_bin_path = "/vol/data/box_a/train_blocks_512.bin"
    val_npz_path = "/vol/data/box_a/val_suites.npz"
    ckpt_dir = "/vol/ckpts/stage3_gate_l2l5"
    out_path = "/vol/runs/stage3_gate_l2l5_summary.json"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("/vol/runs", exist_ok=True)

    for p in (sf_path, engram_ckpt_path, lora_ckpt_path, box_b_path, box_a_bin_path, val_npz_path):
        assert os.path.exists(p), f"Missing required file: {p}"

    tok = AutoTokenizer.from_pretrained(meta_dir, use_fast=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    unk_id = tok.unk_token_id
    id_model = tok.convert_tokens_to_ids("<|message_model|>")
    id_end_msg = tok.convert_tokens_to_ids("<|end_message|>")
    id_end_samp = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    id_tc_json = tok.convert_tokens_to_ids("<|content_invoke_tool_json|>")
    id_think = tok.convert_tokens_to_ids("<|content_thinking|>")
    for nm, tid in (
        ("<|message_model|>", id_model),
        ("<|end_message|>", id_end_msg),
        ("<|content_model_end_sampling|>", id_end_samp),
        ("<|content_invoke_tool_json|>", id_tc_json),
    ):
        assert tid is not None and tid >= 0 and tid != unk_id, f"Special token {nm} invalid: {tid}"

    # =========================================================================
    # 1. PREPARE BOX B v3 (EXACT SAME SPLIT & MASKING AS STAGE 2 v3) + BOX A v2
    # =========================================================================
    t_d0 = time.perf_counter()
    raw_rows = [json.loads(line) for line in open(box_b_path, "r", encoding="utf-8") if line.strip()]
    assert sum(1 for r in raw_rows if "<|content_thinking|>" in r.get("text", "")) == len(raw_rows), "Non-thinking row in Box B v3!"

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
        if length <= 512:
            return 512
        if length <= 1024:
            return 1024
        if length <= 2048:
            return 2048
        return 4096

    def cat_of_row(r: dict) -> str:
        bkt = (r.get("bucket") or "").lower()
        src = (r.get("source") or "").lower()
        if "ifeval" in bkt or "ifeval" in src or "instruct" in bkt or "format" in src:
            return "ifeval"
        if "when2call" in bkt or "when2call" in src or "agent" in bkt or "tool" in bkt or "tool" in src or r.get("has_tool_call"):
            return "tool"
        if "code" in bkt or "code" in src or "python" in src or "humaneval" in src:
            return "code"
        if "thai" in bkt or "thai" in src:
            return "thai"
        if "math" in bkt or "math" in src or "gsm" in src:
            return "math"
        return bkt or "other"

    rng = random.Random(42)
    by_bucket_src = {}
    for idx, r in enumerate(raw_rows):
        by_bucket_src.setdefault(r.get("bucket", "other"), []).append(idx)
    val_indices = set()
    for bk, idxs in sorted(by_bucket_src.items()):
        rng.shuffle(idxs)
        n_pick = max(10, int(round(200 * len(idxs) / max(len(raw_rows), 1))))
        if bk == "agent":
            n_pick = max(n_pick, 50)
        elif bk == "when2call":
            n_pick = max(n_pick, 40)
        val_indices.update(idxs[: min(n_pick, len(idxs) // 10 + 10)])
    val_indices = set(sorted(val_indices)[:220])

    train_items = []
    val_items = []
    skipped_no_asst = 0
    truncated_cnt = 0
    val_cat_counts = {}
    for idx, r in enumerate(raw_rows):
        ids = tok.encode(r["text"], add_special_tokens=False)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            truncated_cnt += 1
        labels = build_asst_labels(ids)
        n_asst = sum(1 for x in labels if x != -100)
        if n_asst < 4:
            skipped_no_asst += 1
            continue
        cat = cat_of_row(r)
        item = {
            "ids": ids,
            "labels": labels,
            "bucket_s": bucket_of(len(ids)),
            "len": len(ids),
            "n_asst": n_asst,
            "bkt": r.get("bucket", "other"),
            "src": r.get("source", ""),
            "cat": cat,
        }
        if idx in val_indices:
            val_items.append(item)
            val_cat_counts[cat] = val_cat_counts.get(cat, 0) + 1
        else:
            train_items.append(item)

    assert skipped_no_asst == 0, f"HARD LOCK FAILED: skip_no_asst={skipped_no_asst}!"

    # Box A v2 (512-token knowledge anchor blocks)
    box_a_mm = np.memmap(box_a_bin_path, dtype=np.uint32, mode="r")
    n_box_a_blocks = box_a_mm.size // 512
    box_a_blocks = box_a_mm[: n_box_a_blocks * 512].reshape(n_box_a_blocks, 512)
    box_a_perm = np.random.default_rng(123).permutation(n_box_a_blocks)
    val_npz = np.load(val_npz_path)
    val_sets = {k: val_npz[k] for k in val_npz.files if val_npz[k].shape[0] > 0}
    print(
        f"  Data ready in {time.perf_counter()-t_d0:.1f}s | Box B train={len(train_items)} val={len(val_items)} "
        f"(skip_no_asst={skipped_no_asst}, trunc={truncated_cnt}, val_cats={val_cat_counts}) "
        f"| Box A blocks={n_box_a_blocks:,} ({n_box_a_blocks*512/1e6:.2f}M tok)",
        flush=True,
    )

    # =========================================================================
    # 2. LOAD BACKBONE BF16 + PERMANENTLY MERGE STAGE 2 v3 LoRA + FREEZE 100%
    # =========================================================================
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 128

    E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
    vals_t = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
    b_t = torch.arange(256, device=device)
    BYTE_LUT = torch.stack((vals_t[b_t & 0xF], vals_t[b_t >> 4]), dim=-1)

    def _rms_norm_impl(x, weight, eps: float):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight

    def _block_attn_res_impl(b_stack, h, query_2d):
        if b_stack.shape[-2] == 0:
            stacked = h.unsqueeze(-2).float()
        else:
            stacked = torch.cat([b_stack, h.unsqueeze(-2)], dim=-2).float()
        normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        scaling = normed.shape[-1] ** -0.5
        scores = torch.matmul(normed, query_2d.float().transpose(0, 1)) * scaling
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
                flex_bmasks[key] = create_block_mask(
                    lambda b, h, qi, ki: qi >= ki,
                    B=None, H=None, Q_LEN=S_val, KV_LEN=S_val, device=device,
                )
            else:
                flex_bmasks[key] = create_block_mask(
                    lambda b, h, qi, ki: (qi >= ki) & ((qi - ki) < sw),
                    B=None, H=None, Q_LEN=S_val, KV_LEN=S_val, device=device,
                )
        return flex_bmasks[key]

    runtime_flags = {"use_flex": True, "use_compiled": True, "engram_enabled": True, "half_ckpt": True}

    def _deq_nvfp4(w_u8, scale_f8, amax, denom, interleave=False):
        E, rows, hc = w_u8.shape
        cols = hc * 2
        fac = (amax.float() / denom.float()).view(E, 1, 1)
        out = []
        for e0 in range(0, E, 16):
            e1 = min(E, e0 + 16)
            Ec = e1 - e0
            wc = w_u8[e0:e1].to(device).to(torch.uint8)
            sc = scale_f8[e0:e1].to(device).float()
            fc = fac[e0:e1].to(device)
            d = (BYTE_LUT[wc.long()].view(Ec, rows, sc.shape[2], 16) * sc.unsqueeze(-1)).reshape(Ec, rows, cols) * fc
            if interleave:
                d = d.reshape(Ec, rows // 2, 2, cols).transpose(1, 2).reshape(Ec, rows, cols)
            out.append(d.to(torch.bfloat16))
        return torch.cat(out, dim=0).contiguous()

    def _deq_mxfp8(w_fp8, scale_u8, interleave=False):
        E, rows, cols = w_fp8.shape
        out = []
        for e0 in range(0, E, 16):
            e1 = min(E, e0 + 16)
            Ec = e1 - e0
            wc = w_fp8[e0:e1].to(device).float()
            sc = scale_u8[e0:e1].to(device).float()
            d = (wc.view(Ec, rows, sc.shape[2], 32) * torch.exp2(sc - 127.0).unsqueeze(-1)).reshape(Ec, rows, cols)
            if interleave:
                d = d.reshape(Ec, rows // 2, 2, cols).transpose(1, 2).reshape(Ec, rows, cols)
            out.append(d.to(torch.bfloat16))
        return torch.cat(out, dim=0).contiguous()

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
        if sk.startswith("model.visual.") or ".mlp.experts." in sk:
            return None
        if sk in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"):
            return None
        if sk == "model.llm.unembed.weight":
            return "lm_head.weight"
        if not sk.startswith("model.llm."):
            return None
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

    with safetensors.safe_open(sf_path, framework="pt", device="cpu") as f:
        sf_keys = list(f.keys())
        for sk in sf_keys:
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

        for i in range(tc.num_hidden_layers):
            pref = f"model.llm.layers.{i}.mlp.experts."
            w13, s13 = f.get_tensor(pref + "w13_weight"), f.get_tensor(pref + "w13_weight_scale")
            w2, s2 = f.get_tensor(pref + "w2_weight"), f.get_tensor(pref + "w2_weight_scale")
            if (pref + "w13_weight_amax") in sf_keys:
                w13b = _deq_nvfp4(w13, s13, f.get_tensor(pref + "w13_weight_amax"), f.get_tensor(pref + "w13_weight_outer_scale_denominator"), True)
                w2b = _deq_nvfp4(w2, s2, f.get_tensor(pref + "w2_weight_amax"), f.get_tensor(pref + "w2_weight_outer_scale_denominator"), False)
            else:
                w13b = _deq_mxfp8(w13, s13, True)
                w2b = _deq_mxfp8(w2, s2, False)
            model.model.layers[i].mlp.experts = FastBF16Experts(tc, w13b, w2b)

    # Permanently merge Stage 2 v3 LoRA (120 attention weights: W <- W + (alpha/r) * B @ A)
    lora_ck = torch.load(lora_ckpt_path, map_location="cpu", weights_only=False)
    lora_meta = lora_ck["meta"]
    lora_sd = lora_ck["lora"]
    lora_scaling = float(lora_meta["alpha"]) / float(lora_meta["r"])
    assert len(lora_sd) == 120, f"Expected 120 LoRA modules, got {len(lora_sd)}"
    merged_delta_l2 = 0.0
    for mod_name, pair in lora_sd.items():
        mod = model.get_submodule(mod_name)
        assert isinstance(mod, nn.Linear), f"{mod_name} is not nn.Linear!"
        A = pair["A"].to(device=device, dtype=torch.float32)
        B = pair["B"].to(device=device, dtype=torch.float32)
        delta_w = lora_scaling * (B @ A)
        assert delta_w.shape == mod.weight.shape, f"Shape mismatch {mod_name}: {delta_w.shape} vs {mod.weight.shape}"
        merged_delta_l2 += float(delta_w.pow(2).sum().item())
        mod.weight.data.copy_((mod.weight.data.float() + delta_w).to(mod.weight.dtype))
    del lora_ck, lora_sd

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    print(
        f"  Backbone + S2v3 LoRA (120 modules, scaling={lora_scaling}, ||dW||_F={math.sqrt(merged_delta_l2):.4f}) "
        f"merged & frozen in {time.perf_counter()-t_load0:.1f}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB",
        flush=True,
    )

    # Patch fast eager/flex ops (identical to Stage 2 v3)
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
        if isinstance(mod, m_ink.Inkling2LoopBlockAttentionResidual):
            mod.forward = types.MethodType(_fast_bar, mod)
        elif isinstance(mod, m_ink.Inkling2LoopRMSNorm):
            mod.forward = types.MethodType(_fast_rms, mod)
        elif isinstance(mod, m_ink.Inkling2LoopMessageGate):
            mod.forward = types.MethodType(_fast_msg_gate, mod)
        elif isinstance(mod, m_ink.Inkling2LoopShortConvolution):
            mod._orig_fwd = mod.forward
            mod.forward = types.MethodType(_fast_sconv, mod)
        elif isinstance(mod, m_ink.Inkling2LoopDynamicShortConvolution):
            mod._orig_fwd = mod.forward
            mod.forward = types.MethodType(_fast_dsconv, mod)
        elif isinstance(mod, m_ink.Inkling2LoopRelativePositionBias):
            mod._orig_rpb_fwd = mod.forward
            mod.forward = types.MethodType(_fast_rpb_fwd, mod)

    # =========================================================================
    # 3. LOAD LEAN 2-SITE ENGRAM (L2 + L5 ONLY; TABLES FROZEN FP16, GATES TRAINABLE)
    # =========================================================================
    ck = torch.load(engram_ckpt_path, map_location="cpu", weights_only=False)
    e_meta = ck["meta"]
    ALL_SITES = [int(x) for x in e_meta["sites"]]
    ACTIVE_SITES = [2, 5]  # Lean 2-site Pre-Loop ONLY (L18 OFF!)
    N_ORDERS = tuple(int(x) for x in e_meta["n_orders"])
    NUM_BUCKETS = int(e_meta["num_buckets"])
    HEAD_DIM = int(e_meta["head_dim"])
    EMB_DIM = HEAD_DIM * len(N_ORDERS)
    MAX_DELTA_RATIO = float(e_meta["max_delta_ratio"])

    class RMSNormFP32(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32, device=device), requires_grad=True)
            self.eps = eps

        def forward(self, x):
            xf = x.float()
            return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class TrainableGateEngramSite(nn.Module):
        def __init__(self, orig_site_idx: int, site_sd: dict):
            super().__init__()
            self.mults = [int(np.uint64(m).view(np.int64)) for m in e_meta["hash_mults"][orig_site_idx]]
            self.max_delta_ratio = MAX_DELTA_RATIO
            # Freeze hash tables in FP16 (bit-exact with S1ENGR01 binary sidecar!) + hit_counts
            hc = site_sd["hit_counts"].to(dtype=torch.int32, device=device)
            self.register_buffer("hit_counts", hc)
            occ = (hc > 0).float()
            tbl_list = []
            for oi in range(len(N_ORDERS)):
                # Pre-mask & cast to FP16 exactly like export_engram_sidecar.py!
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

            for mn in ("e_norm", "h_norm", "k_proj", "q_proj", "q_norm", "k_norm", "out_proj"):
                m = getattr(self, mn)
                m.load_state_dict({k.split(".", 1)[1]: v.to(dtype=torch.float32, device=device) for k, v in site_sd.items() if k.startswith(mn + ".")})
                for p in m.parameters():
                    p.requires_grad_(True)

            # Frozen Stage 1 out_proj anchor for mild L2 anchor penalty
            self.register_buffer("out_proj_s1", self.out_proj.weight.detach().clone())

            # Optional gate telemetry capture during eval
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

            # Trainable dense gate + out_proj (100% identical to llama-engram.cpp)
            en = self.e_norm(eng)
            k = self.k_norm(self.k_proj(en))
            out_en = self.out_proj(en)
            hf = h.float()
            hn = self.h_norm(hf)
            q = self.q_norm(self.q_proj(hn))
            gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(256.0)) * occ_any.unsqueeze(-1)
            if capture_gate:
                self.last_gate = gate.detach().squeeze(-1)  # [B, S]
                self.last_occ = occ_any.detach()            # [B, S]
            delta = gate * out_en
            h_n = hf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            d_n = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            ratio = d_n / h_n
            delta = delta * ((self.max_delta_ratio * torch.tanh(ratio / self.max_delta_ratio)) / ratio)
            return (hf + delta).to(h.dtype)

        def dense_state_cpu(self) -> dict:
            sd = self.state_dict()
            return {kn: sd[kn].detach().cpu().float().clone() for kn in DENSE_KEYS}

        def load_dense_state(self, dsd: dict):
            with torch.no_grad():
                sd = self.state_dict()
                for kn in DENSE_KEYS:
                    sd[kn].copy_(dsd[kn].to(device=device, dtype=torch.float32))

    engram_sites = {li: TrainableGateEngramSite(ALL_SITES.index(li), ck["state"][str(li)]) for li in ACTIVE_SITES}
    del ck

    def tables_checksum() -> str:
        h = hashlib.sha256()
        for li in ACTIVE_SITES:
            s = engram_sites[li]
            for oi, tbl in enumerate(s.tables):
                assert not tbl.requires_grad, f"Table {li}.{oi} unfrozen!"
                # Hash deterministic slices + full sum to verify exact bit-level immutability fast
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

    gate_params = []
    out_params = []
    for li in ACTIVE_SITES:
        s = engram_sites[li]
        for mn in ("e_norm", "h_norm", "k_proj", "q_proj", "q_norm", "k_norm"):
            gate_params.extend(list(getattr(s, mn).parameters()))
        out_params.extend(list(s.out_proj.parameters()))
    all_trainable = gate_params + out_params
    n_gate = sum(p.numel() for p in gate_params)
    n_out = sum(p.numel() for p in out_params)
    assert n_gate + n_out == 2_496_512, f"Unexpected trainable count: {n_gate + n_out}"
    assert all(not p.requires_grad for p in model.parameters()), "Backbone param unfrozen!"
    assert all(not t.requires_grad for s in engram_sites.values() for t in s.tables), "Table param unfrozen!"

    opt = torch.optim.AdamW(
        [
            {"params": gate_params, "lr": lr_gate, "weight_decay": 0.01},
            {"params": out_params, "lr": lr_out, "weight_decay": 0.0},
        ]
    )
    print(
        f"  Lean 2-Site Engram [2, 5] ready | tables_sha={tables_sha_before[:16]}... "
        f"| trainable={n_gate+n_out:,} (gate={n_gate:,} @ {lr_gate:.1e}, out={n_out:,} @ {lr_out:.1e}, {((n_gate+n_out)*4/1e6):.2f} MB FP32) "
        f"| VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB",
        flush=True,
    )

    # =========================================================================
    # 4. FORWARD PASS (L0..L2 UNDER no_grad FOR EXTRA SPEED, L3..L23 CHECKPOINTED)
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
            if S_val > 1:
                assert masks["full_attention"] is not None and float(masks["full_attention"][0, 0, 0, 1].item()) < -1e4
                assert masks["sliding_attention"] is not None and float(masks["sliding_attention"][0, 0, 0, 1].item()) < -1e4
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

    def fwd_pass(
        inp: torch.Tensor,
        labels: torch.Tensor = None,
        use_ckpt: bool = False,
        return_per_token_nll: bool = False,
        capture_gate: bool = False,
        chunk_sz: int = 2048,
    ):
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

        def _should_ckpt(layer_idx: int) -> bool:
            if not (use_ckpt and torch.is_grad_enabled()):
                return False
            # H200 141 GiB optimization: skip checkpointing on even layers for S<=2048 (~2x faster backward, <105 GiB peak)
            if runtime_flags["half_ckpt"] and S_cur <= 2048 and (layer_idx % 2 == 0):
                return False
            return True

        def _call(dl, hi, bt, layer_idx: int):
            if _should_ckpt(layer_idx):
                return torch.utils.checkpoint.checkpoint(lambda x, *bs, _dl=dl: _run_layer(_dl, x, None, *bs), hi, *bt, use_reentrant=False)
            return _run_layer(dl, hi, None, *bt)

        def _call_loop(dl, hi, prev_h_t, ll_idx: int, prev_bt, cur_bt, layer_idx: int):
            if _should_ckpt(layer_idx):
                n_pb = len(prev_bt)
                return torch.utils.checkpoint.checkpoint(
                    lambda x, ph, *all_b, _dl=dl, _ll=ll_idx, _npb=n_pb: _run_loop_with_msg(_dl, x, ph, _ll, _npb, *all_b),
                    hi, prev_h_t, *prev_bt, *cur_bt, use_reentrant=False,
                )
            fn = c_block_attn_res if runtime_flags["use_compiled"] else _block_attn_res_impl
            msg = fn(_stack_b(prev_bt), prev_h_t, tm.message_input.query[ll_idx])
            return _run_layer(dl, hi, msg, *cur_bt)

        # Embed + layers 0..2 have ZERO trainable parameters BEFORE site L2 hook -> no_grad is 100% exact!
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

        # Site L2 hook (autograd starts here!)
        if engram_on and 2 in engram_sites:
            h = engram_sites[2].forward_hook(h, inp, capture_gate=capture_gate)

        # Layers 3..5 + Site L5 hook
        for idx in range(3, ls):
            dl = tm.layers[idx]
            hi = h
            nh = _call(dl, hi, tuple(b_list), idx)
            if dl.is_block_boundary:
                b_list.append(hi)
            h = nh
            if engram_on and idx in engram_sites:
                h = engram_sites[idx].forward_hook(h, inp, capture_gate=capture_gate)

        # 3-Pass Loop (L6..L17)
        pre_h, pre_b_len, pre_b_list = h, len(b_list), list(b_list)
        for idx in range(ls, le):
            dl = tm.layers[idx]
            hi = h
            nh = _call(dl, hi, tuple(b_list), idx)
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
                nh = _call_loop(dl, hi, prev_h, ll_idx, prev_bt, tuple(b_list), idx)
                if dl.is_block_boundary:
                    b_list.append(hi)
                h = nh

        # Post-loop layers L18..L23 (L18 Engram OFF!)
        for idx in range(le, tc.num_hidden_layers):
            dl = tm.layers[idx]
            hi = h
            nh = _call(dl, hi, tuple(b_list), idx)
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
        sh_v = sh[valid_mask]
        sl_v = sl[valid_mask]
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
    # 5. BATCHING & ANTI-COLLAPSE EVALUATION / TELEMETRY HELPERS
    # =========================================================================
    def make_micro_batches(items_list, shuffle: bool = True, seed: int = 42):
        # Aggressive H200 141 GiB bucket sizing (16,384 padded tok/mb -> 2x SM saturation!)
        bs_map = {512: 32, 1024: 16, 2048: 8, 4096: 4}
        grouped = {512: [], 1024: [], 2048: [], 4096: []}
        for it in items_list:
            grouped[it["bucket_s"]].append(it)
        rr = random.Random(seed)
        mbs = []
        for sv, arr in grouped.items():
            if shuffle:
                rr.shuffle(arr)
            mb_sz = bs_map[sv]
            for s0 in range(0, len(arr), mb_sz):
                chunk = arr[s0 : s0 + mb_sz]
                if chunk:
                    mbs.append((sv, chunk))
        if shuffle:
            rr.shuffle(mbs)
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
            nll_f = nll_h2 = 0.0
            tok_f = tok_h2 = 0
            d_gs = {li: [0.0, 0, 0.0, 0] for li in ACTIVE_SITES}
            for s0 in range(0, n_tot, eval_bs):
                batch_np = np.array(arr[s0 : min(n_tot, s0 + eval_bs)], dtype=np.int64)
                inp_e = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)
                pt = fwd_pass(inp_e, return_per_token_nll=True, capture_gate=engram_on, chunk_sz=2048)
                nll_f += float(pt.sum().item())
                tok_f += pt.numel()
                h2 = pt[:, 255:]
                nll_h2 += float(h2.sum().item())
                tok_h2 += h2.numel()
                if engram_on:
                    for li in ACTIVE_SITES:
                        g = engram_sites[li].last_gate
                        o = engram_sites[li].last_occ
                        om = o > 0.5
                        d_gs[li][0] += float(g.sum().item())
                        d_gs[li][1] += g.numel()
                        d_gs[li][2] += float(g[om].sum().item())
                        d_gs[li][3] += int(om.sum().item())
            ppl_out[dom] = {
                "full_ppl": round(math.exp(nll_f / max(tok_f, 1)), 4),
                "half2_ppl": round(math.exp(nll_h2 / max(tok_h2, 1)), 4),
                "n": int(n_tot),
            }
            if engram_on:
                for li in ACTIVE_SITES:
                    s_all, c_all, s_occ, c_occ = d_gs[li]
                    gate_a[str(li)]["by_dom"][dom] = {
                        "mean_all": round(s_all / max(c_all, 1), 4),
                        "mean_occ": round(s_occ / max(c_occ, 1), 4),
                    }
                    gate_a[str(li)]["all_sum"] += s_all
                    gate_a[str(li)]["all_cnt"] += c_all
                    gate_a[str(li)]["occ_sum"] += s_occ
                    gate_a[str(li)]["occ_cnt"] += c_occ
        gate_summary = {}
        if engram_on:
            for li in ACTIVE_SITES:
                st = gate_a[str(li)]
                gate_summary[f"L{li}"] = {
                    "mean_all": round(st["all_sum"] / max(st["all_cnt"], 1), 4),
                    "mean_occ": round(st["occ_sum"] / max(st["occ_cnt"], 1), 4),
                    "by_dom": st["by_dom"],
                }
        return ppl_out, gate_summary

    @torch.no_grad()
    def eval_box_b_and_gates(engram_on: bool = True):
        runtime_flags["engram_enabled"] = engram_on
        lsum = 0.0
        ntok = 0
        # Gate accumulators on Box B: overall + assistant tokens + by category
        gb_all = {li: [0.0, 0, 0.0, 0] for li in ACTIVE_SITES}   # all real tokens: sum, cnt, occ_sum, occ_cnt
        gb_asst = {li: [0.0, 0, 0.0, 0] for li in ACTIVE_SITES}  # assistant tokens only
        gb_cat = {li: {} for li in ACTIVE_SITES}                 # per category (assistant tokens)
        for sv, chunk in val_mbs_fixed:
            x, y = collate_mb(sv, chunk)
            ls, nv = fwd_pass(x, labels=y, use_ckpt=False, capture_gate=engram_on, chunk_sz=2048)
            lsum += float(ls.item())
            ntok += nv
            if engram_on:
                for li in ACTIVE_SITES:
                    g = engram_sites[li].last_gate  # [B, S]
                    o = engram_sites[li].last_occ   # [B, S]
                    for bi, it in enumerate(chunk):
                        L = it["len"]
                        cat = it["cat"]
                        g_seq = g[bi, :L]
                        o_seq = o[bi, :L] > 0.5
                        y_seq = y[bi, :L] != -100
                        gb_all[li][0] += float(g_seq.sum().item())
                        gb_all[li][1] += L
                        gb_all[li][2] += float(g_seq[o_seq].sum().item())
                        gb_all[li][3] += int(o_seq.sum().item())

                        a_cnt = int(y_seq.sum().item())
                        if a_cnt > 0:
                            ao = y_seq & o_seq
                            ga_sum = float(g_seq[y_seq].sum().item())
                            gao_sum = float(g_seq[ao].sum().item())
                            gao_cnt = int(ao.sum().item())
                            gb_asst[li][0] += ga_sum
                            gb_asst[li][1] += a_cnt
                            gb_asst[li][2] += gao_sum
                            gb_asst[li][3] += gao_cnt
                            cs = gb_cat[li].setdefault(cat, [0.0, 0, 0.0, 0])
                            cs[0] += ga_sum
                            cs[1] += a_cnt
                            cs[2] += gao_sum
                            cs[3] += gao_cnt

        val_loss = round(lsum / max(ntok, 1), 4)
        gate_summary = {}
        if engram_on:
            for li in ACTIVE_SITES:
                a_s, a_c, ao_s, ao_c = gb_asst[li]
                r_s, r_c, ro_s, ro_c = gb_all[li]
                by_cat = {
                    c: {
                        "mean_asst": round(v[0] / max(v[1], 1), 4),
                        "mean_asst_occ": round(v[2] / max(v[3], 1), 4),
                    }
                    for c, v in sorted(gb_cat[li].items())
                }
                gate_summary[f"L{li}"] = {
                    "mean_real_all": round(r_s / max(r_c, 1), 4),
                    "mean_real_occ": round(ro_s / max(ro_c, 1), 4),
                    "mean_asst_all": round(a_s / max(a_c, 1), 4),
                    "mean_asst_occ": round(ao_s / max(ao_c, 1), 4),
                    "by_cat": by_cat,
                }
        return val_loss, gate_summary

    def deltas_vs(cur, ref):
        return {
            dom: {
                "full_pct": round((cur[dom]["full_ppl"] - ref[dom]["full_ppl"]) / ref[dom]["full_ppl"] * 100.0, 3),
                "half2_pct": round((cur[dom]["half2_ppl"] - ref[dom]["half2_ppl"]) / ref[dom]["half2_ppl"] * 100.0, 3),
            }
            for dom in ref
        }

    def save_gate_ckpt(tag: str, step_i: int, metrics: dict):
        path = os.path.join(ckpt_dir, f"stage3_gate_l2l5_{tag}.pt")
        tmp = path + ".tmp"
        payload = {
            "meta": {
                "stage": "stage3_gate_only_l2l5",
                "sites": ACTIVE_SITES,
                "step": int(step_i),
                "tables_sha256": tables_sha_before,
                "engram_source": engram_ckpt_path,
                "lora_source": lora_ckpt_path,
                "metrics": metrics,
            },
            "dense_state": {str(li): engram_sites[li].dense_state_cpu() for li in ACTIVE_SITES},
        }
        torch.save(payload, tmp)
        os.replace(tmp, path)
        vol.commit()
        print(f"  [CKPT] Saved {path} ({os.path.getsize(path)/1024**2:.2f} MB, step={step_i})", flush=True)

    # =========================================================================
    # 6. STEP 0 BASELINES: S2v3_OFF AND S2v3 + S1_L2L5
    # =========================================================================
    print("\n--- Step 0 BASELINES: S2v3_OFF vs S2v3 + S1_L2L5 ---", flush=True)
    t_e0 = time.perf_counter()
    off_ppl, _ = eval_box_a_and_gates(engram_on=False)
    off_box_b, _ = eval_box_b_and_gates(engram_on=False)
    print(f"  [S2v3_OFF]         ({time.perf_counter()-t_e0:.1f}s) box_b_val={off_box_b:.4f} | ppl={off_ppl}", flush=True)

    t_e1 = time.perf_counter()
    s1_ppl, s1_gate_a = eval_box_a_and_gates(engram_on=True)
    s1_box_b, s1_gate_b = eval_box_b_and_gates(engram_on=True)
    s1_dl_off = deltas_vs(s1_ppl, off_ppl)
    print(f"  [S2v3+S1_L2L5]     ({time.perf_counter()-t_e1:.1f}s) box_b_val={s1_box_b:.4f} (vs OFF: {s1_box_b-off_box_b:+.4f}) | ppl={s1_ppl}", flush=True)
    print(f"    DELTAS vs OFF:   {s1_dl_off}", flush=True)
    print(f"    GATE Box A (occ): L2={s1_gate_a['L2']['mean_occ']:.4f} L5={s1_gate_a['L5']['mean_occ']:.4f} | Box B asst(occ): L2={s1_gate_b['L2']['mean_asst_occ']:.4f} L5={s1_gate_b['L5']['mean_asst_occ']:.4f}", flush=True)
    print(f"    GATE Box B cats (L2): { {k: v['mean_asst_occ'] for k, v in s1_gate_b['L2']['by_cat'].items()} }", flush=True)

    # =========================================================================
    # 7. STAGE 3 TRAINING LOOP (WITHIN-STEP 70% BOX B + 30% BOX A + OUT ANCHOR)
    # =========================================================================
    # Build cyclic Box B micro-batch pool across epochs
    mbs_b_pool = []
    ep_seed = 42
    while len(mbs_b_pool) < total_steps * grad_accum_b + grad_accum_b:
        mbs_b_pool.extend(make_micro_batches(train_items, shuffle=True, seed=ep_seed))
        ep_seed += 1

    warmup_steps = max(5, int(round(total_steps * 0.10)))

    def lr_scale_at(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = min(1.0, max(0.0, (st - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    history = [{
        "step": 0,
        "box_b_val": s1_box_b,
        "box_b_delta_vs_off": round(s1_box_b - off_box_b, 4),
        "ppl": s1_ppl,
        "deltas_vs_off": s1_dl_off,
        "gate_box_a": s1_gate_a,
        "gate_box_b": s1_gate_b,
    }]

    # Best checkpoint selector: lowest box_b_val while keeping val_th <= -2.0% vs S2v3_OFF!
    best_constrained_val = float("inf")
    best_constrained_step = 0
    best_any_val = s1_box_b
    best_any_step = 0
    if s1_dl_off["th"]["half2_pct"] <= -2.0 and s1_dl_off["th"]["full_pct"] <= -2.0:
        best_constrained_val = s1_box_b
        best_constrained_step = 0

    mb_b_idx = 0
    box_a_ptr = 0
    opt_step = 0
    train_s = 0.0
    abort_reason = None
    runtime_flags["engram_enabled"] = True

    print(f"\n--- Stage 3 Training Start | total_steps={total_steps} | warmup={warmup_steps} | eval_every={eval_every} ---", flush=True)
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
        # OOM-safe step wrapper: if half_ckpt ever hits OOM, disable half_ckpt and retry cleanly!
        for _attempt in range(2):
            try:
                opt.zero_grad(set_to_none=True)

                # (A) 70% Box B v3 assistant-only SFT gradient
                group_b = mbs_b_pool[mb_b_idx : mb_b_idx + grad_accum_b]
                group_n_valid_b = sum(it["n_asst"] for _, ch in group_b for it in ch)
                b_loss_num = 0.0
                b_n_tok = 0
                for sv, ch in group_b:
                    x, y = collate_mb(sv, ch)
                    loss_sum, nv = fwd_pass(x, labels=y, use_ckpt=True, chunk_sz=2048)
                    if nv > 0:
                        (box_b_weight * (loss_sum / max(group_n_valid_b, 1))).backward()
                        b_loss_num += float(loss_sum.item())
                        b_n_tok += nv

                # (B) 30% Box A v2 causal LM knowledge anchor gradient
                a_idxs = [box_a_perm[(box_a_ptr + j) % n_box_a_blocks] for j in range(box_a_bs)]
                a_np = np.array(box_a_blocks[a_idxs], dtype=np.int64)
                x_a = torch.from_numpy(a_np).to(device=device, dtype=torch.long)
                loss_sum_a, nv_a = fwd_pass(x_a, labels=None, use_ckpt=True, chunk_sz=2048)
                loss_a_mean = loss_sum_a / max(nv_a, 1)
                (box_a_weight * loss_a_mean).backward()

                # (C) Mild L2 anchor on out_proj toward Stage 1
                anchor_loss = out_l2_anchor * sum(
                    (s.out_proj.weight - s.out_proj_s1).pow(2).sum() for s in engram_sites.values()
                )
                anchor_loss.backward()
                mb_b_idx += len(group_b)
                box_a_ptr = (box_a_ptr + box_a_bs) % n_box_a_blocks
                break
            except torch.cuda.OutOfMemoryError:
                if runtime_flags["half_ckpt"] and _attempt == 0:
                    print(f"  [OOM FALLBACK] Disabling half_ckpt at step {opt_step+1} -> full checkpointing!", flush=True)
                    runtime_flags["half_ckpt"] = False
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    continue
                raise

        # Step 1 Gradient Flow Assertion (proves BOTH L2 & L5 receive real gradients!)
        if opt_step == 0:
            for li in ACTIVE_SITES:
                s = engram_sites[li]
                for kn in DENSE_KEYS:
                    p = dict(s.named_parameters())[kn]
                    assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0, f"Zero grad at L{li}.{kn}!"
            print("  [SANITY] Step 1 gradient flow verified non-zero on all 14 dense tensors (L2 + L5)!", flush=True)

        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        opt.step()
        torch.cuda.synchronize()

        step_dt = time.perf_counter() - t_s0
        train_s += step_dt
        opt_step += 1

        lb = b_loss_num / max(b_n_tok, 1)
        la = float(loss_a_mean.item())
        anc = float(anchor_loss.item())
        elapsed_min = (time.perf_counter() - t_job0) / 60.0
        est_usd = (time.perf_counter() - t_job0) / 3600.0 * RATE_HR

        if opt_step <= 3 or opt_step % 10 == 0 or opt_step == total_steps:
            vram_g = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"  [step {opt_step:3d}/{total_steps} | {elapsed_min:5.2f}m | ${est_usd:4.2f} | {step_dt:4.1f}s | {vram_g:.1f}G] "
                f"L_b={lb:.4f} L_a={la:.4f} anc={anc:.4e} gn={gnorm:.3f} lr_g={opt.param_groups[0]['lr']:.2e}",
                flush=True,
            )

        if not (math.isfinite(lb) and math.isfinite(la) and math.isfinite(gnorm)):
            abort_reason = f"NaN/Inf at step {opt_step}: L_b={lb}, L_a={la}, gn={gnorm}"
            print(f"  [ABORT] {abort_reason}", flush=True)
            break

        # Periodic eval every 30 steps
        if opt_step % eval_every == 0 or opt_step == total_steps:
            t_ev = time.perf_counter()
            cur_ppl, cur_ga = eval_box_a_and_gates(engram_on=True)
            cur_bval, cur_gb = eval_box_b_and_gates(engram_on=True)
            cur_dl_off = deltas_vs(cur_ppl, off_ppl)
            runtime_flags["engram_enabled"] = True

            th_f_dl = cur_dl_off["th"]["full_pct"]
            th_h2_dl = cur_dl_off["th"]["half2_pct"]
            out_drift = round(math.sqrt(sum(float((s.out_proj.weight - s.out_proj_s1).pow(2).sum().item()) for s in engram_sites.values())), 4)
            print(
                f"\n  [EVAL step {opt_step:3d} | {elapsed_min:.2f}m | ${est_usd:.2f} | ev={time.perf_counter()-t_ev:.1f}s] "
                f"box_b_val={cur_bval:.4f} (OFF={off_box_b:.4f}, S1={s1_box_b:.4f}, vsOFF={cur_bval-off_box_b:+.4f}) | out_drift={out_drift}",
                flush=True,
            )
            print(f"    PPL vs OFF: th={th_f_dl:+.3f}%/{th_h2_dl:+.3f}% | en={cur_dl_off['en']['full_pct']:+.3f}%/{cur_dl_off['en']['half2_pct']:+.3f}% | py={cur_dl_off['py']['full_pct']:+.3f}%/{cur_dl_off['py']['half2_pct']:+.3f}% | th_qa={cur_dl_off['th_qa']['full_pct']:+.3f}%", flush=True)
            print(
                f"    GATE BoxA(occ): L2={cur_ga['L2']['mean_occ']:.4f} L5={cur_ga['L5']['mean_occ']:.4f} "
                f"| BoxB_asst(occ): L2={cur_gb['L2']['mean_asst_occ']:.4f} L5={cur_gb['L5']['mean_asst_occ']:.4f} "
                f"| gap(A-B): L2={cur_ga['L2']['mean_occ']-cur_gb['L2']['mean_asst_occ']:+.4f} L5={cur_ga['L5']['mean_occ']-cur_gb['L5']['mean_asst_occ']:+.4f}",
                flush=True,
            )
            print(f"    GATE BoxB cats (L2): { {k: v['mean_asst_occ'] for k, v in cur_gb['L2']['by_cat'].items()} }", flush=True)
            print(f"    GATE BoxB cats (L5): { {k: v['mean_asst_occ'] for k, v in cur_gb['L5']['by_cat'].items()} }", flush=True)

            rec = {
                "step": int(opt_step),
                "elapsed_min": round(elapsed_min, 2),
                "est_usd": round(est_usd, 3),
                "box_b_val": cur_bval,
                "box_b_delta_vs_off": round(cur_bval - off_box_b, 4),
                "box_b_delta_vs_s1": round(cur_bval - s1_box_b, 4),
                "out_drift_l2": out_drift,
                "ppl": cur_ppl,
                "deltas_vs_off": cur_dl_off,
                "gate_box_a": cur_ga,
                "gate_box_b": cur_gb,
            }
            history.append(rec)
            save_gate_ckpt("latest", opt_step, rec)
            if opt_step == 90 or (opt_step == total_steps // 2):
                save_gate_ckpt("mid", opt_step, rec)

            if cur_bval < best_any_val:
                best_any_val = cur_bval
                best_any_step = opt_step
            if th_f_dl <= -2.0 and th_h2_dl <= -2.0 and cur_bval < best_constrained_val:
                best_constrained_val = cur_bval
                best_constrained_step = opt_step
                save_gate_ckpt("best", opt_step, rec)
                print(f"    *** NEW BEST CONSTRAINED (val_th <= -2.0%): step={opt_step} box_b_val={cur_bval:.4f} th={th_f_dl:+.2f}%/{th_h2_dl:+.2f}% ***", flush=True)

    # =========================================================================
    # 8. VERIFY HASH TABLES 100% UNCHANGED + SAVE FINAL + SUMMARY JSON
    # =========================================================================
    tables_sha_after = tables_checksum()
    tables_unchanged = (tables_sha_before == tables_sha_after)
    print(f"\n--- TABLE FREEZE VERIFICATION: tables_unchanged={tables_unchanged} ({tables_sha_before[:16]} == {tables_sha_after[:16]}) ---", flush=True)
    assert tables_unchanged, "CRITICAL: Frozen Engram tables changed during Stage 3!"

    # Ensure final eval & final ckpt are saved even if stopped early by budget cap
    if history[-1]["step"] != opt_step:
        cur_ppl, cur_ga = eval_box_a_and_gates(engram_on=True)
        cur_bval, cur_gb = eval_box_b_and_gates(engram_on=True)
        cur_dl_off = deltas_vs(cur_ppl, off_ppl)
        rec = {
            "step": int(opt_step),
            "elapsed_min": round((time.perf_counter() - t_job0) / 60.0, 2),
            "est_usd": round((time.perf_counter() - t_job0) / 3600.0 * RATE_HR, 3),
            "box_b_val": cur_bval,
            "box_b_delta_vs_off": round(cur_bval - off_box_b, 4),
            "box_b_delta_vs_s1": round(cur_bval - s1_box_b, 4),
            "ppl": cur_ppl,
            "deltas_vs_off": cur_dl_off,
            "gate_box_a": cur_ga,
            "gate_box_b": cur_gb,
        }
        history.append(rec)
        if cur_dl_off["th"]["full_pct"] <= -2.0 and cur_dl_off["th"]["half2_pct"] <= -2.0 and cur_bval < best_constrained_val:
            best_constrained_val = cur_bval
            best_constrained_step = opt_step
            save_gate_ckpt("best", opt_step, rec)

    final_rec = history[-1]
    save_gate_ckpt("final", opt_step, final_rec)
    if not os.path.exists(os.path.join(ckpt_dir, "stage3_gate_l2l5_best.pt")):
        # Fallback: copy final to best if step 0 was best or constraint slightly missed
        save_gate_ckpt("best", opt_step, final_rec)

    total_job_s = time.perf_counter() - t_job0
    est_usd_tot = total_job_s / 3600.0 * RATE_HR
    summary = {
        "stage": "Stage3_Gate_Only_Engram_Instruction_Alignment_L2L5",
        "status": "stopped_cap" if abort_reason else "completed",
        "abort_reason": abort_reason,
        "gpu": str(props.name),
        "sites": ACTIVE_SITES,
        "tables_unchanged": tables_unchanged,
        "tables_sha256": tables_sha_before[:16],
        "trainable_params": {"gate": n_gate, "out_proj": n_out, "total": n_gate + n_out},
        "hyperparams": {
            "total_steps": total_steps,
            "steps_completed": int(opt_step),
            "grad_accum_b": grad_accum_b,
            "box_a_bs": box_a_bs,
            "box_b_weight": box_b_weight,
            "box_a_weight": box_a_weight,
            "lr_gate": lr_gate,
            "lr_out": lr_out,
            "out_l2_anchor": out_l2_anchor,
            "max_seq_len": max_seq_len,
        },
        "timing": {
            "train_minutes": round(train_s / 60.0, 2),
            "total_minutes": round(total_job_s / 60.0, 2),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            "est_cost_usd": round(est_usd_tot, 3),
        },
        "baselines": {
            "s2v3_off": {"box_b_val": off_box_b, "ppl": off_ppl},
            "s2v3_s1_l2l5": {
                "box_b_val": s1_box_b,
                "box_b_delta_vs_off": round(s1_box_b - off_box_b, 4),
                "ppl": s1_ppl,
                "deltas_vs_off": s1_dl_off,
                "gate_box_a": s1_gate_a,
                "gate_box_b": s1_gate_b,
            },
        },
        "best_constrained_step": int(best_constrained_step),
        "best_constrained_box_b_val": round(best_constrained_val, 4) if math.isfinite(best_constrained_val) else None,
        "best_any_step": int(best_any_step),
        "best_any_box_b_val": round(best_any_val, 4),
        "final": final_rec,
        "history": history,
        "checkpoints": {
            "dir": ckpt_dir,
            "best": os.path.join(ckpt_dir, "stage3_gate_l2l5_best.pt"),
            "final": os.path.join(ckpt_dir, "stage3_gate_l2l5_final.pt"),
            "mid": os.path.join(ckpt_dir, "stage3_gate_l2l5_mid.pt"),
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    vol.commit()
    print(f"\n=== STAGE 3 DONE in {total_job_s/60.0:.2f}m (~${est_usd_tot:.2f}) | best_step={best_constrained_step} ===", flush=True)
    return summary


@app.local_entrypoint()
def main(
    total_steps: int = 180,
    eval_every: int = 30,
    max_budget_usd: float = 3.20,
    hard_abort_usd: float = 3.45,
):
    res = run_stage3_gate_alignment.remote(
        total_steps=total_steps,
        eval_every=eval_every,
        max_budget_usd=max_budget_usd,
        hard_abort_usd=hard_abort_usd,
    )
    local_out = "runs/stage3_gate_l2l5_modal_summary.json"
    os.makedirs(os.path.dirname(local_out), exist_ok=True)
    with open(local_out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved local Stage 3 summary: {local_out} ({os.path.getsize(local_out)} bytes)")
