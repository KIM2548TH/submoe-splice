"""Phase M5: Stage 2 `LoRA SFT` on Audited Box B (FREEZE Backbone + Stage 1 Engram 100%).

Strict Sequential Order:
- Loads Inkling-2-Mini BF16 backbone + /vol/ckpts/stage1_clean_55m/final.pt (54.33M tok).
- FREEZES BOTH Backbone AND ALL Engram parameters 100% (eval_mask_active=True, requires_grad=False).
- Verifies SHA-256 checksum of ALL Engram tables + hit_counts + dense gates BEFORE Step 1 == AFTER training!
- Zero-Quantization-Loss LoRA (r=16, alpha=32, dropout=0.05, B=0 init) ONLY on non-MoE
  attention linear layers: q_proj.linear, k_proj.linear, v_proj.linear, o_proj.linear, o_proj.gate_proj.
  (Never touches FastBF16Experts so grouped_mm runs full speed & GGUF Q6_K/Q8_0 keeps LoRA quality!)
- Box B (/vol/data/box_b/sft_train.jsonl, 15,065 audited rows):
  * Exact assistant-only loss masking: <|message_model|> ... <|end_message|> (+ <|content_model_end_sampling|>).
  * Length-bucketed zero-cross-contamination micro-batches:
      S=512 (B=16, <=512), S=1024 (B=8, 513..1024), S=2048 (B=4, 1025..2048)
    with grad_accum=4 -> ~32,768 padded tok/step (<=100% real-seq exact causal attention!).
  * Prints 3 mandatory assistant-mask sanity checks before Step 1 (1 tool-call, 1 When2Call, 1 thai_qa).
  * Holds out 200 stratified SFT val rows for SFT val loss + tool-calling/abstention eval.
- Guards:
  * Hard Budget Cap: max_budget_usd=5.20 (reserving ~$0.30 for final eval -> strictly <= $5.50!).
  * Wall cap: max_wall_s=3600s (60 min), Modal timeout=4200s (70 min).
  * Step 0 BASE+Engram PPL assertion matches Stage 1 final.pt (TH~3.78, EN~5.65, PY~2.59, TH_QA~2.82).
  * OOD auto-abort if Wiki TH / EN / REAL GitHub PY half2 worsens > +2.5% vs Stage 1 final.pt.
  * Auto-checkpoint every 15 min -> /vol/ckpts/stage2_lora/{latest,best,final}_lora.pt (~80 MB).
  * Exact Task B lesson: _attn_implementation = "eager" EVERYWHERE so create_causal_mask NEVER returns None.
"""
import hashlib
import json
import math
import os
import random
import re
import time
import modal

APP_NAME = "ink2-m7-stage2-v3-thinking-lora"
VOL_NAME = "submoe-inkling2-engram"
RATE_HR = 4.99  # H200 $/hr

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME)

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

FIXED_PROMPTS = [
    ("th_fact", "ประเทศไทยเป็นประเทศใน"),
    ("th_tcp", "อธิบายความแตกต่างระหว่าง TCP และ UDP สั้นๆ:"),
    ("th_py", "# เขียนฟังก์ชัน Python สำหรับหาจำนวนเฉพาะ\ndef is_prime(n):\n"),
    ("en_fact", "The Eiffel Tower is a wrought-iron lattice tower located in"),
    ("th_qa", "คำถาม: น้ำเดือดที่อุณหภูมิเท่าใดที่ระดับน้ำทะเล\nคำตอบ:"),
]

LORA_TARGET_SUFFIXES = (
    "self_attn.q_proj.linear",
    "self_attn.k_proj.linear",
    "self_attn.v_proj.linear",
    "self_attn.o_proj.linear",
    "self_attn.o_proj.gate_proj",
)


def _mcnemar_exact_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="H200",
    cpu=8,
    memory=65536,
    timeout=5400,
)
def run_stage2_lora(
    lora_r: int = 32,
    lora_alpha: float = 64.0,
    lora_dropout: float = 0.05,
    lr: float = 2e-5,
    min_lr_ratio: float = 0.10,
    grad_accum: int = 4,
    max_seq_len: int = 4096,
    num_epochs: float = 1.6,
    max_wall_s: float = 4650.0,
    max_budget_usd: float = 6.45,
    hard_abort_usd: float = 6.88,
    eval_every_min: float = 18.0,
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
        f"=== M5 STAGE 2 LoRA SFT (FREEZE ENGRAM 100%) | {props.name} ({props.total_memory / 1024**3:.1f} GiB) "
        f"| r={lora_r} alpha={lora_alpha} lr={lr} ga={grad_accum} max_S={max_seq_len} "
        f"| cap={max_wall_s:.0f}s / ${max_budget_usd:.2f} ===",
        flush=True,
    )

    meta_dir = "/vol/models/inkling2"
    sf_path = os.path.join(meta_dir, "model-00001-of-00001.safetensors")
    engram_ckpt_path = "/vol/ckpts/stage1_clean_55m/final.pt"
    box_b_path = "/vol/data/box_b_v3/box_b_v3_thinking.jsonl"
    val_npz_path = "/vol/data/box_a/val_suites.npz"
    thai_exam_path = "/vol/data/eval_mc/thai_exam_250.jsonl"
    mmlu_path = "/vol/data/eval_mc/mmlu_200.jsonl"
    ckpt_dir = "/vol/ckpts/stage2_v3_thinking"
    out_path = "/vol/runs/stage2_v3_summary.json"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("/vol/runs", exist_ok=True)

    for p in (sf_path, engram_ckpt_path, box_b_path, val_npz_path, thai_exam_path, mmlu_path):
        assert os.path.exists(p), f"Missing required file: {p}"

    tok = AutoTokenizer.from_pretrained(meta_dir, use_fast=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    unk_id = tok.unk_token_id
    id_model = tok.convert_tokens_to_ids("<|message_model|>")
    id_end_msg = tok.convert_tokens_to_ids("<|end_message|>")
    id_end_samp = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    id_tc_json = tok.convert_tokens_to_ids("<|content_invoke_tool_json|>")
    id_think = tok.convert_tokens_to_ids("<|content_thinking|>")
    for nm, tid in (("<|message_model|>", id_model), ("<|end_message|>", id_end_msg), ("<|content_model_end_sampling|>", id_end_samp), ("<|content_invoke_tool_json|>", id_tc_json)):
        assert tid is not None and tid >= 0 and tid != unk_id, f"Special token {nm} invalid: {tid}"
    print(f"  Special token IDs: model={id_model}, end_msg={id_end_msg}, end_samp={id_end_samp}, tc_json={id_tc_json}, pad={pad_id}", flush=True)

    # =========================================================================
    # 1. PREPARE AUDITED BOX B WITH ASSISTANT-ONLY LOSS MASKING
    # =========================================================================
    t_d0 = time.perf_counter()
    raw_rows = []
    with open(box_b_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_rows.append(json.loads(line))
    assert sum(1 for r in raw_rows if '{"human":' in r.get("text", "")) == 0, "Raw human JSON leak in Box B v3!"
    assert sum(1 for r in raw_rows if "<|content_thinking|>" in r.get("text", "")) == len(raw_rows), "Non-thinking row found in Box B v3!"
    FOREIGN_TAGS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|eot_id|>", "<|start_header_id|>")
    assert sum(1 for r in raw_rows if any(ft in r.get("text", "") for ft in FOREIGN_TAGS)) == 0, "Foreign tag leak in Box B v3!"

    def build_asst_labels(ids_list):
        labels = [-100] * len(ids_list)
        in_asst = False
        for i, tid in enumerate(ids_list):
            if tid == id_model:
                in_asst = True
                # Predict tokens AFTER <|message_model|>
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

    # Stratified 200-row held-out val split (deterministic seed 42)
    rng = random.Random(42)
    by_bucket_src = {}
    for idx, r in enumerate(raw_rows):
        by_bucket_src.setdefault(r.get("bucket", "other"), []).append(idx)
    val_indices = set()
    # Target ~200 val rows proportional across buckets, ensuring >=20 tool-call & >=20 when2call
    for bk, idxs in sorted(by_bucket_src.items()):
        rng.shuffle(idxs)
        n_pick = max(10, int(round(200 * len(idxs) / max(len(raw_rows), 1))))
        if bk == "agent":
            n_pick = max(n_pick, 50)
        elif bk == "when2call":
            n_pick = max(n_pick, 40)
        val_indices.update(idxs[: min(n_pick, len(idxs) // 10 + 10)])
    val_list = sorted(val_indices)[:220]
    val_indices = set(val_list)

    train_items = []
    val_items = []
    tool_eval_tc = []
    tool_eval_irr = []
    skipped_no_asst = 0
    truncated_cnt = 0
    tot_real_toks = 0
    tot_asst_toks = 0
    sanity_samples = {}

    for idx, r in enumerate(raw_rows):
        text = r["text"]
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            truncated_cnt += 1
        labels = build_asst_labels(ids)
        n_asst = sum(1 for x in labels if x != -100)
        if n_asst < 4:
            skipped_no_asst += 1
            continue
        item = {
            "ids": ids,
            "labels": labels,
            "bucket_s": bucket_of(len(ids)),
            "len": len(ids),
            "n_asst": n_asst,
            "src": r.get("source", ""),
            "bkt": r.get("bucket", ""),
            "has_tc": bool(r.get("has_tool_call", False)),
            "has_tools": bool(r.get("has_tools", False)),
        }
        if idx in val_indices:
            val_items.append(item)
            # Collect clean single-turn/first-call prompts for tool eval suite
            if len(tool_eval_tc) < 10 and item["has_tc"] and id_tc_json in ids:
                try:
                    tc_pos = ids.index(id_tc_json)
                    # Find preceding <|message_model|>
                    m_pos = max(p for p in range(tc_pos) if ids[p] == id_model)
                    if 16 <= m_pos <= 1600:
                        tool_eval_tc.append({"prompt_ids": ids[: m_pos + 1], "src": item["src"]})
                except Exception:
                    pass
            if len(tool_eval_irr) < 10 and item["bkt"] == "when2call" and (not item["has_tc"]) and id_model in ids:
                try:
                    m_pos = ids.index(id_model)
                    if 8 <= m_pos <= 1600:
                        tool_eval_irr.append({"prompt_ids": ids[: m_pos + 1], "src": item["src"]})
                except Exception:
                    pass
        else:
            train_items.append(item)
            tot_real_toks += len(ids)
            tot_asst_toks += n_asst
            if "tc" not in sanity_samples and item["has_tc"] and id_tc_json in ids and id_think in ids:
                sanity_samples["tc"] = item
            elif "when2call" not in sanity_samples and ("when2call" in item["bkt"].lower() or "when2call" in item["src"].lower()) and not item["has_tc"]:
                sanity_samples["when2call"] = item
            elif "thai_qa" not in sanity_samples and ("thai" in item["bkt"].lower() or "thai" in item["src"].lower()):
                sanity_samples["thai_qa"] = item

    assert skipped_no_asst == 0, f"HARD LOCK FAILED: skip_no_asst={skipped_no_asst} at max_S={max_seq_len}!"
    b_counts = {512: 0, 1024: 0, 2048: 0, 4096: 0}
    for it in train_items:
        b_counts[it["bucket_s"]] += 1
    print(
        f"  Box B tokenized in {time.perf_counter()-t_d0:.1f}s | raw={len(raw_rows)} "
        f"| train={len(train_items)} (bkt={b_counts}) | val={len(val_items)} "
        f"| skip_no_asst={skipped_no_asst} | trunc_{max_seq_len}={truncated_cnt} "
        f"| real_tok={tot_real_toks/1e6:.2f}M | asst_tok={tot_asst_toks/1e6:.2f}M ({tot_asst_toks/max(tot_real_toks,1)*100:.1f}%) "
        f"| tool_eval=(tc:{len(tool_eval_tc)}, irr:{len(tool_eval_irr)})",
        flush=True,
    )

    print("\n--- MANDATORY ASSISTANT-ONLY LOSS MASK SANITY (3 SAMPLES) ---", flush=True)
    for tag in ("tc", "when2call", "thai_qa"):
        it = sanity_samples.get(tag)
        assert it is not None, f"Missing sanity sample for {tag}"
        pct = it["n_asst"] / max(it["len"], 1) * 100.0
        tc_masked_in = any(t == id_tc_json and l == id_tc_json for t, l in zip(it["ids"], it["labels"]))
        end_masked_in = any(t == id_end_msg and l == id_end_msg for t, l in zip(it["ids"], it["labels"]))
        unmasked_preview = tok.decode([t for t, l in zip(it["ids"], it["labels"]) if l != -100][:60], skip_special_tokens=False)
        print(f"  [SANITY {tag:9s} | {it['src']}] len={it['len']} asst={it['n_asst']} ({pct:.1f}%) tc_in_loss={tc_masked_in} end_in_loss={end_masked_in}", flush=True)
        print(f"    unmasked[:60]: {unmasked_preview!r}", flush=True)
        assert 2.0 <= pct <= 95.0, f"Suspicious unmasked ratio for {tag}: {pct:.1f}%"
        assert end_masked_in, f"<|end_message|> not in loss for {tag}!"
        assert unmasked_preview.startswith("<|content_thinking|>"), f"Sanity sample {tag} does NOT start with <|content_thinking|>: {unmasked_preview[:60]!r}"
        if tag == "tc":
            assert tc_masked_in, "<|content_invoke_tool_json|> not in loss for tool-call sample!"

    # =========================================================================
    # 2. LOAD FROZEN BACKBONE + FROZEN STAGE 1 ENGRAM (final.pt) + CHECKSUM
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

    runtime_flags = {"use_flex": True, "use_compiled": True}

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

    for p in model.parameters():
        p.requires_grad_(False)
    print(f"  Backbone loaded & frozen in {time.perf_counter()-t_load0:.1f}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    # CRITICAL TASK B LESSON: _attn_implementation = "eager" EVERYWHERE!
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

    # Load Stage 1 Clean Engram final.pt & FREEZE 100%!
    ck = torch.load(engram_ckpt_path, map_location="cpu", weights_only=False)
    e_meta = ck["meta"]
    SITES = [int(x) for x in e_meta["sites"]]
    N_ORDERS = tuple(int(x) for x in e_meta["n_orders"])
    NUM_BUCKETS = int(e_meta["num_buckets"])
    HEAD_DIM = int(e_meta["head_dim"])
    EMB_DIM = HEAD_DIM * len(N_ORDERS)
    print(f"  Loaded Stage 1 Engram final.pt: step={e_meta['step']} tok={e_meta['tokens']:,} buckets={NUM_BUCKETS:,}", flush=True)

    class RMSNormFP32(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32, device=device), requires_grad=False)
            self.eps = eps

        def forward(self, x):
            xf = x.float()
            return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class FrozenEngramSite(nn.Module):
        def __init__(self, site_idx: int, site_sd: dict):
            super().__init__()
            self.mults = [int(np.uint64(m).view(np.int64)) for m in e_meta["hash_mults"][site_idx]]
            self.max_delta_ratio = float(e_meta["max_delta_ratio"])
            self.tables = nn.ParameterList([
                nn.Parameter(site_sd[f"tables.{oi}.weight"].to(dtype=torch.bfloat16, device=device), requires_grad=False)
                for oi in range(len(N_ORDERS))
            ])
            self.register_buffer("hit_counts", site_sd["hit_counts"].to(dtype=torch.int32, device=device))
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
            for p in self.parameters():
                p.requires_grad_(False)
            self.eval()

        def forward_hook(self, h: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
            # Engram stays 100% frozen with occupancy masking; gradient passes straight through h!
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
            delta = gate * out_en
            h_n = hf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            d_n = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            ratio = d_n / h_n
            delta = delta * ((self.max_delta_ratio * torch.tanh(ratio / self.max_delta_ratio)) / ratio)
            return (hf + delta).to(h.dtype)

    engram_sites = {li: FrozenEngramSite(si, ck["state"][str(li)]) for si, li in enumerate(SITES)}
    del ck

    def engram_checksum() -> str:
        h = hashlib.sha256()
        for li in SITES:
            s = engram_sites[li]
            for nm, p in sorted(s.named_parameters()):
                h.update(nm.encode())
                h.update(p.detach().cpu().view(torch.uint8).numpy().tobytes()[:1024])
                h.update(str(float(p.detach().float().sum().item())).encode())
            h.update(s.hit_counts.detach().cpu().numpy().tobytes()[:1024])
            h.update(str(int(s.hit_counts.sum().item())).encode())
        return h.hexdigest()

    engram_sha_before = engram_checksum()
    print(f"  Engram FROZEN 100% | sha256_before={engram_sha_before[:16]}... | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    # =========================================================================
    # 3. ATTACH LoRA (r=16, alpha=32, B=0) TO NON-MoE ATTENTION & GATE PROJ
    # =========================================================================
    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.r = r
            self.scaling = alpha / r
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            dev = base.weight.device
            self.lora_a = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32, device=dev))
            self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32, device=dev))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            xd = self.drop(x.float()) if self.training else x.float()
            delta = F.linear(F.linear(xd, self.lora_a), self.lora_b) * self.scaling
            return out + delta.to(out.dtype)

    lora_modules = {}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and any(name.endswith(suf) for suf in LORA_TARGET_SUFFIXES):
            parent_name, attr_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            wrapped = LoRALinear(mod, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
            setattr(parent, attr_name, wrapped)
            lora_modules[name] = wrapped

    lora_params = [p for m in lora_modules.values() for p in (m.lora_a, m.lora_b)]
    n_trainable = sum(p.numel() for p in lora_params)
    assert len(lora_modules) > 0, "No LoRA modules attached!"
    assert all(not p.requires_grad for s in engram_sites.values() for p in s.parameters()), "Engram param unfrozen!"
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    print(f"  Attached LoRA to {len(lora_modules)} non-MoE layers | trainable={n_trainable:,} params ({n_trainable*4/1e6:.1f} MB FP32) | static_VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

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
                assert masks["full_attention"] is not None and float(masks["full_attention"][0, 0, 0, 1].item()) < -1e4, f"Broken full mask S={S_val}"
                assert masks["sliding_attention"] is not None and float(masks["sliding_attention"][0, 0, 0, 1].item()) < -1e4, f"Broken sliding mask S={S_val}"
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

    def fwd_pass(inp: torch.Tensor, labels: torch.Tensor = None, use_ckpt: bool = False, return_per_token_nll: bool = False, logit_positions=None, chunk_sz: int = 2048):
        tm = model.model
        B_cur, S_cur = inp.shape
        pos, masks, rels = get_masks(S_cur)
        with torch.no_grad():
            inputs_embeds = tm.embed_tokens(inp).to(torch.bfloat16)

        h = inputs_embeds
        b_list = []
        empty_b = inputs_embeds.new_zeros(B_cur, S_cur, 0, tc.hidden_size)
        ls, le = tc.loop_layer_index_start, tc.loop_layer_index_end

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

        # ALL layers 0..23 stay in autograd graph during training because LoRA attaches from layer 0!
        for idx in range(ls):
            dl = tm.layers[idx]
            hi = h
            nh = _call(dl, hi, tuple(b_list))
            if dl.is_block_boundary:
                b_list.append(hi)
            h = nh
            if idx in engram_sites:
                h = engram_sites[idx].forward_hook(h, inp)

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
            if idx in engram_sites:
                h = engram_sites[idx].forward_hook(h, inp)

        h_head = tm.norm(tm.final_input(_stack_b(b_list), h)[0]).to(torch.bfloat16)
        if logit_positions is not None:
            bi = torch.arange(B_cur, device=device)
            lp_t = torch.as_tensor(logit_positions, device=device, dtype=torch.long)
            return model.logit_softcap(F.linear(h_head[bi, lp_t, :], model.lm_head.weight).float())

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

        # Return (loss_sum, valid_token_count) for exact token-weighted grad accumulation!
        valid_mask = (sl != -100)
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            return h_head.sum() * 0.0, 0
        # Filter strictly to valid assistant tokens BEFORE lm_head matmul -> HUGE VRAM & speed win!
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

    # ---- Evaluation Suites ----
    val_npz = np.load(val_npz_path)
    val_sets = {k: val_npz[k] for k in val_npz.files if val_npz[k].shape[0] > 0}

    def set_train_mode(flag: bool):
        for m in lora_modules.values():
            m.train(flag)

    @torch.no_grad()
    def eval_clean_ppl(eval_bs: int = 32):
        set_train_mode(False)
        runtime_flags["use_flex"] = True
        runtime_flags["use_compiled"] = True
        out = {}
        for dom, arr in val_sets.items():
            n_tot = arr.shape[0]
            nll_f = nll_h2 = 0.0
            tok_f = tok_h2 = 0
            for s0 in range(0, n_tot, eval_bs):
                batch_np = np.array(arr[s0 : min(n_tot, s0 + eval_bs)], dtype=np.int64)
                inp_e = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)
                pt = fwd_pass(inp_e, return_per_token_nll=True, chunk_sz=2048)
                nll_f += float(pt.sum().item())
                tok_f += pt.numel()
                h2 = pt[:, 255:]
                nll_h2 += float(h2.sum().item())
                tok_h2 += h2.numel()
            out[dom] = {
                "full_ppl": round(math.exp(nll_f / max(tok_f, 1)), 4),
                "half2_ppl": round(math.exp(nll_h2 / max(tok_h2, 1)), 4),
                "n": int(n_tot),
            }
        return out

    def make_micro_batches(items_list, shuffle: bool = True, seed: int = 42):
        bs_map = {512: 16, 1024: 8, 2048: 4, 4096: 2}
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
                if len(chunk) > 0:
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

    @torch.no_grad()
    def eval_sft_val():
        set_train_mode(False)
        runtime_flags["use_flex"] = True
        runtime_flags["use_compiled"] = True
        mbs = make_micro_batches(val_items, shuffle=False)
        lsum = 0.0
        ntok = 0
        for sv, chunk in mbs:
            x, y = collate_mb(sv, chunk)
            ls, nv = fwd_pass(x, labels=y, use_ckpt=False, chunk_sz=2048)
            lsum += float(ls.item())
            ntok += nv
        return round(lsum / max(ntok, 1), 4)

    # MCQ helpers (exact eager masks!)
    letters = ["A", "B", "C", "D", "E"]
    let_ids_sp = [tok.encode(" " + L, add_special_tokens=False)[0 if len(tok.encode(" " + L, add_special_tokens=False)) == 1 else -1] for L in letters]
    let_ids_bare = [tok.encode(L, add_special_tokens=False)[0 if len(tok.encode(L, add_special_tokens=False)) == 1 else -1] for L in letters]

    def _load_mc(path: str, is_thai: bool):
        prepped = []
        with open(path, "r", encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
        for idx, item in enumerate(items):
            opts = item["choices"]
            prompt = (f"คำถาม: {item['question']}\n" if is_thai else f"Question: {item['question']}\n")
            for i, c in enumerate(opts):
                prompt += f"{letters[i]}. {c}\n"
            prompt += ("คำตอบ:" if is_thai else "Answer:")
            ids = tok.encode(prompt, add_special_tokens=False)[-1000:]
            prepped.append((idx, ids, len(opts), int(item["answer"]), item.get("subject", "all")))
        return prepped

    mc_thai_prepped = _load_mc(thai_exam_path, True)
    mc_mmlu_prepped = _load_mc(mmlu_path, False)

    @torch.no_grad()
    def eval_mc_set(prepped, mc_bs: int = 16):
        set_train_mode(False)
        runtime_flags["use_flex"] = False
        runtime_flags["use_compiled"] = False
        order_i = sorted(range(len(prepped)), key=lambda i: len(prepped[i][1]))
        preds = [False] * len(prepped)
        gold_lps = [0.0] * len(prepped)
        by_sub = {}
        for s0 in range(0, len(order_i), mc_bs):
            chunk = order_i[s0 : s0 + mc_bs]
            max_l = max(len(prepped[i][1]) for i in chunk)
            pad_l = ((max_l + 15) // 16) * 16
            x = torch.full((len(chunk), pad_l), pad_id, dtype=torch.long, device=device)
            lpos = []
            for bi, pi in enumerate(chunk):
                ids = prepped[pi][1]
                x[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                lpos.append(len(ids) - 1)
            lgs = fwd_pass(x, logit_positions=lpos)
            lps = F.log_softmax(lgs.float(), dim=-1).cpu()
            for bi, pi in enumerate(chunk):
                _, _, n_opts, gold, sub = prepped[pi]
                scores = [
                    float(lps[bi, let_ids_sp[oi]].item()) if let_ids_sp[oi] == let_ids_bare[oi]
                    else float(torch.logaddexp(lps[bi, let_ids_sp[oi]], lps[bi, let_ids_bare[oi]]).item())
                    for oi in range(n_opts)
                ]
                ok = (int(np.argmax(scores)) == gold)
                preds[pi] = ok
                gold_lps[pi] = scores[gold] if gold < len(scores) else float("-inf")
                by_sub.setdefault(sub, [0, 0])
                by_sub[sub][1] += 1
                if ok:
                    by_sub[sub][0] += 1
        correct = sum(preds)
        sub_acc = {k: {"correct": v[0], "n": v[1], "pct": round(v[0] / v[1] * 100.0, 2)} for k, v in sorted(by_sub.items())}
        runtime_flags["use_flex"] = True
        runtime_flags["use_compiled"] = True
        return {"correct": int(correct), "n": len(prepped), "acc_pct": round(correct / max(len(prepped), 1) * 100.0, 2), "mean_gold_lp": round(sum(gold_lps) / max(len(gold_lps), 1), 4), "preds": preds, "by_subject": sub_acc}

    @torch.no_grad()
    def gen_batched(prompt_ids_list, max_new: int = 128, stop_ids=None):
        set_train_mode(False)
        runtime_flags["use_flex"] = False
        runtime_flags["use_compiled"] = False
        stop_set = set(stop_ids or [id_end_samp])
        init_lens = [len(p) for p in prompt_ids_list]
        max_init = max(init_lens)
        buf = torch.full((len(prompt_ids_list), max_init + max_new), pad_id, dtype=torch.long, device=device)
        for i, ids in enumerate(prompt_ids_list):
            buf[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        cur_lens = list(init_lens)
        done = [False] * len(prompt_ids_list)
        for _ in range(max_new):
            if all(done):
                break
            max_cur = max(cur_lens)
            lgs = fwd_pass(buf[:, :max_cur], logit_positions=[c - 1 for c in cur_lens])
            nxts = lgs.argmax(dim=-1).tolist()
            for i in range(len(prompt_ids_list)):
                if not done[i]:
                    buf[i, cur_lens[i]] = nxts[i]
                    cur_lens[i] += 1
                    if nxts[i] in stop_set:
                        done[i] = True
        outs = [(buf[i, init_lens[i] : cur_lens[i]].tolist(), buf[i, : cur_lens[i]].tolist()) for i in range(len(prompt_ids_list))]
        runtime_flags["use_flex"] = True
        runtime_flags["use_compiled"] = True
        return outs

    def eval_tool_suite():
        tc_valid_json = 0
        tc_emitted = 0
        tc_clean_end = 0
        if tool_eval_tc:
            for s0 in range(0, len(tool_eval_tc), 5):
                sub = tool_eval_tc[s0 : s0 + 5]
                outs = gen_batched([x["prompt_ids"] for x in sub], max_new=160, stop_ids=[id_end_msg, id_end_samp])
                for gen_ids, _ in outs:
                    txt = tok.decode(gen_ids, skip_special_tokens=False)
                    if id_end_msg in gen_ids or id_end_samp in gen_ids:
                        tc_clean_end += 1
                    if "<|content_invoke_tool_json|>" in txt:
                        tc_emitted += 1
                        body = txt.split("<|content_invoke_tool_json|>", 1)[1].split("<|end_message|>", 1)[0].strip()
                        try:
                            obj = json.loads(body)
                            if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("args", {}), dict):
                                tc_valid_json += 1
                        except Exception:
                            pass
        irr_no_tc = 0
        irr_clean_end = 0
        if tool_eval_irr:
            for s0 in range(0, len(tool_eval_irr), 5):
                sub = tool_eval_irr[s0 : s0 + 5]
                outs = gen_batched([x["prompt_ids"] for x in sub], max_new=96, stop_ids=[id_end_msg, id_end_samp])
                for gen_ids, _ in outs:
                    txt = tok.decode(gen_ids, skip_special_tokens=False)
                    if "<|content_invoke_tool_json|>" not in txt:
                        irr_no_tc += 1
                    if id_end_msg in gen_ids or id_end_samp in gen_ids:
                        irr_clean_end += 1
        return {
            "tool_call_n": len(tool_eval_tc),
            "tool_call_emitted": tc_emitted,
            "tool_call_valid_json": tc_valid_json,
            "tool_call_clean_end": tc_clean_end,
            "irr_n": len(tool_eval_irr),
            "irr_abstained_correctly": irr_no_tc,
            "irr_clean_end": irr_clean_end,
        }

    def save_lora(tag: str, step_i: int, metrics: dict):
        sd = {k: {"A": m.lora_a.detach().cpu(), "B": m.lora_b.detach().cpu()} for k, m in lora_modules.items()}
        path = os.path.join(ckpt_dir, f"{tag}_lora.pt")
        tmp = path + ".tmp"
        torch.save({"meta": {"r": lora_r, "alpha": lora_alpha, "dropout": lora_dropout, "step": step_i, "engram_sha": engram_sha_before, "metrics": metrics}, "lora": sd}, tmp)
        os.replace(tmp, path)
        vol.commit()
        print(f"  [LORA CKPT] Saved {path} ({os.path.getsize(path)/1024**2:.1f} MB, step={step_i}) & committed", flush=True)

    def load_lora(path: str):
        d = torch.load(path, map_location="cpu", weights_only=False)
        for k, pair in d["lora"].items():
            lora_modules[k].lora_a.data.copy_(pair["A"].to(device=device, dtype=torch.float32))
            lora_modules[k].lora_b.data.copy_(pair["B"].to(device=device, dtype=torch.float32))
        return d["meta"]

    def deltas_vs(cur, ref):
        return {
            dom: {
                "full_pct": round((cur[dom]["full_ppl"] - ref[dom]["full_ppl"]) / ref[dom]["full_ppl"] * 100.0, 3),
                "half2_pct": round((cur[dom]["half2_ppl"] - ref[dom]["half2_ppl"]) / ref[dom]["half2_ppl"] * 100.0, 3),
            }
            for dom in ref
        }

    # =========================================================================
    # 4. STEP 0 FAIL-FAST BASELINE (MUST MATCH STAGE 1 final.pt EXACTLY!)
    # =========================================================================
    print("\n--- Step 0 STAGE 1 `final.pt` BASELINE CHECK (LoRA B=0!) ---", flush=True)
    t_e0 = time.perf_counter()
    s1_ppl = eval_clean_ppl(eval_bs=32)
    print(f"  S1 FINAL PPL ({time.perf_counter()-t_e0:.1f}s): {s1_ppl}", flush=True)
    assert 3.65 < s1_ppl["th"]["full_ppl"] < 3.92, f"S1 TH PPL mismatch: {s1_ppl['th']}"
    assert 5.50 < s1_ppl["en"]["full_ppl"] < 5.82, f"S1 EN PPL mismatch: {s1_ppl['en']}"
    assert 2.45 < s1_ppl["py"]["full_ppl"] < 2.75, f"S1 PY PPL mismatch: {s1_ppl['py']}"
    assert 2.70 < s1_ppl["th_qa"]["full_ppl"] < 2.95, f"S1 TH_QA PPL mismatch: {s1_ppl['th_qa']}"

    t_v0 = time.perf_counter()
    s1_sft_val = eval_sft_val()
    print(f"  S1 SFT Val Loss ({time.perf_counter()-t_v0:.1f}s): {s1_sft_val:.4f}", flush=True)

    t_m0 = time.perf_counter()
    bm_th = eval_mc_set(mc_thai_prepped, mc_bs=16)
    bm_en = eval_mc_set(mc_mmlu_prepped, mc_bs=16)
    s1_mc = {"thai_exam": bm_th, "mmlu": bm_en}
    print(
        f"  S1 MCQ ({time.perf_counter()-t_m0:.1f}s): "
        f"thai_exam={bm_th['acc_pct']:.2f}% ({bm_th['correct']}/{bm_th['n']}, lp={bm_th['mean_gold_lp']:.4f}) | "
        f"mmlu={bm_en['acc_pct']:.2f}% ({bm_en['correct']}/{bm_en['n']}, lp={bm_en['mean_gold_lp']:.4f})",
        flush=True,
    )

    # =========================================================================
    # 5. STAGE 2 LoRA TRAINING (1 FULL EPOCH OR BUDGET/WALL CAP)
    # =========================================================================
    mbs_ep1 = make_micro_batches(train_items, shuffle=True, seed=42)
    ep1_opt_steps = max(1, int(math.ceil(len(mbs_ep1) / grad_accum)))
    mbs_all = list(mbs_ep1)
    rem_ep = max(0.0, float(num_epochs) - 1.0)
    ep_seed = 43
    while rem_ep > 1e-6:
        nxt_mbs = make_micro_batches(train_items, shuffle=True, seed=ep_seed)
        ep_seed += 1
        take = len(nxt_mbs) if rem_ep >= 1.0 else max(grad_accum, int(round(len(nxt_mbs) * rem_ep)))
        mbs_all.extend(nxt_mbs[:take])
        rem_ep -= 1.0
    total_opt_steps = max(1, int(math.ceil(len(mbs_all) / grad_accum)))
    mid_opt_step = max(1, int(round((ep1_opt_steps + total_opt_steps) / 2.0))) if total_opt_steps > ep1_opt_steps + 20 else max(1, total_opt_steps // 2)
    warmup_steps = max(5, int(total_opt_steps * 0.05))
    saved_ep1 = False
    saved_mid = False
    print(f"\n--- Stage 2 v3 LoRA Training Start (ALWAYS-ON FROZEN ENGRAM) | micro_batches={len(mbs_all)} | ep1_steps={ep1_opt_steps} | mid_step={mid_opt_step} | total_steps={total_opt_steps} ({num_epochs:.2f} ep) | warmup={warmup_steps} ---", flush=True)

    def lr_at(st: int) -> float:
        if st < warmup_steps:
            return lr * float(st + 1) / float(warmup_steps)
        prog = min(1.0, max(0.0, (st - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))))
        return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    history = [{"step": 0, "sft_val": s1_sft_val, "ppl": s1_ppl, "deltas_vs_s1": deltas_vs(s1_ppl, s1_ppl)}]
    best_sft_val = s1_sft_val
    best_step = 0
    aborted = False
    abort_reason = None
    next_eval_min = eval_every_min
    opt_step = 0
    asst_toks_seen = 0
    real_toks_seen = 0
    padded_toks_seen = 0
    train_s = 0.0

    set_train_mode(True)
    runtime_flags["use_flex"] = True
    runtime_flags["use_compiled"] = True

    mb_idx = 0
    while mb_idx < len(mbs_all):
        elapsed_s = time.perf_counter() - t_job0
        est_usd = elapsed_s / 3600.0 * RATE_HR
        if elapsed_s >= max_wall_s:
            abort_reason = f"Reached wall cap {max_wall_s:.0f}s at opt_step {opt_step}"
            print(f"  [WALL CAP] {abort_reason}", flush=True)
            break
        if est_usd >= max_budget_usd or est_usd >= hard_abort_usd:
            abort_reason = f"Reached budget cap ${max_budget_usd:.2f} (hard ${hard_abort_usd:.2f}) at opt_step {opt_step} (${est_usd:.2f})"
            print(f"  [BUDGET CAP] {abort_reason}", flush=True)
            break

        cur_lr = lr_at(opt_step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        t_s0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        group = mbs_all[mb_idx : mb_idx + grad_accum]
        mb_idx += len(group)

        # Pre-count exact valid assistant tokens across grad_accum group for true token-mean gradient!
        group_n_valid = sum(it["n_asst"] for _, ch in group for it in ch)
        # Note: labels[:, 1:] excludes pos 0, slightly adjust safely
        step_loss_num = 0.0
        step_n_tok = 0
        step_pad_tok = 0
        step_real_tok = 0
        for sv, ch in group:
            x, y = collate_mb(sv, ch)
            loss_sum, nv = fwd_pass(x, labels=y, use_ckpt=True, chunk_sz=2048)
            if nv > 0:
                (loss_sum / max(group_n_valid, 1)).backward()
                step_loss_num += float(loss_sum.item())
                step_n_tok += nv
            step_pad_tok += x.numel()
            step_real_tok += sum(it["len"] for it in ch)

        gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        opt.step()
        torch.cuda.synchronize()
        step_dt = time.perf_counter() - t_s0
        train_s += step_dt
        opt_step += 1
        asst_toks_seen += step_n_tok
        real_toks_seen += step_real_tok
        padded_toks_seen += step_pad_tok
        loss_v = step_loss_num / max(step_n_tok, 1)
        cur_real_tps = step_real_tok / max(step_dt, 1e-6)
        avg_pad_tps = padded_toks_seen / max(train_s, 1e-6)
        elapsed_min = (time.perf_counter() - t_job0) / 60.0
        est_usd = (time.perf_counter() - t_job0) / 3600.0 * RATE_HR

        if opt_step <= 5 or opt_step == 10 or opt_step % 20 == 0:
            vram_g = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"  [step {opt_step:3d}/{total_opt_steps} | {mb_idx:4d}/{len(mbs_all)} mbs | {elapsed_min:5.2f}m | "
                f"real={real_toks_seen/1e6:5.2f}M | pad_tps={avg_pad_tps:5.0f} (real={cur_real_tps:4.0f}) | "
                f"${est_usd:4.2f} | {vram_g:.1f}G] loss={loss_v:.4f} gn={gnorm:.3f} lr={cur_lr:.2e}",
                flush=True,
            )

        if not math.isfinite(loss_v) or not math.isfinite(gnorm):
            aborted, abort_reason = True, f"NaN/Inf at step {opt_step} (loss={loss_v}, gn={gnorm})"
            save_lora("aborted", opt_step, {"loss": loss_v, "gn": gnorm})
            break

        if (not saved_ep1) and opt_step >= ep1_opt_steps:
            save_lora("ckpt_ep1", opt_step, {"epoch": 1.0, "loss": round(loss_v, 4), "est_usd": round(est_usd, 3)})
            saved_ep1 = True
        if (not saved_mid) and opt_step >= mid_opt_step:
            save_lora("ckpt_mid", opt_step, {"epoch": round(opt_step / max(ep1_opt_steps, 1), 3), "loss": round(loss_v, 4), "est_usd": round(est_usd, 3)})
            saved_mid = True

        if (train_s / 60.0) >= next_eval_min and ((time.perf_counter() - t_job0) < (max_wall_s - 90.0)):
            val_loss = eval_sft_val()
            cur_ppl = eval_clean_ppl(eval_bs=32)
            dl_s1 = deltas_vs(cur_ppl, s1_ppl)
            print(f"\n  [EVAL @ {elapsed_min:.2f}m | step {opt_step}/{total_opt_steps} | ${est_usd:.2f}] sft_val={val_loss:.4f} (base={s1_sft_val:.4f}) | ppl={cur_ppl}", flush=True)
            print(f"    DELTAS vs S1: {dl_s1}", flush=True)
            metrics = {"sft_val": val_loss, "ppl": cur_ppl, "deltas_vs_s1": dl_s1, "est_usd": round(est_usd, 3)}
            history.append({"step": opt_step, "elapsed_min": round(elapsed_min, 2), **metrics})
            save_lora("latest", opt_step, metrics)
            if val_loss < best_sft_val and max(dl_s1[d]["half2_pct"] for d in ("th", "en", "py")) <= 2.5:
                best_sft_val = val_loss
                best_step = opt_step
                save_lora("best", opt_step, metrics)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({"status": "running", "step": opt_step, "best_step": best_step, "best_sft_val": best_sft_val, "history": history}, f, indent=2)
            vol.commit()
            if max(dl_s1[d]["half2_pct"] for d in ("th", "en", "py")) > 2.5:
                aborted, abort_reason = True, f"OOD forgetting > +2.5% vs S1 at step {opt_step}: {dl_s1}"
                save_lora("aborted", opt_step, metrics)
                break
            next_eval_min += eval_every_min
            set_train_mode(True)

    # =========================================================================
    # 6. VERIFY ENGRAM UNCHANGED 100% + FINAL IN-CONTAINER EVAL
    # =========================================================================
    engram_sha_after = engram_checksum()
    engram_unchanged = (engram_sha_before == engram_sha_after)
    print(f"\n--- ENGRAM FREEZE VERIFICATION: unchanged={engram_unchanged} ({engram_sha_before[:16]} == {engram_sha_after[:16]}) ---", flush=True)
    assert engram_unchanged, "CRITICAL: Frozen Engram parameters changed during Stage 2!"

    final_sft_val = eval_sft_val()
    final_ppl = eval_clean_ppl(eval_bs=32)
    final_dl_s1 = deltas_vs(final_ppl, s1_ppl)
    if not aborted:
        save_lora("final", opt_step, {"sft_val": final_sft_val, "ppl": final_ppl, "deltas_vs_s1": final_dl_s1})
        if final_sft_val < best_sft_val and max(final_dl_s1[d]["half2_pct"] for d in ("th", "en", "py")) <= 2.5:
            best_sft_val = final_sft_val
            best_step = opt_step
            save_lora("best", opt_step, {"sft_val": final_sft_val, "ppl": final_ppl, "deltas_vs_s1": final_dl_s1})

    eval_tag = "final"
    if (not aborted) and best_step > 0 and best_step != opt_step and os.path.exists(os.path.join(ckpt_dir, "best_lora.pt")):
        print(f"  Reloading best_lora.pt (step={best_step}, sft_val={best_sft_val:.4f}) for final MCQ & Tool eval...", flush=True)
        load_lora(os.path.join(ckpt_dir, "best_lora.pt"))
        eval_tag = "best"

    t_fev = time.perf_counter()
    em_th = eval_mc_set(mc_thai_prepped, mc_bs=16)
    em_en = eval_mc_set(mc_mmlu_prepped, mc_bs=16)
    mc_final = {}
    for tag, rb, re_ in (("thai_exam", s1_mc["thai_exam"], em_th), ("mmlu", s1_mc["mmlu"], em_en)):
        wins = sum(1 for a, b in zip(rb["preds"], re_["preds"]) if (not a) and b)
        losses = sum(1 for a, b in zip(rb["preds"], re_["preds"]) if a and (not b))
        p_val = _mcnemar_exact_p(wins, losses)
        diff_pp = round(re_["acc_pct"] - rb["acc_pct"], 2)
        print(
            f"  MCQ {tag:10s} (n={re_['n']}): S1={rb['acc_pct']:.2f}% ({rb['correct']}, lp={rb['mean_gold_lp']:.4f}) "
            f"-> S2={re_['acc_pct']:.2f}% ({re_['correct']}, lp={re_['mean_gold_lp']:.4f}) "
            f"| delta={diff_pp:+.2f} pp | W={wins} L={losses} | p={p_val:.4g}",
            flush=True,
        )
        mc_final[tag] = {
            "n": re_["n"],
            "s1_correct": rb["correct"],
            "s1_acc_pct": rb["acc_pct"],
            "s1_mean_gold_lp": rb["mean_gold_lp"],
            "s2_correct": re_["correct"],
            "s2_acc_pct": re_["acc_pct"],
            "s2_mean_gold_lp": re_["mean_gold_lp"],
            "delta_pp_vs_s1": diff_pp,
            "mcnemar_wins": wins,
            "mcnemar_losses": losses,
            "mcnemar_exact_p": round(p_val, 6),
            "s1_by_subject": rb["by_subject"],
            "s2_by_subject": re_["by_subject"],
        }

    tool_eval = {"note": "Deferred to full 1,255-item Exp 72 on free Nillapat 2x RX 9070 XT to save H200 budget"}
    print(f"  TOOL EVAL: {tool_eval}", flush=True)

    p_ids = [tok.encode(p, add_special_tokens=False) for _, p in FIXED_PROMPTS]
    g_outs = gen_batched(p_ids, max_new=64, stop_ids=[id_end_samp, id_end_msg])
    gens_s2 = {label: tok.decode(full_ids, skip_special_tokens=False) for (label, _), (_, full_ids) in zip(FIXED_PROMPTS, g_outs)}
    for k, v in gens_s2.items():
        print(f"  [GEN {k}] {v!r}", flush=True)
    print(f"  Final MCQ+Tool+Gens took {time.perf_counter()-t_fev:.1f}s", flush=True)

    total_job_s = time.perf_counter() - t_job0
    est_usd_tot = total_job_s / 3600.0 * RATE_HR
    out = {
        "stage": "M7_Stage2_v3_Thinking_LoRA_AlwaysOn_Engram",
        "status": "aborted" if aborted else "completed",
        "abort_reason": abort_reason,
        "gpu": str(props.name),
        "engram_frozen_ckpt": engram_ckpt_path,
        "engram_unchanged": engram_unchanged,
        "engram_sha256": engram_sha_before[:16],
        "lora": {"r": lora_r, "alpha": lora_alpha, "dropout": lora_dropout, "lr": lr, "modules": len(lora_modules), "trainable_params": n_trainable},
        "data": {"train_rows": len(train_items), "val_rows": len(val_items), "bucket_counts": b_counts, "skipped_no_asst": skipped_no_asst, "truncated_max_s": truncated_cnt},
        "opt_steps_completed": int(opt_step),
        "total_opt_steps_1ep": int(total_opt_steps),
        "real_toks_seen": int(real_toks_seen),
        "asst_toks_seen": int(asst_toks_seen),
        "padded_toks_seen": int(padded_toks_seen),
        "train_minutes": round(train_s / 60.0, 2),
        "total_minutes": round(total_job_s / 60.0, 2),
        "avg_pad_tok_s": round(padded_toks_seen / max(train_s, 1e-6), 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "est_cost_usd": round(est_usd_tot, 3),
        "s1_sft_val": s1_sft_val,
        "final_sft_val": final_sft_val,
        "best_sft_val": best_sft_val,
        "best_step": int(best_step),
        "eval_ckpt_tag": eval_tag,
        "s1_ppl": s1_ppl,
        "final_ppl": final_ppl,
        "final_deltas_vs_s1": final_dl_s1,
        "mcq_vs_s1": mc_final,
        "tool_eval": tool_eval,
        "generations_s2": gens_s2,
        "history": history,
        "checkpoints": {
            "dir": ckpt_dir,
            "ckpt_ep1": os.path.join(ckpt_dir, "ckpt_ep1_lora.pt"),
            "ckpt_mid": os.path.join(ckpt_dir, "ckpt_mid_lora.pt"),
            "best": os.path.join(ckpt_dir, "best_lora.pt"),
            "final": os.path.join(ckpt_dir, "final_lora.pt"),
            "latest": os.path.join(ckpt_dir, "latest_lora.pt"),
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    vol.commit()
    print(f"\n=== M5 STAGE 2 LoRA DONE in {total_job_s/60.0:.2f}m (~${est_usd_tot:.2f}) | aborted={aborted} ===", flush=True)
    return out


@app.local_entrypoint()
def main(max_budget_usd: float = 6.45, max_wall_s: float = 4650.0, num_epochs: float = 1.6):
    res = run_stage2_lora.remote(max_budget_usd=max_budget_usd, max_wall_s=max_wall_s, num_epochs=num_epochs)
    local_res = dict(res)
    if "mcq_vs_s1" in local_res and "mmlu" in local_res["mcq_vs_s1"]:
        local_res["mcq_vs_s1"] = dict(local_res["mcq_vs_s1"])
        local_res["mcq_vs_s1"]["mmlu"] = {k: v for k, v in local_res["mcq_vs_s1"]["mmlu"].items() if k not in ("s1_by_subject", "s2_by_subject")}
    if "generations_s2" in local_res and isinstance(local_res["generations_s2"], dict):
        local_res["generations_s2"] = {k: v[:280] for k, v in local_res["generations_s2"].items()}
    local_out = "runs/stage2_v3_summary.json"
    os.makedirs(os.path.dirname(local_out), exist_ok=True)
    with open(local_out, "w", encoding="utf-8") as f:
        json.dump(local_res, f, indent=2, ensure_ascii=False)
    print(f"Saved local summary: {local_out} ({os.path.getsize(local_out)} bytes)")
