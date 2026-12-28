"""Phase M4: Stage 1 CLEAN `engram_only` — 55,000,000 tokens on Modal H200 v4 (Cap <= $18.00).

Strict Sequential Order:
- Starts FRESH from Step 0 (NEVER resumes from pilot checkpoint with sc2 boilerplate!).
- Checkpoint dir: /vol/ckpts/stage1_clean_55m/
- Trains ONLY Track A-2 Native Inkling Engram + EMNLP 2026 Occupancy Masking on
  forensic-audited Box A (/vol/data/box_a/train_blocks_512.bin, v2_forensic_audited, 68.73M tok).
- Backbone 100% Frozen (requires_grad=False), ZERO LoRA!
- Engine: H200 v4 (flex_attention Exact Sink-LSE + 7 compiled kernels + CE4096, B=64, ckpt=1).
- Task B Lesson Applied: _attn_implementation = "eager" EVERYWHERE so create_causal_mask /
  create_sliding_window_causal_mask NEVER return None! flex_attention intercepts S==512 during
  training/PPL; MCQ & sanity gens disable both flex and compiled ops so they execute exact
  "eager" additive masks with zero recompile overhead.
- Guardrails:
  * Step 0 BASE PPL & MCQ fail-fast assertions before Step 1.
  * Clean evals at ~2M, 11M, 22M, 33M, 44M, 55M tok (steps 61, 336, 672, 1008, 1344, 1679).
  * OOD auto-abort if EN or REAL GitHub Python half2_ppl worsens > +1.0%.
  * Resumable checkpoint (latest.pt + best.pt + JSON snapshot + vol.commit()) every 15 min & eval.
  * Hard wall cap 13,200s (3h40m), hard budget cap $17.85 (<= $18.00), Modal timeout=14,400s (4h).
  * In-container final eval: Clean PPL + thai_exam (250) + mmlu (200) + Paired Exact McNemar
    (vs Step 0 BASE) + 5 Sanity Generations (B=5 batched greedy, max_new=64).
"""
import json
import math
import os
import re
import time
import modal

APP_NAME = "ink2-m4-stage1-clean-55m"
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
    timeout=14400,
)
def run_stage1_clean(
    batch_size: int = 64,
    seq_len: int = 512,
    num_buckets: int = 2_097_143,
    target_tokens: int = 55_000_000,
    max_wall_s: float = 13200.0,
    max_budget_usd: float = 17.85,
    save_every_min: float = 15.0,
    lr_sparse: float = 5e-3,
    lr_dense: float = 1e-3,
    warmup_steps: int = 40,
    resume: bool = False,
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
    toks_per_step = batch_size * seq_len
    target_steps = int(math.ceil(target_tokens / toks_per_step))
    eval_steps = sorted({61, 336, 672, 1008, 1344, target_steps})

    print(
        f"=== M4 STAGE 1 CLEAN ENGRAM (55M) | {props.name} ({props.total_memory / 1024**3:.1f} GiB) "
        f"| B={batch_size} S={seq_len} buckets={num_buckets:,} target_steps={target_steps} ({target_steps*toks_per_step/1e6:.2f}M tok) "
        f"| cap={max_wall_s:.0f}s / ${max_budget_usd:.2f} | resume={resume} ===",
        flush=True,
    )

    meta_dir = "/vol/models/inkling2"
    sf_path = os.path.join(meta_dir, "model-00001-of-00001.safetensors")
    bin_path = "/vol/data/box_a/train_blocks_512.bin"
    val_path = "/vol/data/box_a/val_suites.npz"
    manifest_path = "/vol/data/box_a/manifest.json"
    thai_exam_path = "/vol/data/eval_mc/thai_exam_250.jsonl"
    mmlu_path = "/vol/data/eval_mc/mmlu_200.jsonl"
    ckpt_dir = "/vol/ckpts/stage1_clean_55m"
    out_path = "/vol/runs/stage1_clean_55m.json"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("/vol/runs", exist_ok=True)

    for p in (sf_path, bin_path, val_path, manifest_path, thai_exam_path, mmlu_path):
        assert os.path.exists(p), f"Missing required file: {p}"

    with open(manifest_path, "r", encoding="utf-8") as f:
        box_a_manifest = json.load(f)
    assert box_a_manifest.get("clean_version") == "v2_forensic_audited", f"Bad Box A version: {box_a_manifest}"
    print(
        f"  Box A manifest verified: {box_a_manifest['clean_version']} | "
        f"{box_a_manifest['total_tokens']:,} tok | pct={box_a_manifest['domain_pct']} | "
        f"val={box_a_manifest['val_counts']} | overlap32={box_a_manifest['overlap_32tok_hits']}",
        flush=True,
    )

    train_mm = np.memmap(bin_path, dtype=np.uint32, mode="r")
    n_blocks = train_mm.size // seq_len
    train_blocks = train_mm[: n_blocks * seq_len].reshape(n_blocks, seq_len)
    val_npz = np.load(val_path)
    val_sets = {k: val_npz[k] for k in val_npz.files if val_npz[k].shape[0] > 0}
    print(f"  Box A blocks={n_blocks:,} ({n_blocks*seq_len/1e6:.2f}M tok) | Eval steps={eval_steps}", flush=True)

    tok = AutoTokenizer.from_pretrained(meta_dir, use_fast=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    eos_id = int(tok.eos_token_id or 200006)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 128

    E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
    vals_t = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
    b_t = torch.arange(256, device=device)
    BYTE_LUT = torch.stack((vals_t[b_t & 0xF], vals_t[b_t >> 4]), dim=-1)

    # ---- Shared @torch.compile(dynamic=True) Kernels (H200 v4 stack) ----
    # Also keep eager equivalents so variable-length MCQ & gens incur zero recompile overhead!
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
    flex_bmasks = {
        None: create_block_mask(
            lambda b, h, q_idx, kv_idx: q_idx >= kv_idx,
            B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device,
        )
    }

    # Global mode flags: toggled OFF cleanly for variable-length MCQ & sanity generations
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

    # Load frozen BF16 backbone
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

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.synchronize()
    static_vram = torch.cuda.memory_allocated() / (1024**3)
    print(f"  Backbone frozen & pre-dequantized in {time.perf_counter()-t_load0:.1f}s | static={static_vram:.2f} GiB", flush=True)

    # CRITICAL TASK B LESSON: Keep _attn_implementation = "eager" EVERYWHERE so create_causal_mask
    # and create_sliding_window_causal_mask ALWAYS return exact additive BF16 causal masks!
    # Hook ALL_ATTENTION_FUNCTIONS["eager"] with _fast_attn so S==512 uses flex_attention Exact
    # Sink-LSE when runtime_flags["use_flex"] is True, and official orig_eager_attn otherwise.
    orig_eager_attn = m_ink.eager_attention_forward

    def _fast_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None, sinks=None, sliding_window=None, **kwargs):
        if runtime_flags["use_flex"] and sinks is not None and dropout == 0.0 and position_bias is not None and query.shape[2] == seq_len:
            rel_ext = position_bias.shape[-1]
            bm = flex_bmasks.get(sliding_window)
            if bm is None:
                sw = sliding_window
                bm = create_block_mask(
                    lambda b, h, qi, ki: (qi >= ki) & ((qi - ki) < sw),
                    B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device,
                )
                flex_bmasks[sliding_window] = bm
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
        if runtime_flags["use_flex"] and hidden_states.shape[1] == seq_len:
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

    # ---- Track A-2 Native Inkling Engram + EMNLP 2026 Occupancy Masking ----
    SITES = [2, 5, 18]
    N_ORDERS = (2, 3, 4, 5)
    HEAD_DIM = 64
    EMB_DIM = HEAD_DIM * len(N_ORDERS)
    HASH_MULTS = [
        [0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93, 0xA0761D6478BD642F],
        [0xE7037ED1A0B428DB, 0x8EBC6AF09C88C6E3, 0x589965CC75374CC3, 0x1D8E4E27C47D124F, 0xEB44ACCAB455D165],
        [0x2545F4914F6CDD1D, 0xF1BBCDCBA649B985, 0xC6BC279692B5C323, 0xD1B54A32D192ED03, 0x9FB21C651E98DF25],
    ]

    class RMSNormFP32(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32, device=device))
            self.eps = eps

        def forward(self, x):
            xf = x.float()
            return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class GPUNativeEngramSite(nn.Module):
        def __init__(self, site_idx: int, hidden_size: int):
            super().__init__()
            self.mults = [int(np.uint64(m).view(np.int64)) for m in HASH_MULTS[site_idx]]
            self.tables = nn.ModuleList([
                nn.Embedding(num_buckets, HEAD_DIM, sparse=True, dtype=torch.float32, device=device)
                for _ in N_ORDERS
            ])
            for emb in self.tables:
                nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            self.register_buffer("hit_counts", torch.zeros((len(N_ORDERS), num_buckets), dtype=torch.int32, device=device))
            self.e_norm = RMSNormFP32(EMB_DIM)
            self.h_norm = RMSNormFP32(hidden_size)
            self.k_proj = nn.Linear(EMB_DIM, 256, bias=False, device=device, dtype=torch.float32)
            self.q_proj = nn.Linear(hidden_size, 256, bias=False, device=device, dtype=torch.float32)
            self.q_norm = RMSNormFP32(256)
            self.k_norm = RMSNormFP32(256)
            self.out_proj = nn.Linear(EMB_DIM, hidden_size, bias=False, device=device, dtype=torch.float32)
            nn.init.zeros_(self.out_proj.weight)
            self.max_delta_ratio = 0.15
            self.eval_mask_active = False
            self.enabled = True
            self.last_gate_mean = 0.0
            self.last_delta_ratio = 0.0

        def forward_hook(self, h: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
            if not self.enabled:
                return h
            B, S = input_ids.shape
            emb_parts = []
            occ_any = None
            for oi, n in enumerate(N_ORDERS):
                mixed = input_ids * self.mults[0]
                for j in range(1, n):
                    shifted = F.pad(input_ids[:, :-j], (j, 0), value=0) if S > j else torch.zeros_like(input_ids)
                    mixed = mixed ^ (shifted * self.mults[j])
                idx_t = torch.remainder(mixed & 0x7FFFFFFFFFFFFFFF, num_buckets)
                if self.training and not self.eval_mask_active:
                    with torch.no_grad():
                        self.hit_counts[oi].index_add_(
                            0, idx_t.reshape(-1), torch.ones(idx_t.numel(), dtype=torch.int32, device=device)
                        )
                e_part = self.tables[oi](idx_t)
                if self.eval_mask_active:
                    mask = (self.hit_counts[oi][idx_t] > 0).float()
                    e_part = e_part * mask.unsqueeze(-1)
                    occ_any = mask if occ_any is None else torch.maximum(occ_any, mask)
                emb_parts.append(e_part)
            eng = torch.cat(emb_parts, dim=-1)
            hf = h.float()
            en = self.e_norm(eng)
            hn = self.h_norm(hf)
            q = self.q_norm(self.q_proj(hn))
            k = self.k_norm(self.k_proj(en))
            gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(256.0))
            if self.eval_mask_active and occ_any is not None:
                gate = gate * occ_any.unsqueeze(-1)
            delta = gate * self.out_proj(en)
            h_n = hf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            d_n = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            ratio = d_n / h_n
            delta = delta * ((self.max_delta_ratio * torch.tanh(ratio / self.max_delta_ratio)) / ratio)
            with torch.no_grad():
                self.last_gate_mean = float(gate.mean().item())
                self.last_delta_ratio = float(delta.norm().item() / (float(hf.norm().item()) + 1e-6))
            return (hf + delta).to(h.dtype)

        def occ_stats(self):
            per_o = [round(float((self.hit_counts[oi] > 0).float().mean().item()) * 100.0, 2) for oi in range(len(N_ORDERS))]
            return {"mean_pct": round(sum(per_o) / len(per_o), 2), "by_order": per_o}

    torch.manual_seed(42)
    sites = nn.ModuleDict({str(li): GPUNativeEngramSite(si, tc.hidden_size) for si, li in enumerate(SITES)})
    hooks = {li: sites[str(li)].forward_hook for li in SITES}
    sparse_ps = [p for s in sites.values() for p in s.tables.parameters()]
    dense_ps = [p for s in sites.values() for mod in (s.e_norm, s.h_norm, s.k_proj, s.q_proj, s.q_norm, s.k_norm, s.out_proj) for p in mod.parameters()]
    opt_sparse = torch.optim.SparseAdam(sparse_ps, lr=lr_sparse)
    opt_dense = torch.optim.AdamW(dense_ps, lr=lr_dense, weight_decay=0.01)
    print(f"  GPU NativeEngram initialized FRESH (buckets={num_buckets:,}, total_static={torch.cuda.memory_allocated()/1024**3:.2f} GiB)", flush=True)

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
                assert masks["full_attention"] is not None and float(masks["full_attention"][0, 0, 0, 1].item()) < -1e4, f"Broken full causal mask S={S_val}"
                assert masks["sliding_attention"] is not None and float(masks["sliding_attention"][0, 0, 0, 1].item()) < -1e4, f"Broken sliding causal mask S={S_val}"
            rels = {
                "full_attention": get_relative_distance(dummy, None, is_sliding=False),
                "sliding_attention": get_relative_distance(dummy, None, is_sliding=True),
            }
            mask_cache[S_val] = (pos, masks, rels)
        return mask_cache[S_val]

    def _ce_impl(hc, lc, lm_w):
        lg = model.logit_softcap(F.linear(hc, lm_w).float())
        return F.cross_entropy(lg, lc, reduction="sum")

    c_ce = torch.compile(_ce_impl, mode="default", dynamic=True)

    def fwd_pass(inp: torch.Tensor, use_ckpt: bool, return_per_token_nll: bool = False, logit_positions=None, chunk_sz: int = 4096):
        tm = model.model
        B_cur, S_cur = inp.shape
        pos, masks, rels = get_masks(S_cur)
        min_grad_layer = min(SITES)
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

        for idx in range(ls):
            dl = tm.layers[idx]
            need_grad = torch.is_grad_enabled() and idx > min_grad_layer
            with torch.set_grad_enabled(need_grad):
                hi = h if need_grad else h.detach()
                bt = tuple(b_list) if need_grad else tuple(x.detach() for x in b_list)
                nh = _call(dl, hi, bt)
                if dl.is_block_boundary:
                    b_list.append(hi)
                h = nh
            if idx in hooks:
                if idx == min_grad_layer and torch.is_grad_enabled():
                    h = h.detach()
                    b_list = [x.detach() for x in b_list]
                h = hooks[idx](h, inp)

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
            if idx in hooks:
                h = hooks[idx](h, inp)

        h_head = tm.norm(tm.final_input(_stack_b(b_list), h)[0]).to(torch.bfloat16)
        if logit_positions is not None:
            bi = torch.arange(B_cur, device=device)
            lp_t = torch.as_tensor(logit_positions, device=device, dtype=torch.long)
            hs_sel = h_head[bi, lp_t, :]
            return model.logit_softcap(F.linear(hs_sel, model.lm_head.weight).float())

        sh = h_head[:, :-1, :].reshape(-1, h_head.shape[-1])
        sl = inp[:, 1:].reshape(-1)
        n_tok = sl.numel()
        lm_w = model.lm_head.weight

        if return_per_token_nll:
            parts = []
            for c0 in range(0, n_tok, chunk_sz):
                c1 = min(n_tok, c0 + chunk_sz)
                lg = model.logit_softcap(F.linear(sh[c0:c1], lm_w).float())
                parts.append(F.cross_entropy(lg, sl[c0:c1], reduction="none"))
            return torch.cat(parts, dim=0).view(B_cur, S_cur - 1)

        loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        for c0 in range(0, n_tok, chunk_sz):
            c1 = min(n_tok, c0 + chunk_sz)
            hc, lc = sh[c0:c1], sl[c0:c1]
            if torch.is_grad_enabled() and hc.requires_grad:
                loss_sum = loss_sum + torch.utils.checkpoint.checkpoint(c_ce, hc, lc, lm_w, use_reentrant=False)
            else:
                loss_sum = loss_sum + c_ce(hc, lc, lm_w)
        return loss_sum / max(n_tok, 1)

    def set_mode(is_eval: bool, enabled: bool = True):
        for s in sites.values():
            s.eval_mask_active = is_eval
            s.enabled = enabled
            s.train(not is_eval)

    @torch.no_grad()
    def eval_suite(eval_bs: int = 32, enabled: bool = True):
        runtime_flags["use_flex"] = True
        runtime_flags["use_compiled"] = True
        set_mode(is_eval=True, enabled=enabled)
        out = {}
        for dom, arr in val_sets.items():
            n_tot = arr.shape[0]
            nll_f = nll_h2 = 0.0
            tok_f = tok_h2 = 0
            for s0 in range(0, n_tot, eval_bs):
                batch_np = np.array(arr[s0 : min(n_tot, s0 + eval_bs)], dtype=np.int64)
                inp_e = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)
                pt = fwd_pass(inp_e, use_ckpt=False, return_per_token_nll=True, chunk_sz=2048)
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
        set_mode(is_eval=False, enabled=True)
        return out

    # ---- MCQ & Sanity Generation Helpers (use_flex=False, use_compiled=False -> exact eager masks!) ----
    letters = ["A", "B", "C", "D", "E"]
    let_ids_sp = []
    let_ids_bare = []
    for L in letters:
        ids_sp = tok.encode(" " + L, add_special_tokens=False)
        ids_b = tok.encode(L, add_special_tokens=False)
        let_ids_sp.append(ids_sp[0] if len(ids_sp) == 1 else ids_sp[-1])
        let_ids_bare.append(ids_b[0] if len(ids_b) == 1 else ids_b[-1])

    def _load_mc(path: str, is_thai: bool):
        prepped = []
        with open(path, "r", encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
        for idx, item in enumerate(items):
            opts = item["choices"]
            if is_thai:
                prompt = f"คำถาม: {item['question']}\n"
                for i, c in enumerate(opts):
                    prompt += f"{letters[i]}. {c}\n"
                prompt += "คำตอบ:"
            else:
                prompt = f"Question: {item['question']}\n"
                for i, c in enumerate(opts):
                    prompt += f"{letters[i]}. {c}\n"
                prompt += "Answer:"
            ids = tok.encode(prompt, add_special_tokens=False)
            if len(ids) > 1000:
                ids = ids[-1000:]
            prepped.append((idx, ids, len(opts), int(item["answer"]), item.get("subject", "all")))
        return prepped

    mc_thai_prepped = _load_mc(thai_exam_path, True)
    mc_mmlu_prepped = _load_mc(mmlu_path, False)

    @torch.no_grad()
    def eval_mc_set(prepped, enabled: bool, mc_bs: int = 16):
        runtime_flags["use_flex"] = False
        runtime_flags["use_compiled"] = False
        set_mode(is_eval=True, enabled=enabled)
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
            lgs = fwd_pass(x, use_ckpt=False, logit_positions=lpos)
            lps = F.log_softmax(lgs.float(), dim=-1).cpu()
            for bi, pi in enumerate(chunk):
                _, _, n_opts, gold, sub = prepped[pi]
                scores = []
                for oi in range(n_opts):
                    if let_ids_sp[oi] == let_ids_bare[oi]:
                        scores.append(float(lps[bi, let_ids_sp[oi]].item()))
                    else:
                        scores.append(float(torch.logaddexp(lps[bi, let_ids_sp[oi]], lps[bi, let_ids_bare[oi]]).item()))
                pred = int(np.argmax(scores))
                ok = (pred == gold)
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
        set_mode(is_eval=False, enabled=True)
        return {
            "correct": int(correct),
            "n": len(prepped),
            "acc_pct": round(correct / max(len(prepped), 1) * 100.0, 2),
            "mean_gold_lp": round(sum(gold_lps) / max(len(gold_lps), 1), 4),
            "preds": preds,
            "by_subject": sub_acc,
        }

    @torch.no_grad()
    def run_gens_batched(enabled: bool = True, max_new: int = 64):
        runtime_flags["use_flex"] = False
        runtime_flags["use_compiled"] = False
        set_mode(is_eval=True, enabled=enabled)
        prompt_ids_list = [tok.encode(p, add_special_tokens=False) for _, p in FIXED_PROMPTS]
        init_lens = [len(ids) for ids in prompt_ids_list]
        max_init = max(init_lens)
        buf = torch.full((len(FIXED_PROMPTS), max_init + max_new), pad_id, dtype=torch.long, device=device)
        for i, ids in enumerate(prompt_ids_list):
            buf[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        cur_lens = list(init_lens)
        done = [False] * len(FIXED_PROMPTS)
        for _ in range(max_new):
            if all(done):
                break
            max_cur = max(cur_lens)
            lgs = fwd_pass(buf[:, :max_cur], use_ckpt=False, logit_positions=[c - 1 for c in cur_lens])
            nxts = lgs.argmax(dim=-1).tolist()
            for i in range(len(FIXED_PROMPTS)):
                if not done[i]:
                    buf[i, cur_lens[i]] = nxts[i]
                    cur_lens[i] += 1
                    if nxts[i] == eos_id:
                        done[i] = True
        gens = {
            label: tok.decode(buf[i, : cur_lens[i]].tolist(), skip_special_tokens=False)
            for i, (label, _) in enumerate(FIXED_PROMPTS)
        }
        runtime_flags["use_flex"] = True
        runtime_flags["use_compiled"] = True
        set_mode(is_eval=False, enabled=True)
        return gens

    def deltas_vs(cur, base):
        return {
            dom: {
                "full_pct": round((cur[dom]["full_ppl"] - base[dom]["full_ppl"]) / base[dom]["full_ppl"] * 100.0, 3),
                "half2_pct": round((cur[dom]["half2_ppl"] - base[dom]["half2_ppl"]) / base[dom]["half2_ppl"] * 100.0, 3),
            }
            for dom in base
        }

    def save_json_progress(payload: dict):
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        vol.commit()

    def save_ckpt(tag: str, step_i: int, toks_i: int, train_s_i: float, pos_b_i: int, epoch_i: int, best_score_i: float, best_step_i: int, deltas: dict, history_i: list, base_val_i: dict, base_mc_i: dict):
        state = {}
        for k, s in sites.items():
            sd = {}
            for sk, sv in s.state_dict().items():
                if sk.startswith("tables."):
                    sd[sk] = sv.detach().to(dtype=torch.bfloat16, device="cpu")
                elif sk == "hit_counts":
                    sd[sk] = sv.detach().to(dtype=torch.int32, device="cpu")
                else:
                    sd[sk] = sv.detach().to(dtype=torch.float32, device="cpu")
            state[k] = sd
        meta = {
            "stage": "M4_Stage1_Clean_55M",
            "sites": SITES,
            "n_orders": list(N_ORDERS),
            "num_buckets": int(num_buckets),
            "head_dim": HEAD_DIM,
            "hash_mode": "int64_bitmask63_mod_prime",
            "hash_mults": HASH_MULTS,
            "max_delta_ratio": 0.15,
            "step": int(step_i),
            "tokens": int(toks_i),
            "train_s": float(train_s_i),
            "pos_b": int(pos_b_i),
            "epoch": int(epoch_i),
            "best_score": float(best_score_i),
            "best_step": int(best_step_i),
            "deltas": deltas,
            "opt_dense_state": opt_dense.state_dict(),
            "base_val": base_val_i,
            "base_mc_preds": {k: {"preds": v["preds"], "acc_pct": v["acc_pct"], "correct": v["correct"], "mean_gold_lp": v["mean_gold_lp"], "by_subject": v["by_subject"]} for k, v in base_mc_i.items()},
            "history": history_i,
        }
        path = os.path.join(ckpt_dir, f"{tag}.pt")
        tmp_path = path + ".tmp"
        torch.save({"meta": meta, "state": state}, tmp_path)
        os.replace(tmp_path, path)
        vol.commit()
        sz_mb = os.path.getsize(path) / (1024**2)
        print(f"  [CKPT] Saved {path} ({sz_mb:.0f} MB, step={step_i}, {toks_i/1e6:.2f}M tok) & committed", flush=True)

    def load_site_weights_from_ckpt(path: str):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        for k, s in sites.items():
            sd = ck["state"][k]
            for sk, sv in sd.items():
                if sk.startswith("tables."):
                    oi = int(sk.split(".")[1])
                    s.tables[oi].weight.data.copy_(sv.to(dtype=torch.float32, device=device))
                elif sk == "hit_counts":
                    s.hit_counts.copy_(sv.to(dtype=torch.int32, device=device))
                else:
                    mod_name, param_name = sk.split(".", 1)
                    getattr(getattr(s, mod_name), param_name).data.copy_(sv.to(dtype=torch.float32, device=device))
        return ck["meta"]

    # Deterministic epoch-shuffled cursor
    def get_epoch_order(epoch_idx: int):
        return np.random.default_rng(42 + epoch_idx * 1009).permutation(n_blocks)

    latest_ckpt_path = os.path.join(ckpt_dir, "latest.pt")
    best_ckpt_path = os.path.join(ckpt_dir, "best.pt")

    if resume and os.path.exists(latest_ckpt_path):
        print(f"\n--- RESUMING FROM {latest_ckpt_path} ---", flush=True)
        ck_meta = load_site_weights_from_ckpt(latest_ckpt_path)
        opt_dense.load_state_dict(ck_meta["opt_dense_state"])
        step = int(ck_meta["step"])
        total_toks = int(ck_meta["tokens"])
        train_s = float(ck_meta["train_s"])
        pos_b = int(ck_meta["pos_b"])
        epoch_idx = int(ck_meta["epoch"])
        best_score = float(ck_meta["best_score"])
        best_step = int(ck_meta["best_step"])
        history = list(ck_meta["history"])
        base_val = ck_meta["base_val"]
        base_mc = ck_meta["base_mc_preds"]
        order = get_epoch_order(epoch_idx)
        print(f"  Resumed: step={step}/{target_steps}, toks={total_toks/1e6:.2f}M, epoch={epoch_idx}, pos_b={pos_b}, best_step={best_step} ({best_score:.3f}%)", flush=True)
    else:
        assert not resume, f"resume=True requested but {latest_ckpt_path} missing"
        print("\n--- Step 0 BASELINE PPL & MCQ VERIFICATION (FAIL-FAST!) ---", flush=True)
        t_e0 = time.perf_counter()
        base_val = eval_suite(eval_bs=32, enabled=False)
        print(f"  BASE PPL ({time.perf_counter()-t_e0:.1f}s): {base_val}", flush=True)
        # Fail-fast assertions verified against Task B exact numbers!
        assert 3.90 < base_val["th"]["full_ppl"] < 4.15, f"BASE TH PPL mismatch: {base_val['th']}"
        assert 5.60 < base_val["en"]["full_ppl"] < 5.95, f"BASE EN PPL mismatch: {base_val['en']}"
        assert 2.50 < base_val["py"]["full_ppl"] < 2.80, f"BASE PY PPL mismatch: {base_val['py']}"
        assert 2.70 < base_val["th_qa"]["full_ppl"] < 2.95, f"BASE TH_QA PPL mismatch: {base_val['th_qa']}"

        t_m0 = time.perf_counter()
        bm_th = eval_mc_set(mc_thai_prepped, enabled=False, mc_bs=16)
        bm_en = eval_mc_set(mc_mmlu_prepped, enabled=False, mc_bs=16)
        base_mc = {"thai_exam": bm_th, "mmlu": bm_en}
        print(
            f"  BASE MCQ ({time.perf_counter()-t_m0:.1f}s): "
            f"thai_exam={bm_th['acc_pct']:.2f}% ({bm_th['correct']}/{bm_th['n']}, lp={bm_th['mean_gold_lp']:.4f}) | "
            f"mmlu={bm_en['acc_pct']:.2f}% ({bm_en['correct']}/{bm_en['n']}, lp={bm_en['mean_gold_lp']:.4f})",
            flush=True,
        )
        assert 55.0 <= bm_th["acc_pct"] <= 70.0, f"BASE thai_exam mismatch: {bm_th['acc_pct']}"
        assert 72.0 <= bm_en["acc_pct"] <= 86.0, f"BASE mmlu mismatch: {bm_en['acc_pct']}"

        step = 0
        total_toks = 0
        train_s = 0.0
        pos_b = 0
        epoch_idx = 0
        order = get_epoch_order(epoch_idx)
        best_score = 0.0
        best_step = 0
        history = [{"step": 0, "tokens": 0, "elapsed_min": round((time.perf_counter()-t_job0)/60.0, 2), "val": base_val, "deltas": deltas_vs(base_val, base_val)}]

    def next_batch():
        nonlocal order, pos_b, epoch_idx
        if pos_b + batch_size > n_blocks:
            epoch_idx += 1
            order = get_epoch_order(epoch_idx)
            pos_b = 0
        idxs = order[pos_b : pos_b + batch_size]
        pos_b += batch_size
        arr = np.array(train_blocks[idxs], dtype=np.int64)
        return torch.from_numpy(arr).to(device=device, dtype=torch.long, non_blocking=False)

    def lr_scale(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(max(1, warmup_steps))
        prog = min(1.0, max(0.0, (st - warmup_steps) / float(max(1, target_steps - warmup_steps))))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    last_ckpt_s = train_s
    aborted = False
    abort_reason = None
    eval_steps_done = {h["step"] for h in history}

    runtime_flags["use_flex"] = True
    runtime_flags["use_compiled"] = True
    set_mode(is_eval=False, enabled=True)
    print(f"\n--- Training Start (engram_only, Backbone Frozen 100%, ZERO LoRA) | step {step} -> {target_steps} ---", flush=True)

    while step < target_steps:
        elapsed_s = time.perf_counter() - t_job0
        est_usd = elapsed_s / 3600.0 * RATE_HR
        if elapsed_s >= max_wall_s:
            abort_reason = f"Reached internal wall cap {max_wall_s:.0f}s at step {step}"
            print(f"  [WALL CAP] {abort_reason}", flush=True)
            break
        if est_usd >= max_budget_usd:
            abort_reason = f"Reached budget cap ${max_budget_usd:.2f} at step {step} (${est_usd:.2f})"
            print(f"  [BUDGET CAP] {abort_reason}", flush=True)
            break

        sc = lr_scale(step)
        for pg in opt_sparse.param_groups:
            pg["lr"] = lr_sparse * sc
        for pg in opt_dense.param_groups:
            pg["lr"] = lr_dense * sc

        t_s0 = time.perf_counter()
        inp = next_batch()
        opt_sparse.zero_grad(set_to_none=True)
        opt_dense.zero_grad(set_to_none=True)
        loss = fwd_pass(inp, use_ckpt=True, chunk_sz=4096)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(dense_ps, 1.0).item())
        opt_sparse.step()
        opt_dense.step()
        torch.cuda.synchronize()
        step_dt = time.perf_counter() - t_s0
        train_s += step_dt
        step += 1
        total_toks += toks_per_step
        loss_v = float(loss.item())
        cur_tps = toks_per_step / max(step_dt, 1e-6)
        avg_tps = total_toks / max(train_s, 1e-6)
        elapsed_min = (time.perf_counter() - t_job0) / 60.0
        est_usd = (time.perf_counter() - t_job0) / 3600.0 * RATE_HR

        if step <= 5 or step == 10 or step % 20 == 0:
            gm = {li: round(sites[str(li)].last_gate_mean, 4) for li in SITES}
            drm = {li: round(sites[str(li)].last_delta_ratio, 4) for li in SITES}
            occ = {li: sites[str(li)].occ_stats()["mean_pct"] for li in SITES}
            vram_g = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"  [step {step:4d}/{target_steps} | ep={epoch_idx} | {elapsed_min:6.2f}m | {total_toks/1e6:5.2f}M | "
                f"{cur_tps:5.0f} tok/s (avg {avg_tps:5.0f}) | ${est_usd:5.2f} | {vram_g:.1f}G] "
                f"loss={loss_v:.4f} gn={gnorm:.3f} lr={sc:.3f} gate={gm} dr={drm} occ%={occ}",
                flush=True,
            )

        if not math.isfinite(loss_v) or not math.isfinite(gnorm):
            aborted, abort_reason = True, f"NaN/Inf at step {step} (loss={loss_v}, gnorm={gnorm})"
            save_ckpt("aborted", step, total_toks, train_s, pos_b, epoch_idx, best_score, best_step, history[-1]["deltas"], history, base_val, base_mc)
            break

        did_eval = False
        if step in eval_steps and step not in eval_steps_done:
            val_cur = eval_suite(eval_bs=32, enabled=True)
            dl = deltas_vs(val_cur, base_val)
            occ_full = {str(li): sites[str(li)].occ_stats() for li in SITES}
            gm = {str(li): round(sites[str(li)].last_gate_mean, 4) for li in SITES}
            drm = {str(li): round(sites[str(li)].last_delta_ratio, 4) for li in SITES}
            comp_h2 = round(sum(dl[d]["half2_pct"] for d in ("th", "en", "py", "th_qa")) / 4.0, 3)
            print(f"\n  [EVAL @ {elapsed_min:.2f}m | step {step}/{target_steps} | {total_toks/1e6:.2f}M tok | ${est_usd:.2f}] {val_cur}", flush=True)
            print(f"    DELTAS vs BASE: {dl} | comp_h2={comp_h2:+.3f}% | occ={occ_full}", flush=True)
            history.append({
                "step": int(step),
                "tokens": int(total_toks),
                "train_min": round(train_s / 60.0, 2),
                "elapsed_min": round(elapsed_min, 2),
                "avg_tok_s": round(avg_tps, 1),
                "est_usd": round(est_usd, 3),
                "comp_h2_pct": comp_h2,
                "val": val_cur,
                "deltas": dl,
                "occ": occ_full,
                "gate": gm,
                "delta_r": drm,
            })
            eval_steps_done.add(step)
            save_ckpt("latest", step, total_toks, train_s, pos_b, epoch_idx, best_score, best_step, dl, history, base_val, base_mc)
            last_ckpt_s = train_s
            did_eval = True
            if comp_h2 < best_score and dl["en"]["half2_pct"] <= 0.5 and dl["py"]["half2_pct"] <= 0.5:
                best_score = comp_h2
                best_step = step
                save_ckpt("best", step, total_toks, train_s, pos_b, epoch_idx, best_score, best_step, dl, history, base_val, base_mc)
            save_json_progress({
                "status": "running",
                "step": int(step),
                "target_steps": int(target_steps),
                "tokens": int(total_toks),
                "elapsed_min": round(elapsed_min, 2),
                "est_usd": round(est_usd, 3),
                "best_step": int(best_step),
                "best_comp_h2_pct": round(best_score, 3),
                "base_val": base_val,
                "history": history,
            })
            if dl["en"]["half2_pct"] > 1.0 or dl["py"]["half2_pct"] > 1.0:
                aborted, abort_reason = True, f"OOD regression > +1.0% at step {step} ({total_toks/1e6:.2f}M tok): {dl}"
                save_ckpt("aborted", step, total_toks, train_s, pos_b, epoch_idx, best_score, best_step, dl, history, base_val, base_mc)
                break

        if not did_eval and (train_s - last_ckpt_s) >= (save_every_min * 60.0):
            save_ckpt("latest", step, total_toks, train_s, pos_b, epoch_idx, best_score, best_step, history[-1]["deltas"], history, base_val, base_mc)
            last_ckpt_s = train_s

    # ---- Final Checkpoint + In-Container Comprehensive Eval ----
    print("\n--- Finalizing & Running In-Container Eval (PPL + MCQ + McNemar + 5 Gens) ---", flush=True)
    final_val = eval_suite(eval_bs=32, enabled=True)
    final_deltas = deltas_vs(final_val, base_val)
    occ_final = {str(li): sites[str(li)].occ_stats() for li in SITES}
    if not aborted:
        save_ckpt("final", step, total_toks, train_s, pos_b, epoch_idx, best_score, best_step, final_deltas, history, base_val, base_mc)

    # Evaluate BEST checkpoint for MCQ & Sanity Gens if best_step != step and best.pt exists
    eval_ckpt_tag = "final"
    eval_step_used = int(step)
    if (not aborted) and best_step > 0 and best_step != step and os.path.exists(best_ckpt_path):
        print(f"  Reloading best.pt (step={best_step}, comp_h2={best_score:+.3f}%) for MCQ & Gens...", flush=True)
        load_site_weights_from_ckpt(best_ckpt_path)
        eval_ckpt_tag = "best"
        eval_step_used = int(best_step)
        eval_ppl_used = next((h["val"] for h in history if h["step"] == best_step), final_val)
    else:
        eval_ppl_used = final_val

    t_ev = time.perf_counter()
    em_th = eval_mc_set(mc_thai_prepped, enabled=True, mc_bs=16)
    em_en = eval_mc_set(mc_mmlu_prepped, enabled=True, mc_bs=16)
    mc_final = {}
    for tag, rb, re_ in (("thai_exam", base_mc["thai_exam"], em_th), ("mmlu", base_mc["mmlu"], em_en)):
        wins = sum(1 for a, b in zip(rb["preds"], re_["preds"]) if (not a) and b)
        losses = sum(1 for a, b in zip(rb["preds"], re_["preds"]) if a and (not b))
        p_val = _mcnemar_exact_p(wins, losses)
        diff_pp = round(re_["acc_pct"] - rb["acc_pct"], 2)
        print(
            f"  MCQ {tag:10s} (n={re_['n']}): BASE={rb['acc_pct']:.2f}% ({rb['correct']}, lp={rb['mean_gold_lp']:.4f}) "
            f"-> ENGRAM={re_['acc_pct']:.2f}% ({re_['correct']}, lp={re_['mean_gold_lp']:.4f}) "
            f"| delta={diff_pp:+.2f} pp | W={wins} L={losses} | McNemar p={p_val:.4g}",
            flush=True,
        )
        mc_final[tag] = {
            "n": re_["n"],
            "base_correct": rb["correct"],
            "base_acc_pct": rb["acc_pct"],
            "base_mean_gold_lp": rb["mean_gold_lp"],
            "engram_correct": re_["correct"],
            "engram_acc_pct": re_["acc_pct"],
            "engram_mean_gold_lp": re_["mean_gold_lp"],
            "delta_pp": diff_pp,
            "mcnemar_wins": wins,
            "mcnemar_losses": losses,
            "mcnemar_exact_p": round(p_val, 6),
            "base_by_subject": rb["by_subject"],
            "engram_by_subject": re_["by_subject"],
        }

    gens_eng = run_gens_batched(enabled=True, max_new=64)
    for k, v in gens_eng.items():
        print(f"  [GEN {k}] {v!r}", flush=True)
    print(f"  In-container final MCQ+Gens took {time.perf_counter()-t_ev:.1f}s", flush=True)

    total_job_s = time.perf_counter() - t_job0
    est_total_usd = total_job_s / 3600.0 * RATE_HR
    peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
    out = {
        "stage": "M4_Stage1_Clean_55M",
        "status": "aborted" if aborted else "completed",
        "abort_reason": abort_reason,
        "gpu": str(props.name),
        "box_a_version": box_a_manifest["clean_version"],
        "box_a_total_tokens": box_a_manifest["total_tokens"],
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "num_buckets": int(num_buckets),
        "sites": SITES,
        "target_steps": int(target_steps),
        "steps_completed": int(step),
        "tokens_completed": int(total_toks),
        "epochs_seen": round(total_toks / max(box_a_manifest["total_tokens"], 1), 3),
        "train_minutes": round(train_s / 60.0, 2),
        "total_minutes": round(total_job_s / 60.0, 2),
        "avg_tok_s": round(total_toks / max(train_s, 1e-6), 1),
        "peak_gib": round(peak_gib, 2),
        "est_cost_usd": round(est_total_usd, 3),
        "best_step": int(best_step),
        "best_comp_h2_pct": round(best_score, 3),
        "eval_ckpt_tag": eval_ckpt_tag,
        "eval_step_used": eval_step_used,
        "base_val": base_val,
        "final_val": final_val,
        "final_deltas": final_deltas,
        "eval_val_used": eval_ppl_used,
        "eval_deltas_used": deltas_vs(eval_ppl_used, base_val),
        "final_occ": occ_final,
        "mcq": mc_final,
        "generations_engram": gens_eng,
        "history": history,
        "checkpoints": {
            "dir": ckpt_dir,
            "best": best_ckpt_path,
            "final": os.path.join(ckpt_dir, "final.pt"),
            "latest": latest_ckpt_path,
        },
    }
    save_json_progress(out)
    print(f"\n=== M4 STAGE 1 CLEAN 55M DONE in {total_job_s/60.0:.2f}m (~${est_total_usd:.2f}) | aborted={aborted} ===", flush=True)
    return out


@app.local_entrypoint()
def main(
    target_tokens: int = 55_000_000,
    max_wall_s: float = 13200.0,
    max_budget_usd: float = 17.85,
    resume: bool = False,
):
    res = run_stage1_clean.remote(
        target_tokens=target_tokens,
        max_wall_s=max_wall_s,
        max_budget_usd=max_budget_usd,
        resume=resume,
    )
    local_res = dict(res)
    if "mcq" in local_res and "mmlu" in local_res["mcq"]:
        local_res["mcq"] = dict(local_res["mcq"])
        local_res["mcq"]["mmlu"] = {k: v for k, v in local_res["mcq"]["mmlu"].items() if k not in ("base_by_subject", "engram_by_subject")}
    if "generations_engram" in local_res and isinstance(local_res["generations_engram"], dict):
        local_res["generations_engram"] = {k: v[:280] for k, v in local_res["generations_engram"].items()}
    local_out = "runs/stage1_clean_55m.json"
    os.makedirs(os.path.dirname(local_out), exist_ok=True)
    with open(local_out, "w", encoding="utf-8") as f:
        json.dump(local_res, f, indent=2, ensure_ascii=False)
    print(f"Saved local summary: {local_out} ({os.path.getsize(local_out)} bytes)")
