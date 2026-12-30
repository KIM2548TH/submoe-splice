#!/usr/bin/env python3
"""Reusable frozen packed NVFP4/MXFP8 PyTorch loader for Inkling-2-Mini (text-only).

Supports:
- 4x RTX 2080 Ti (SM 7.5, FP16 compute, ~3.2-5.9 GB/GPU static VRAM)
- Optional --bf16 flag for A100/H100 (BF16 compute)
- Exact on-the-fly dequantization of ONLY active experts per batch:
  * Layers 0..19: NVFP4 (uint8 packed E2M1, low nibble = even, block_size=16,
    float8_e4m3fn scale, per-expert amax / outer_scale_denominator, Interleave(dim=1) on w13)
  * Layers 20..23: MXFP8 (float8_e4m3fn, block_size=32, uint8 ue8m0 scale 2**(s-127),
    Interleave(dim=1) on w13)
- Exact fp32 retention for router/sconv/attn_res/message_gate sensitive modules.
- Optional residual adapter hook support (for Stage 2/3 Engram / Bridge grafting).
"""
import os
import re
import safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, Inkling2LoopForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    get_relative_distance,
)

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

def _build_byte_to_e2m1(device):
    vals = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
    b = torch.arange(256, device=device)
    return torch.stack((vals[b & 0xF], vals[b >> 4]), dim=-1)  # (256, 2)


def _nvfp4_dequant_plain_impl(w_u8, scale_dt, byte_lut_dt, E: int, rows: int, cols: int):
    vals = byte_lut_dt[w_u8.long()].view(E, rows, scale_dt.shape[2], 16)
    return (vals * scale_dt.unsqueeze(-1)).reshape(E, rows, cols)

def _nvfp4_dequant_interleaved_impl(w_u8, scale_dt, byte_lut_dt, E: int, rows: int, cols: int):
    vals = byte_lut_dt[w_u8.long()].view(E, rows, scale_dt.shape[2], 16)
    out = (vals * scale_dt.unsqueeze(-1)).reshape(E, rows, cols)
    return out.reshape(E, rows // 2, 2, cols).transpose(1, 2).reshape(E, rows, cols)

def _softcapped_swiglu_impl(gate, up, g_cap: float, u_cap: float):
    g = gate.float()
    u = up.float()
    gs = g_cap * torch.tanh(g / g_cap)
    us = u_cap * torch.tanh(u / u_cap)
    return gs * torch.sigmoid(g) * us

# Eliminate torch._dynamo multi-GPU recompile_limit (8) fallback to eager
try:
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64
except Exception:
    pass

_NVFP4_DEQUANT_BY_DEV = {}
_SWIGLU_BY_DEV = {}

def _get_nvfp4_dequant_fn(dev: torch.device, interleave_rows: bool):
    key = (dev.index if dev.index is not None else -1, interleave_rows)
    fn = _NVFP4_DEQUANT_BY_DEV.get(key)
    if fn is None:
        base = _nvfp4_dequant_interleaved_impl if interleave_rows else _nvfp4_dequant_plain_impl
        try:
            fn = torch.compile(base)
        except Exception:
            fn = base
        _NVFP4_DEQUANT_BY_DEV[key] = fn
    return fn

def _get_swiglu_fn(dev: torch.device):
    key = dev.index if dev.index is not None else -1
    fn = _SWIGLU_BY_DEV.get(key)
    if fn is None:
        try:
            fn = torch.compile(_softcapped_swiglu_impl)
        except Exception:
            fn = _softcapped_swiglu_impl
        _SWIGLU_BY_DEV[key] = fn
    return fn


class PackedInkling2Experts(nn.Module):
    """Frozen packed NVFP4 (L0..19) or MXFP8 (L20..23) MoE experts with active-only dequant."""
    USE_GROUPED_MM = os.environ.get("USE_GROUPED_MM", "1") == "1"

    def __init__(
        self,
        config,
        w13_weight,
        w13_scale,
        w2_weight,
        w2_scale,
        w13_amax=None,
        w13_denom=None,
        w2_amax=None,
        w2_denom=None,
        compute_dtype=torch.float16,
    ):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.compute_dtype = compute_dtype
        self.is_nvfp4 = w13_amax is not None
        self.act_fn = Inkling2LoopSoftcappedSwiGLU(config)
        self.g_cap = float(config.mlp_gate_softcap)
        self.u_cap = float(config.mlp_up_softcap)

        # Register as non-trainable buffers (keeps VRAM low & requires_grad=False)
        self.register_buffer("w13_weight", w13_weight, persistent=True)
        self.register_buffer("w2_weight", w2_weight, persistent=True)
        if self.is_nvfp4:
            # Exact power-of-2 shift (/256) keeps dequantized FP16 weights in [-10.5, 10.5]
            # (zero FP16 matmul overflow while remaining lossless in FP16 exponent range!)
            self.register_buffer("w13_scale", (w13_scale.to(torch.float32) * (1.0 / 256.0)).to(compute_dtype), persistent=True)
            self.register_buffer("w2_scale", (w2_scale.to(torch.float32) * (1.0 / 256.0)).to(compute_dtype), persistent=True)
            self.register_buffer("w13_factor_1d", (w13_amax.float() / w13_denom.float() * 256.0).view(-1), persistent=True)
            self.register_buffer("w2_factor_1d", (w2_amax.float() / w2_denom.float() * 256.0).view(-1), persistent=True)
            self.register_buffer("byte_lut_dt", _build_byte_to_e2m1(w13_weight.device).to(compute_dtype), persistent=False)
        else:
            self.register_buffer("w13_scale", w13_scale, persistent=True)
            self.register_buffer("w2_scale", w2_scale, persistent=True)
            self.w13_factor_1d = None
            self.w2_factor_1d = None
            self.byte_lut_dt = None

    EXPERTS_CHUNK_NVFP4 = 8
    EXPERTS_CHUNK_MXFP8 = 8

    def _dequant_chunk(self, weight, scale, e0, e1, interleave_rows=False):
        E = e1 - e0
        rows = weight.shape[1]
        if self.is_nvfp4:
            cols = weight.shape[2] * 2
            fn = _get_nvfp4_dequant_fn(weight.device, interleave_rows)
            return fn(weight[e0:e1].to(torch.uint8), scale[e0:e1], self.byte_lut_dt, E, rows, cols)
        cols = weight.shape[2]
        w = weight[e0:e1].to(torch.float32)
        s = scale[e0:e1].to(torch.float32)
        vals = w.view(E, rows, s.shape[2], 32)
        vals = vals * torch.exp2(s - 127.0).unsqueeze(-1)
        out = vals.reshape(E, rows, cols).to(self.compute_dtype)
        if interleave_rows:
            out = out.reshape(E, rows // 2, 2, cols).transpose(1, 2).reshape(E, rows, cols)
        return out

    def _chunk_gemm(self, x_chunk, w_c, eslices, e0, E_c):
        if self.USE_GROUPED_MM and hasattr(torch, "_grouped_mm"):
            # Build cumulative token offsets of length E_c on GPU (handles 0-count & unaligned experts!)
            counts_c = [0] * E_c
            s_start = eslices[0][1]
            for eidx, s0, s1 in eslices:
                counts_c[eidx - e0] = s1 - s0
            offs_list = []
            acc = 0
            for c in counts_c:
                acc += c
                offs_list.append(acc)
            offs_t = torch.tensor(offs_list, dtype=torch.int32, device=x_chunk.device)
            return torch._grouped_mm(x_chunk, w_c.transpose(1, 2), offs=offs_t)
        parts = []
        s_base = eslices[0][1]
        for eidx, s0, s1 in eslices:
            parts.append(F.linear(x_chunk[s0 - s_base : s1 - s_base], w_c[eidx - e0]))
        return torch.cat(parts, dim=0)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        hs = hidden_states.to(self.compute_dtype)
        T, K = top_k_index.shape
        final_hidden_states = torch.zeros((T, hs.shape[-1]), dtype=torch.float32, device=hs.device)
        ch_sz = self.EXPERTS_CHUNK_NVFP4 if self.is_nvfp4 else self.EXPERTS_CHUNK_MXFP8

        with torch.no_grad():
            flat_exp = top_k_index.reshape(-1)
            valid_mask = (flat_exp >= 0) & (flat_exp < self.num_experts)
            valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            if valid_pos.numel() == 0:
                return final_hidden_states.to(orig_dtype)
            v_exp = flat_exp[valid_pos]
            order = torch.argsort(v_exp, stable=False)
            sorted_exp = v_exp[order]
            sorted_flat_pos = valid_pos[order]
            tok_idx = sorted_flat_pos // K
            w_sorted = top_k_weights.reshape(-1)[sorted_flat_pos].float().unsqueeze(-1)
            counts = torch.bincount(sorted_exp, minlength=self.num_experts).tolist()
            chunks = {}
            off = 0
            for eidx, c in enumerate(counts):
                if c > 0:
                    ch = eidx // ch_sz
                    chunks.setdefault(ch, []).append((eidx, off, off + c))
                    off += c

        hs_sorted = hs.index_select(0, tok_idx)
        if self.is_nvfp4:
            f13_all = self.w13_factor_1d[sorted_exp].unsqueeze(-1)
            f2_all = self.w2_factor_1d[sorted_exp].unsqueeze(-1)

        ch_keys = sorted(chunks.keys())

        # Pass 1: chunked fused compiled w13 dequant + grouped GEMM
        gu_parts = []
        for ch in ch_keys:
            e0 = ch * ch_sz
            e1 = min(self.num_experts, e0 + ch_sz)
            eslices = chunks[ch]
            w13_c = self._dequant_chunk(self.w13_weight, self.w13_scale, e0, e1, interleave_rows=True)
            gu_parts.append(self._chunk_gemm(hs_sorted[eslices[0][1] : eslices[-1][2]], w13_c, eslices, e0, e1 - e0))
            del w13_c
        gu_all = torch.cat(gu_parts, dim=0)
        del gu_parts

        # Single compiled softcapped SwiGLU across ALL active tokens
        if self.is_nvfp4:
            gu_f = gu_all.float() * f13_all
        else:
            gu_f = gu_all
        gate_all, up_all = gu_f.chunk(2, dim=-1)
        act_fn_c = _get_swiglu_fn(hs.device)
        act_all = act_fn_c(gate_all, up_all, self.g_cap, self.u_cap).to(self.compute_dtype)
        del gu_all, gu_f, gate_all, up_all

        # Pass 2: chunked compiled w2 dequant + grouped GEMM
        out_parts = []
        for ch in ch_keys:
            e0 = ch * ch_sz
            e1 = min(self.num_experts, e0 + ch_sz)
            eslices = chunks[ch]
            w2_c = self._dequant_chunk(self.w2_weight, self.w2_scale, e0, e1, interleave_rows=False)
            out_parts.append(self._chunk_gemm(act_all[eslices[0][1] : eslices[-1][2]], w2_c, eslices, e0, e1 - e0))
            del w2_c
        del act_all
        outs = torch.cat(out_parts, dim=0)
        del out_parts

        outs_f = outs.float()
        if self.is_nvfp4:
            outs_f = outs_f * f2_all
        outs_f = outs_f * w_sorted
        final_hidden_states.index_add_(0, tok_idx, outs_f)
        return final_hidden_states.to(orig_dtype)


def _map_non_expert_key(sf_key: str) -> str | None:
    """Exact rename matching transformers conversion_mapping['inkling2_loop_text']."""
    if sf_key.startswith("model.visual."):
        return None
    if ".mlp.experts." in sf_key:
        return None
    if sf_key in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"):
        return None
    if sf_key == "model.llm.unembed.weight":
        return "lm_head.weight"
    if not sf_key.startswith("model.llm."):
        return None

    k = "model." + sf_key[len("model.llm."):]
    if k == "model.embed.weight":
        return "model.embed_tokens.weight"
    if k == "model.embed_norm.weight":
        return "model.embed_tokens.embed_norm.weight"
    if k == "model.norm.weight":
        return "model.norm.weight"
    if k == "model.attn_res.output_query":
        return "model.final_input.query"

    m = re.match(r"^model\.attn_res\.attn_queries\.(\d+)$", k)
    if m:
        return f"model.layers.{int(m.group(1)) + 1}.attention_input.query"
    m = re.match(r"^model\.attn_res\.mlp_queries\.(\d+)$", k)
    if m:
        return f"model.layers.{int(m.group(1))}.mlp_input.query"

    # Loop message gates
    k = k.replace("controllers.attn.", "q_message_gate.")
    k = k.replace("controllers.k.", "k_message_gate.")
    k = k.replace("controllers.v.", "v_message_gate.")
    k = k.replace("controllers.mlp.", "mlp_message_gate.")
    k = k.replace("_message_gate.down_weight", "_message_gate.down_proj.weight")
    k = k.replace("_message_gate.gain_weight", "_message_gate.message_gate_proj.weight")
    k = k.replace("_message_gate.forget_weight", "_message_gate.forget_gate_proj.weight")

    # Attention / MLP / norms / sconv
    k = k.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias")
    k = k.replace(".attn.", ".self_attn.")
    k = k.replace("self_attn.wq_du", "self_attn.q_proj.linear")
    k = k.replace("self_attn.wk_dv", "self_attn.k_proj.linear")
    k = k.replace("self_attn.wv_dv", "self_attn.v_proj.linear")
    k = k.replace("self_attn.k_sconv.", "self_attn.k_proj.sconv.")
    k = k.replace("self_attn.v_sconv.", "self_attn.v_proj.sconv.")
    k = k.replace("self_attn.rel_logits_proj.", "self_attn.relative_position_bias.")
    k = k.replace("self_attn.wr_du", "self_attn.relative_position_bias.linear")
    k = k.replace("self_attn.q_l2_clip.", "self_attn.q_proj.norm.")
    k = k.replace("self_attn.rel_l2_clip.", "self_attn.relative_position_bias.norm.")
    k = k.replace("self_attn.wo_ud", "self_attn.o_proj.linear")
    k = k.replace("self_attn.gate_attn", "self_attn.o_proj.gate_proj")
    k = k.replace("self_attn.attn_sink_proj", "self_attn.sink_proj")
    k = k.replace("attn_sconv.", "post_attention_convolution.")
    k = k.replace("mlp_sconv.", "post_mlp_convolution.")
    k = re.sub(r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight", k)
    k = re.sub(r"(convolution|sconv)\.static_w", r"\1.static_weight", k)
    k = re.sub(r"(convolution|sconv)\.weight_proj", r"\1.weight_proj.weight", k)
    k = k.replace("mlp_norm", "post_attention_layernorm")
    k = k.replace("attn_norm", "input_layernorm")
    k = re.sub(r"(q|k|v)_input_norm", r"\1_input_layernorm", k)
    return k


def _should_keep_fp32(param_name: str) -> bool:
    fp32_substrings = (
        "e_score_correction_bias",
        "mlp.gate.weight",
        "post_attention_convolution",
        "post_mlp_convolution",
        "sconv.conv1d",
        "attention_input",
        "mlp_input",
        "final_input",
        "message_input",
        "message_gate_proj",
        "forget_gate_proj",
        "q_message_gate.down_proj",
        "k_message_gate.down_proj",
        "v_message_gate.down_proj",
        "mlp_message_gate.down_proj",
    )
    return any(s in param_name for s in fp32_substrings)


def _layer_to_device(layer_idx: int, num_gpus: int) -> torch.device:
    if num_gpus == 4:
        # Restored balanced [0..5 | 6..11 | 12..17 | 18..23] shard (unlocks B=4 with chunked CE + chunk-8 NVFP4!)
        if layer_idx < 6:
            return torch.device("cuda:0")
        elif layer_idx < 12:
            return torch.device("cuda:1")
        elif layer_idx < 18:
            return torch.device("cuda:2")
        else:
            return torch.device("cuda:3")
    per = max(1, (24 + num_gpus - 1) // num_gpus)
    return torch.device(f"cuda:{min(num_gpus - 1, layer_idx // per)}")


def _move_masks(masks: dict, dev: torch.device) -> dict:
    return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in masks.items()}


def _move_rel_dist(rd: dict, dev: torch.device) -> dict:
    out = {}
    for k, v in rd.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(dev)
        elif isinstance(v, (tuple, list)):
            out[k] = type(v)(x.to(dev) if isinstance(x, torch.Tensor) else x for x in v)
        else:
            out[k] = v
    return out


class ShardedInkling2Wrapper(nn.Module):
    """Wraps Inkling2LoopForCausalLM sharded across GPUs with optional layer residual hooks."""

    def __init__(self, model: Inkling2LoopForCausalLM, num_gpus: int, compute_dtype: torch.dtype):
        super().__init__()
        self.model = model
        self.config = model.config
        self.num_gpus = num_gpus
        self.compute_dtype = compute_dtype
        self.layer_devices = [_layer_to_device(i, num_gpus) for i in range(self.config.num_hidden_layers)]
        self.embed_device = self.layer_devices[0]
        self.head_device = self.layer_devices[-1]
        self.msg_device = self.layer_devices[self.config.loop_layer_index_start]
        self.layer_hooks = {}  # layer_idx -> callable(hidden_states, input_ids, pass_idx) -> hidden_states

    def _call_layer(self, layer_idx, decoder_layer, hidden_states, block_states, mask_map, rel_map, position_ids, cache, cache_offset=0, messages=None):
        dev = self.layer_devices[layer_idx]
        hidden_states = hidden_states.to(dev)
        block_states = block_states.to(dev)
        pos = position_ids.to(dev)
        attn_mask = mask_map[decoder_layer.attention_type]
        if isinstance(attn_mask, torch.Tensor):
            attn_mask = attn_mask.to(dev)
        conv_mask = mask_map["linear_attention"]
        if isinstance(conv_mask, torch.Tensor):
            conv_mask = conv_mask.to(dev)
        rel_dist = rel_map[decoder_layer.attention_type]
        if isinstance(rel_dist, torch.Tensor):
            rel_dist = rel_dist.to(dev)
        elif isinstance(rel_dist, (tuple, list)):
            rel_dist = type(rel_dist)(x.to(dev) if isinstance(x, torch.Tensor) else x for x in rel_dist)

        if messages is not None:
            messages = messages.to(dev) if isinstance(messages, torch.Tensor) else tuple(m.to(dev) if isinstance(m, torch.Tensor) else m for m in messages)
            return decoder_layer(
                hidden_states,
                block_states,
                messages,
                attention_mask=attn_mask,
                relative_distance=rel_dist,
                conv_mask=conv_mask,
                cache=cache,
                cache_offset=cache_offset,
                position_ids=pos,
            )
        return decoder_layer(
            hidden_states,
            block_states,
            attention_mask=attn_mask,
            relative_distance=rel_dist,
            conv_mask=conv_mask,
            cache=cache,
            position_ids=pos,
        )

    def forward(self, input_ids: torch.LongTensor, attention_mask=None, position_ids=None, use_cache=False, labels=None, use_grad_ckpt=False, timing_dict=None, return_per_token_nll=False):
        import time as _time
        tm = self.model.model
        cfg = self.config
        grad_enabled = torch.is_grad_enabled()
        min_grad_layer = min(self.layer_hooks.keys()) if (grad_enabled and self.layer_hooks) else -1
        t_mark = _time.perf_counter()

        with torch.set_grad_enabled(grad_enabled and min_grad_layer < 0):
            input_ids_cpu_or_e = input_ids.to(self.embed_device)
            inputs_embeds = tm.embed_tokens(input_ids_cpu_or_e).to(self.compute_dtype)

            cache = DynamicCache(config=cfg) if use_cache else None
            if position_ids is None:
                past_seen = cache.get_seq_length() if cache is not None else 0
                position_ids = (torch.arange(inputs_embeds.shape[1], device=self.embed_device) + past_seen).unsqueeze(0)

            mask_kwargs = {
                "config": cfg,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask.to(self.embed_device) if isinstance(attention_mask, torch.Tensor) else attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            relative_distance_mapping = {
                "full_attention": get_relative_distance(inputs_embeds, cache, is_sliding=False),
                "sliding_attention": get_relative_distance(inputs_embeds, cache, is_sliding=True),
            }

        loop_start = cfg.loop_layer_index_start
        loop_end = cfg.loop_layer_index_end
        num_loop_layers = loop_end - loop_start

        if cache is not None and len(cache.layers) == cfg.num_hidden_layers:
            loop_cache_layers = cache.layers[loop_start:loop_end]
            import copy
            cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (cfg.loop_num_passes - 1)]

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        def run_with_ckpt(fn, *args):
            if use_grad_ckpt and torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
            return fn(*args)

        # Pre-loop layers (layers <= min_grad_layer run under no_grad if hook is placed after them!)
        for idx in range(loop_start):
            dl = tm.layers[idx]
            need_grad = grad_enabled and (min_grad_layer < 0 or idx > min_grad_layer)
            with torch.set_grad_enabled(need_grad):
                h_in = hidden_states.to(self.layer_devices[idx])
                b_in = block_states.to(self.layer_devices[idx])
                if not need_grad:
                    h_in = h_in.detach()
                    b_in = b_in.detach()
                if need_grad and use_grad_ckpt:
                    new_h = run_with_ckpt(
                        lambda h, b, _i=idx, _dl=dl: self._call_layer(_i, _dl, h, b, causal_mask_mapping, relative_distance_mapping, position_ids, cache),
                        h_in, b_in,
                    )
                else:
                    new_h = self._call_layer(idx, dl, h_in, b_in, causal_mask_mapping, relative_distance_mapping, position_ids, cache)
                if dl.is_block_boundary:
                    block_states = torch.cat([b_in, h_in.unsqueeze(-2)], dim=-2)
                hidden_states = new_h
            if idx in self.layer_hooks:
                if idx == min_grad_layer and grad_enabled:
                    hidden_states = hidden_states.detach()
                    block_states = block_states.detach()
                hidden_states = self.layer_hooks[idx](hidden_states, input_ids, 0)

        if timing_dict is not None:
            torch.cuda.synchronize()
            timing_dict["pre_loop_s"] = round(_time.perf_counter() - t_mark, 4)
            t_mark = _time.perf_counter()

        pre_loop_h, pre_loop_b = hidden_states, block_states
        num_pre_loop_blocks = pre_loop_b.shape[-2]

        # Loop pass 0
        for idx in range(loop_start, loop_end):
            dl = tm.layers[idx]
            h_in = hidden_states.to(self.layer_devices[idx])
            b_in = block_states.to(self.layer_devices[idx])
            if use_grad_ckpt and torch.is_grad_enabled():
                new_h = run_with_ckpt(
                    lambda h, b, _i=idx, _dl=dl: self._call_layer(_i, _dl, h, b, causal_mask_mapping, relative_distance_mapping, position_ids, cache),
                    h_in, b_in,
                )
            else:
                new_h = self._call_layer(idx, dl, h_in, b_in, causal_mask_mapping, relative_distance_mapping, position_ids, cache)
            if dl.is_block_boundary:
                block_states = torch.cat([b_in, h_in.unsqueeze(-2)], dim=-2)
            hidden_states = new_h
            if idx in self.layer_hooks:
                hidden_states = self.layer_hooks[idx](hidden_states, input_ids, 0)

        # Loop passes 1..num_passes-1
        for loop_idx in range(1, cfg.loop_num_passes):
            prev_b = block_states[..., num_pre_loop_blocks + 1 :, :].to(self.msg_device)
            prev_h = hidden_states.to(self.msg_device)
            hidden_states, block_states = pre_loop_h, pre_loop_b
            cache_offset = cfg.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
            for loop_layer_idx, idx in enumerate(range(loop_start, loop_end)):
                dl = tm.layers[idx]
                messages = tm.message_input(prev_b, prev_h, loop_layer_idx)
                h_in = hidden_states.to(self.layer_devices[idx])
                b_in = block_states.to(self.layer_devices[idx])
                if use_grad_ckpt and torch.is_grad_enabled():
                    m_in = messages.to(self.layer_devices[idx])
                    new_h = run_with_ckpt(
                        lambda h, b, m, _i=idx, _dl=dl, _co=cache_offset: self._call_layer(_i, _dl, h, b, causal_mask_mapping, relative_distance_mapping, position_ids, cache, _co, m),
                        h_in, b_in, m_in,
                    )
                else:
                    new_h = self._call_layer(idx, dl, h_in, b_in, causal_mask_mapping, relative_distance_mapping, position_ids, cache, cache_offset, messages)
                if dl.is_block_boundary:
                    block_states = torch.cat([b_in, h_in.unsqueeze(-2)], dim=-2)
                hidden_states = new_h
                if idx in self.layer_hooks:
                    hidden_states = self.layer_hooks[idx](hidden_states, input_ids, loop_idx)

        if timing_dict is not None:
            torch.cuda.synchronize()
            timing_dict["loop_3x_s"] = round(_time.perf_counter() - t_mark, 4)
            t_mark = _time.perf_counter()

        # Post-loop layers
        for idx in range(loop_end, cfg.num_hidden_layers):
            dl = tm.layers[idx]
            h_in = hidden_states.to(self.layer_devices[idx])
            b_in = block_states.to(self.layer_devices[idx])
            if use_grad_ckpt and torch.is_grad_enabled():
                new_h = run_with_ckpt(
                    lambda h, b, _i=idx, _dl=dl: self._call_layer(_i, _dl, h, b, causal_mask_mapping, relative_distance_mapping, position_ids, cache),
                    h_in, b_in,
                )
            else:
                new_h = self._call_layer(idx, dl, h_in, b_in, causal_mask_mapping, relative_distance_mapping, position_ids, cache)
            if dl.is_block_boundary:
                block_states = torch.cat([b_in, h_in.unsqueeze(-2)], dim=-2)
            hidden_states = new_h
            if idx in self.layer_hooks:
                hidden_states = self.layer_hooks[idx](hidden_states, input_ids, 0)

        if timing_dict is not None:
            torch.cuda.synchronize()
            timing_dict["post_loop_s"] = round(_time.perf_counter() - t_mark, 4)
            t_mark = _time.perf_counter()

        h_head = hidden_states.to(self.head_device)
        b_head = block_states.to(self.head_device)
        h_head = tm.final_input(b_head, h_head)[0]
        h_head = tm.norm(h_head).to(self.compute_dtype)

        if labels is not None:
            # Chunked lm_head CE loss: keeps peak logits VRAM ~200 MB even at B=6..8!
            labels_d = labels.to(self.head_device)
            B_sz, S_sz = labels_d.shape
            shift_h = h_head[:, :-1, :].reshape(-1, h_head.shape[-1])
            shift_labels = labels_d[:, 1:].reshape(-1)
            n_tok = shift_labels.numel()
            chunk_sz = 256
            if return_per_token_nll and not torch.is_grad_enabled():
                pt_parts = []
                for c0 in range(0, n_tok, chunk_sz):
                    c1 = min(n_tok, c0 + chunk_sz)
                    lg = self.model.logit_softcap(self.model.lm_head(shift_h[c0:c1]).float())
                    pt_parts.append(F.cross_entropy(lg, shift_labels[c0:c1], reduction="none"))
                loss = torch.cat(pt_parts, dim=0).view(B_sz, S_sz - 1)
                logits = None
            else:
                loss_sum = torch.zeros((), dtype=torch.float32, device=self.head_device)
                def _chunk_ce(hc, lc):
                    lg = self.model.logit_softcap(self.model.lm_head(hc).float())
                    return F.cross_entropy(lg, lc, reduction="sum")
                for c0 in range(0, n_tok, chunk_sz):
                    c1 = min(n_tok, c0 + chunk_sz)
                    hc = shift_h[c0:c1]
                    lc = shift_labels[c0:c1]
                    if torch.is_grad_enabled() and hc.requires_grad:
                        loss_sum = loss_sum + torch.utils.checkpoint.checkpoint(_chunk_ce, hc, lc, use_reentrant=False)
                    else:
                        loss_sum = loss_sum + _chunk_ce(hc, lc)
                loss = loss_sum / max(n_tok, 1)
                logits = None
        else:
            logits = self.model.lm_head(h_head).float()
            logits = self.model.logit_softcap(logits)
            loss = None

        if timing_dict is not None:
            torch.cuda.synchronize()
            timing_dict["head_s"] = round(_time.perf_counter() - t_mark, 4)
        return logits, loss


def load_inkling2_frozen(meta_dir: str, safetensors_path: str, bf16: bool = False) -> ShardedInkling2Wrapper:
    # Prefer node-local /var/tmp cache when staged & complete (>19 GB) for fast loads
    local_cache = "/var/tmp/ink2_s6710110055/model-00001-of-00001.safetensors"
    if os.path.exists(local_cache) and os.path.getsize(local_cache) > 19_000_000_000:
        print(f"Using fast local cache: {local_cache}", flush=True)
        safetensors_path = local_cache
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    num_gpus = torch.cuda.device_count()
    assert num_gpus >= 1, "Need at least 1 CUDA GPU"

    cfg = AutoConfig.from_pretrained(meta_dir)
    tc = cfg.text_config
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(tc)

    # First replace each layer's experts module with empty placeholder before materializing
    target_params = dict(model.named_parameters())
    target_buffers = dict(model.named_buffers())
    expected_non_exp = {k for k in target_params if ".mlp.experts." not in k}
    loaded_non_exp = set()

    with safetensors.safe_open(safetensors_path, framework="pt", device="cpu") as f:
        sf_keys = list(f.keys())

        # Assign non-expert tensors directly to their target GPU device & dtype
        t_ne = os.times().elapsed
        print(f"  Loading {len(sf_keys)} safetensors keys from {safetensors_path}...", flush=True)
        for sk in sf_keys:
            tk = _map_non_expert_key(sk)
            if tk is None:
                continue
            is_buf = tk in target_buffers
            if not is_buf and tk not in target_params:
                raise KeyError(f"Unmapped/unexpected tensor {sk} -> {tk}")
            t = f.get_tensor(sk)
            if tk == "lm_head.weight":
                t = t[: tc.unpadded_vocab_size].contiguous()
            # Determine device
            m = re.match(r"^model\.layers\.(\d+)\.", tk)
            if m:
                dev = _layer_to_device(int(m.group(1)), num_gpus)
            elif tk.startswith("model.embed_tokens"):
                dev = _layer_to_device(0, num_gpus)
            else:
                dev = _layer_to_device(tc.num_hidden_layers - 1, num_gpus)
            dt = torch.float32 if _should_keep_fp32(tk) else compute_dtype
            t = t.to(dtype=dt, device=dev)
            # Assign into module via parent attr
            parts = tk.split(".")
            mod = model
            for p in parts[:-1]:
                mod = getattr(mod, p)
            if is_buf:
                mod.register_buffer(parts[-1], t, persistent=True)
            else:
                setattr(mod, parts[-1], nn.Parameter(t, requires_grad=False))
                loaded_non_exp.add(tk)

        # Merge middle_cycle_cross_pass_queries + middle_cycle_cross_pass_kv_queries -> model.message_input.query
        q_main = f.get_tensor("model.llm.middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
        q_kv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
        merged_q = torch.cat([q_main[:, :1], q_kv, q_main[:, 1:]], dim=1).contiguous()
        msg_dev = _layer_to_device(tc.loop_layer_index_start, num_gpus)
        model.model.message_input.query = nn.Parameter(merged_q.to(device=msg_dev, dtype=torch.float32), requires_grad=False)
        loaded_non_exp.add("model.message_input.query")

        missing = expected_non_exp - loaded_non_exp
        if missing:
            raise KeyError(f"Missing non-expert params ({len(missing)}): {sorted(missing)[:10]}")

        # Materialize any remaining meta buffers (check LIVE model.named_buffers(), NOT stale pre-load snapshot!)
        for bk, bv in list(model.named_buffers()):
            if bv.is_meta:
                parts = bk.split(".")
                mod = model
                for p in parts[:-1]:
                    mod = getattr(mod, p)
                m = re.match(r"^model\.layers\.(\d+)\.", bk)
                dev = _layer_to_device(int(m.group(1)), num_gpus) if m else _layer_to_device(0, num_gpus)
                setattr(mod, parts[-1], torch.zeros(bv.shape, dtype=bv.dtype, device=dev))

        # Load packed experts onto each layer's GPU
        print(f"  Non-experts loaded in {os.times().elapsed - t_ne:.1f}s; loading packed experts...", flush=True)
        for i in range(tc.num_hidden_layers):
            if i % 6 == 0:
                print(f"    experts L{i}..L{min(23, i+5)} -> {_layer_to_device(i, num_gpus)}", flush=True)
            dev = _layer_to_device(i, num_gpus)
            pref = f"model.llm.layers.{i}.mlp.experts."
            w13_w = f.get_tensor(pref + "w13_weight").to(dev)
            w13_s = f.get_tensor(pref + "w13_weight_scale").to(dev)
            w2_w = f.get_tensor(pref + "w2_weight").to(dev)
            w2_s = f.get_tensor(pref + "w2_weight_scale").to(dev)
            if (pref + "w13_weight_amax") in sf_keys:
                w13_a = f.get_tensor(pref + "w13_weight_amax").to(dev)
                w13_d = f.get_tensor(pref + "w13_weight_outer_scale_denominator").to(dev)
                w2_a = f.get_tensor(pref + "w2_weight_amax").to(dev)
                w2_d = f.get_tensor(pref + "w2_weight_outer_scale_denominator").to(dev)
            else:
                w13_a = w13_d = w2_a = w2_d = None
            packed = PackedInkling2Experts(
                tc, w13_w, w13_s, w2_w, w2_s,
                w13_amax=w13_a, w13_denom=w13_d,
                w2_amax=w2_a, w2_denom=w2_d,
                compute_dtype=compute_dtype,
            )
            model.model.layers[i].mlp.experts = packed

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for li in range(tc.num_hidden_layers):
        b_std = float(model.model.layers[li].mlp.gate.e_score_correction_bias.float().std().item())
        assert b_std > 0.005, f"BUG GUARD: L{li} e_score_correction_bias std={b_std:.6f} <= 0.005!"
    return ShardedInkling2Wrapper(model, num_gpus=num_gpus, compute_dtype=compute_dtype)
