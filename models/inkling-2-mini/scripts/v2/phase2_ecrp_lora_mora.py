#!/usr/bin/env python3
"""Phase 2: LoRA-Aware Pass-Aware ECRP + MoRA Zero-Requant Router Bias Calibration ($0.00 Nillapat).

1. Loads full native 19 GB Inkling-2-Mini safetensors onto free RTX 2080 Ti GPUs.
2. Merges S2v3 Thinking Attention LoRA (ckpts/s2v3/final_lora.pt, exact 120 modules, r=32, alpha=64 -> scale=2.0)
   directly into wrapper.model in FP32 before profiling & calibration.
3. Injects Soft-Thresholded Sparse Engram (SubMoE-Inkling-v2-kl-sparse-dropin.engram) with exact Donoho
   shifted soft-thresholding tau* matching llama-engram.cpp bit-for-bit:
       gate = ReLU((sigmoid(dot) - tau*) / (1 - tau*)) * occ
4. Runs Pass-Aware 5-Pillar (th, en, py, tool, ifeval) profiling (OFF vs Sparse-Gate Engram ON),
   strictly protecting Loop L6..L17 pass-specialists via max(p0, p1, p2), comparing:
     - BlindON_PA   (OFF-profiled pass-aware 5-pillar REAP — mandatory ablation control)
     - ECRP_Pure    (ON-profiled pass-aware 5-pillar REAP — zero cos_eng bug!)
     - ECRP_Guarded (ECRP_Pure + 0.15 * clip(e_drop, 0, 1) strictly on bottom-50% reasoning experts)
   Evaluates all 3 with 100% EXACT SLICED-GGUF ROUTING (masking dropped experts BEFORE top-k, selecting
   top-8 from surviving K experts just like llama.cpp!) across K in {108, 104, 96}.
5. Runs MoRA-Style Zero-Requant Router Bias Calibration (ONLY 24 x K scalar e_score_correction_bias
   floats = ~10 KB total, 100% weights frozen!) via exact hard-forward + STE soft-selection gradient
   with L2 anchor to original bias on disjoint 5-pillar calibration chunks, then strictly verifies
   BEFORE vs AFTER on held-out 5-pillar Val PPL (exact hard top-k, zero STE!).
   Honest gate: saves both original and calibrated biases; sets use_mora=True ONLY if Val Macro5 PPL drops!
"""
import argparse
import json
import math
import os
import random
import struct
import sys
import time
import types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = os.path.expanduser("~/submoe-inkling2-loop/scripts")
sys.path.insert(0, SCRIPT_DIR)
from inkling2_pt_loader import load_inkling2_frozen, _get_swiglu_fn
from s2_common import META, SF, DATA_S2, load_val_sets

S2V3_LORA_PT = os.path.expanduser("~/submoe-inkling2-loop/ckpts/s2v3/final_lora.pt")
ENGRAM_PATH = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/SubMoE-Inkling-v2-kl-sparse-dropin.engram")
BOX_B_PATH = os.path.expanduser("~/submoe-inkling2-loop/data/box_b_v3_thinking.jsonl")


class RMSNormFP32(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32, device=device), requires_grad=False)
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class HostOffloadedSparseEngramSite(nn.Module):
    def __init__(self, layer_idx, mults_u64, n_orders, nb, hd, hs, mdr, occ_u8, tbls_f16, dense_w, device,
                 scale: float = 1.0, gate_threshold: float = 0.0):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.mults = [int(np.uint64(m).view(np.int64)) for m in mults_u64]
        self.n_orders = tuple(int(x) for x in n_orders)
        self.num_buckets = int(nb)
        self.head_dim = int(hd)
        self.emb_dim = self.head_dim * len(self.n_orders)
        self.hidden_size = int(hs)
        self.max_delta_ratio = float(mdr)
        self.scale = float(scale)
        self.gate_threshold = float(gate_threshold)
        self.dev = device

        self.occ_cpu = torch.from_numpy(occ_u8)
        self.tables_cpu = [torch.from_numpy(t) for t in tbls_f16]

        self.e_norm = RMSNormFP32(self.emb_dim, device=device)
        self.h_norm = RMSNormFP32(self.hidden_size, device=device)
        self.k_proj = nn.Linear(self.emb_dim, 256, bias=False, device=device, dtype=torch.float32)
        self.q_proj = nn.Linear(self.hidden_size, 256, bias=False, device=device, dtype=torch.float32)
        self.q_norm = RMSNormFP32(256, device=device)
        self.k_norm = RMSNormFP32(256, device=device)
        self.out_proj = nn.Linear(self.emb_dim, self.hidden_size, bias=False, device=device, dtype=torch.float32)
        for mn in ("e_norm", "h_norm", "k_proj", "q_proj", "q_norm", "k_norm", "out_proj"):
            m = getattr(self, mn)
            m.weight.data.copy_(dense_w[f"{mn}.weight"].to(dtype=torch.float32, device=device))
            m.weight.requires_grad_(False)

    def __call__(self, h: torch.Tensor, input_ids: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        with torch.no_grad():
            ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64)
            B, S = ids_cpu.shape
            emb_parts = []
            occ_any = None
            for oi, n in enumerate(self.n_orders):
                mixed = ids_cpu * self.mults[0]
                for j in range(1, n):
                    shifted = F.pad(ids_cpu[:, :-j], (j, 0), value=0) if S > j else torch.zeros_like(ids_cpu)
                    mixed = mixed ^ (shifted * self.mults[j])
                idx_t = torch.remainder(mixed & 0x7FFFFFFFFFFFFFFF, self.num_buckets)
                mask = (self.occ_cpu[oi][idx_t] > 0).float()
                occ_any = mask if occ_any is None else torch.maximum(occ_any, mask)
                emb_parts.append(F.embedding(idx_t, self.tables_cpu[oi]).float() * mask.unsqueeze(-1))
            eng = torch.cat(emb_parts, dim=-1).to(self.dev, non_blocking=True)
            occ_gpu = occ_any.to(self.dev, non_blocking=True)
            en = self.e_norm(eng)
            k = self.k_norm(self.k_proj(en))
            out_en = self.out_proj(en)

        # Allow residual-stream gradients through hf during MoRA calibration while Engram weights stay frozen
        hf = h.float()
        q = self.q_norm(self.q_proj(self.h_norm(hf)))
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(256.0))
        if 0.0 < self.gate_threshold < 1.0:
            inv = 1.0 / (1.0 - self.gate_threshold)
            gate = torch.relu((gate - self.gate_threshold) * inv)
        gate = gate * occ_gpu.unsqueeze(-1)
        delta = gate * out_en
        h_n = hf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        d_n = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ratio = d_n / h_n
        delta = delta * ((self.max_delta_ratio * torch.tanh(ratio / self.max_delta_ratio)) / ratio)
        if self.scale != 1.0:
            delta = delta * self.scale
        return (hf + delta).to(h.dtype)


def load_s1engr01_host(path: str, layer_devices, scale: float = 1.0, gate_threshold: float = 0.0):
    with open(path, "rb") as f:
        fields = struct.unpack("<8sIIIIIIIf8i8iI", f.read(108))
        assert fields[0] == b"S1ENGR01"
        n_sites, n_orders, nb, hd, ed, qd, hs = fields[1:8]
        mdr = fields[8]
        sids = list(fields[9:17])[:n_sites]
        ords = list(fields[17:25])[:n_orders]
        shapes = (
            ("e_norm.weight", (ed,)), ("h_norm.weight", (hs,)), ("k_proj.weight", (qd, ed)),
            ("q_proj.weight", (qd, hs)), ("q_norm.weight", (qd,)), ("k_norm.weight", (qd,)),
            ("out_proj.weight", (hs, ed)),
        )
        sites = {}
        for li in sids:
            mults = np.frombuffer(f.read(64), dtype=np.uint64).copy()
            dw = {}
            for name, shp in shapes:
                cnt = int(np.prod(shp))
                dw[name] = torch.from_numpy(np.frombuffer(f.read(cnt * 4), dtype=np.float32).copy().reshape(shp))
            occ = np.frombuffer(f.read(n_orders * nb), dtype=np.uint8).copy().reshape(n_orders, nb)
            tbls = [np.frombuffer(f.read(nb * hd * 2), dtype=np.float16).copy().reshape(nb, hd) for _ in range(n_orders)]
            sites[li] = HostOffloadedSparseEngramSite(
                li, mults, ords, nb, hd, hs, mdr, occ, tbls, dw, layer_devices[li],
                scale=scale, gate_threshold=gate_threshold,
            )
        return sites


def merge_s2v3_lora(wrapper, lora_pt_path: str) -> dict:
    ckpt = torch.load(lora_pt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    lora = ckpt["lora"]
    scale = float(meta["alpha"]) / float(meta["r"])
    rel_norms = []
    merged = 0
    for mod_name, ab in lora.items():
        mod = wrapper.model.get_submodule(mod_name)
        w = mod.weight.data
        A = ab["A"].to(device=w.device, dtype=torch.float32)
        B = ab["B"].to(device=w.device, dtype=torch.float32)
        delta = (B @ A) * scale
        assert delta.shape == w.shape, f"Shape mismatch on {mod_name}: {delta.shape} vs {w.shape}"
        wf = w.float()
        rel_norms.append(float(delta.norm().item() / (wf.norm().item() + 1e-12)))
        mod.weight.data.copy_((wf + delta).to(w.dtype))
        merged += 1
    assert merged == len(lora) == 120, f"Expected 120 LoRA modules, merged {merged}"
    info = {
        "lora_pt": lora_pt_path,
        "r": int(meta["r"]),
        "alpha": float(meta["alpha"]),
        "scale": scale,
        "merged_modules": merged,
        "rel_norm_min": round(min(rel_norms), 6),
        "rel_norm_mean": round(sum(rel_norms) / len(rel_norms), 6),
        "rel_norm_max": round(max(rel_norms), 6),
    }
    print(
        f"  [S2v3 LoRA MERGED] {merged}/120 modules (r={info['r']}, alpha={info['alpha']}, "
        f"rel_norm mean={info['rel_norm_mean']:.5f} max={info['rel_norm_max']:.5f})",
        flush=True,
    )
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-tau", type=float, required=True, help="Winning tau* from Phase 1")
    ap.add_argument("--layer-scale", type=float, default=1.0)
    ap.add_argument("--k-list", default="108,104,96")
    ap.add_argument("--mora-k-list", default="108,104,96")
    ap.add_argument("--mora-steps", type=int, default=120)
    ap.add_argument("--mora-lr", type=float, default=1e-2)
    ap.add_argument("--mora-l2", type=float, default=0.05)
    ap.add_argument("--mora-temp", type=float, default=0.10)
    ap.add_argument("--mora-clip", type=float, default=0.20)
    ap.add_argument("--skip-mora", action="store_true", help="Skip MoRA bias calibration and preserve exact native biases")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/results/phase2_ecrp_lora_mora"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    mora_k_list = [int(x.strip()) for x in args.mora_k_list.split(",") if x.strip()]

    print(
        f"=== [PHASE 2: LoRA-AWARE PASS-AWARE ECRP + MoRA BIAS CALIBRATION] "
        f"(tau*={args.gate_tau:.3f}, scale={args.layer_scale:.2f}, K={k_list}) ===",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(META, use_fast=True)
    wrapper = load_inkling2_frozen(META, SF, bf16=False)
    for p in wrapper.model.parameters():
        p.requires_grad_(False)

    lora_info = merge_s2v3_lora(wrapper, S2V3_LORA_PT)

    n_layers = wrapper.config.num_hidden_layers
    n_exp = wrapper.config.n_routed_experts
    ls = wrapper.config.loop_layer_index_start
    le = wrapper.config.loop_layer_index_end
    n_passes = wrapper.config.loop_num_passes
    engram_sites = load_s1engr01_host(
        ENGRAM_PATH, wrapper.layer_devices, scale=args.layer_scale, gate_threshold=args.gate_tau,
    )
    print(f"Loaded Inkling-2-Mini + S2v3 LoRA + Sparse Engram (tau={args.gate_tau}) in {time.perf_counter()-t0:.1f}s", flush=True)

    orig_biases = [wrapper.model.model.layers[li].mlp.gate.e_score_correction_bias.detach().clone() for li in range(n_layers)]
    b_stds = [float(b.float().std().item()) for b in orig_biases]
    assert min(b_stds) > 0.005, f"BUG GUARD: zeroed e_score_correction_bias detected! min_std={min(b_stds):.6f}"
    print(f"  [BIAS CHECK OK] 24/24 e_score_correction_bias loaded (std min={min(b_stds):.4f} max={max(b_stds):.4f})", flush=True)

    DOMS = ("th", "en", "py", "tool", "ifeval", "math")
    inst = {
        "mode": "eval",
        "domain": "th",
        "engram_on": False,
        "keep_bool": None,
        "mora_biases": None,
        "mora_temp": args.mora_temp,
        "call_cnt": [0] * n_layers,
        "prof": {},
    }

    def reset_prof():
        inst["prof"] = {
            tag: {
                "reap_dom": {d: np.zeros((n_layers, n_exp), dtype=np.float64) for d in DOMS},
                "reap_pass": np.zeros((n_layers, n_passes, n_exp), dtype=np.float64),
            }
            for tag in ("off", "on")
        }

    def make_router_fwd(li: int):
        def patched_router_forward(self, hidden_states: torch.Tensor):
            hs = hidden_states.float()
            flat = hs.reshape(-1, self.hidden_dim)
            logits = F.linear(flat, self.weight)
            scores = self.score_fn(logits)
            bias = inst["mora_biases"][li] if (inst["mora_biases"] is not None and li in inst["mora_biases"]) else self.e_score_correction_bias
            sel = scores + bias
            if inst["keep_bool"] is not None and li in inst["keep_bool"]:
                sel = sel.masked_fill(~inst["keep_bool"][li].unsqueeze(0), -1e9)
            indices = torch.topk(sel, self.top_k, dim=-1, sorted=False).indices
            weights = scores.gather(1, indices)
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            if inst["mode"] == "mora_train":
                p_sel = torch.softmax(sel / inst["mora_temp"], dim=-1).gather(1, indices)
                p_sel = p_sel / (p_sel.sum(dim=-1, keepdim=True) + 1e-12)
                weights = weights * (p_sel / (p_sel.detach() + 1e-12))
            return logits, weights * self.routed_scaling_factor, indices
        return patched_router_forward

    def make_inst_fwd(li: int):
        is_loop = (ls <= li < le)
        def instrumented_forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            pass_idx = (inst["call_cnt"][li] % n_passes) if is_loop else 0
            inst["call_cnt"][li] += 1

            orig_dtype = hidden_states.dtype
            hs_in = hidden_states.to(self.compute_dtype)
            T, K = top_k_index.shape
            ch_sz = self.EXPERTS_CHUNK_NVFP4 if self.is_nvfp4 else self.EXPERTS_CHUNK_MXFP8

            with torch.no_grad():
                flat_exp = top_k_index.reshape(-1)
                valid_mask = (flat_exp >= 0) & (flat_exp < self.num_experts)
                valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                if valid_pos.numel() == 0:
                    return torch.zeros((T, hs_in.shape[-1]), dtype=orig_dtype, device=hs_in.device)
                v_exp = flat_exp[valid_pos]
                order = torch.argsort(v_exp, stable=False)
                sorted_exp = v_exp[order]
                sorted_flat_pos = valid_pos[order]
                tok_idx = sorted_flat_pos // K
                counts = torch.bincount(sorted_exp, minlength=self.num_experts).tolist()
                chunks = {}
                off = 0
                for eidx, c in enumerate(counts):
                    if c > 0:
                        ch = eidx // ch_sz
                        chunks.setdefault(ch, []).append((eidx, off, off + c))
                        off += c

            w_sorted = top_k_weights.reshape(-1)[sorted_flat_pos].float().unsqueeze(-1)

            with torch.no_grad():
                hs_sorted = hs_in.detach().index_select(0, tok_idx)
                if self.is_nvfp4:
                    f13_all = self.w13_factor_1d[sorted_exp].unsqueeze(-1)
                    f2_all = self.w2_factor_1d[sorted_exp].unsqueeze(-1)
                ch_keys = sorted(chunks.keys())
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
                gu_f = (gu_all.float() * f13_all) if self.is_nvfp4 else gu_all
                gate_all, up_all = gu_f.chunk(2, dim=-1)
                act_all = _get_swiglu_fn(hs_in.device)(gate_all, up_all, self.g_cap, self.u_cap).to(self.compute_dtype)
                del gu_all, gu_f, gate_all, up_all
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

                if inst["mode"] == "profile":
                    tag = "on" if inst["engram_on"] else "off"
                    pbuf = inst["prof"][tag]
                    reap_v = w_sorted.squeeze(-1) * outs_f.norm(dim=-1)
                    e_reap = torch.zeros(self.num_experts, dtype=torch.float32, device=hs_in.device)
                    e_reap.index_add_(0, sorted_exp, reap_v)
                    e_np = e_reap.cpu().numpy()
                    pbuf["reap_dom"][inst["domain"]][li] += e_np
                    pbuf["reap_pass"][li, pass_idx] += e_np

            weighted_outs = outs_f * w_sorted
            final_hidden_states = torch.zeros((T, hs_in.shape[-1]), dtype=torch.float32, device=hs_in.device)
            final_hidden_states = final_hidden_states.index_add(0, tok_idx, weighted_outs)
            return final_hidden_states.to(orig_dtype)
        return instrumented_forward

    for li in range(n_layers):
        gate_mod = wrapper.model.model.layers[li].mlp.gate
        gate_mod.forward = types.MethodType(make_router_fwd(li), gate_mod)
        exp_mod = wrapper.model.model.layers[li].mlp.experts
        exp_mod.forward = types.MethodType(make_inst_fwd(li), exp_mod)

    def set_engram(on: bool, full_grad: bool = False):
        inst["engram_on"] = on
        hooks = dict(engram_sites) if on else {}
        if full_grad:
            hooks[-1] = None
        wrapper.layer_hooks = hooks

    calib_by_dom = {}
    for dom, n_take in (("th", 12), ("en", 9), ("py", 9)):
        arr = []
        with open(os.path.join(DATA_S2, f"train_{dom}.jsonl"), encoding="utf-8") as f:
            for line in f:
                if len(arr) >= n_take:
                    break
                ids = tok.encode(json.loads(line)["text"], add_special_tokens=False)
                if len(ids) >= 512:
                    arr.append(ids[:512])
        calib_by_dom[dom] = torch.tensor(arr, dtype=torch.long)

    tool_srcs = {"DeepSeek-V4.1-Flash-Agentic", "step2b_When2Call", "UltraData-Search-Agent", "Nemotron-SFT-SWE-v3"}
    cal_tool, cal_if, val_tool, val_if = [], [], [], []
    with open(BOX_B_PATH, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            src = r.get("source", "")
            is_tool = src in tool_srcs
            is_if = "ifeval" in src.lower()
            if not (is_tool or is_if):
                continue
            ids = tok.encode(r["text"], add_special_tokens=False)
            if len(ids) < 512:
                continue
            blk = ids[:512]
            if idx < 1500:
                if is_tool and len(cal_tool) < 10:
                    cal_tool.append(blk)
                elif is_if and len(cal_if) < 10:
                    cal_if.append(blk)
            else:
                if is_tool and len(val_tool) < 12:
                    val_tool.append(blk)
                elif is_if and len(val_if) < 12:
                    val_if.append(blk)
            if len(cal_tool) >= 10 and len(cal_if) >= 10 and len(val_tool) >= 12 and len(val_if) >= 12:
                break
    calib_by_dom["tool"] = torch.tensor(cal_tool, dtype=torch.long)
    calib_by_dom["ifeval"] = torch.tensor(cal_if, dtype=torch.long)

    def build_synthetic_math_blocks(seed: int, n_blocks: int):
        """100% leak-free deterministic EN+TH multi-step arithmetic & word-problem blocks (512 tok each)."""
        rng = random.Random(seed)
        pieces = []
        for idx in range(n_blocks * 12):
            kind = idx % 8
            if kind == 0:
                a, b, c = rng.randint(12, 980), rng.randint(11, 490), rng.randint(3, 29)
                pieces.append(
                    f"Problem: Compute ({a} + {b}) * {c} step by step.\n"
                    f"<think>First add {a} + {b} = {a+b}. Next multiply {a+b} * {c} = {(a+b)*c}.</think>\n"
                    f"Step 1: {a} + {b} = {a+b}\nStep 2: {a+b} × {c} = {(a+b)*c}\n\\boxed{{{(a+b)*c}}}\n\n"
                )
            elif kind == 1:
                q, d = rng.randint(4, 65), rng.randint(3, 37)
                n = q * d
                k = rng.randint(2, 19)
                pieces.append(
                    f"Problem: A batch of {n} items is split equally into {d} boxes, and {k} boxes are shipped. How many items are shipped?\n"
                    f"<think>Items per box = {n} / {d} = {q}. Shipped items = {q} * {k} = {q*k}.</think>\n"
                    f"{n} ÷ {d} = {q} items/box; {q} × {k} = {q*k} items.\n\\boxed{{{q*k}}}\n\n"
                )
            elif kind == 2:
                p = rng.choice([5, 8, 10, 12, 15, 20, 25])
                base = rng.randint(2, 40) * 100
                inc = base * p // 100
                pieces.append(
                    f"โจทย์: สินค้าราคา {base} บาท ปรับราคาขึ้น {p}% ราคาใหม่กี่บาท?\n"
                    f"<think>คิด {p}% ของ {base} = {base} * {p} / 100 = {inc}. ราคาใหม่ = {base} + {inc} = {base+inc}.</think>\n"
                    f"ส่วนเพิ่ม = {base} × {p}% = {inc} บาท รวมเป็น {base} + {inc} = {base+inc} บาท\n\\boxed{{{base+inc}}}\n\n"
                )
            elif kind == 3:
                w, l, h = rng.randint(10, 95), rng.randint(10, 120), rng.randint(5, 60)
                area = w * l
                vol = area * h
                pieces.append(
                    f"โจทย์: ถังทรงสี่เหลี่ยมกว้าง {w} ซม. ยาว {l} ซม. สูง {h} ซม. มีปริมาตรกี่ลูกบาศก์เซนติเมตร?\n"
                    f"<think>พื้นที่ฐาน = {w} * {l} = {area}. ปริมาตร = {area} * {h} = {vol}.</think>\n"
                    f"ปริมาตร = {w} × {l} × {h} = {area} × {h} = {vol} ลบ.ซม.\n\\boxed{{{vol}}}\n\n"
                )
            elif kind == 4:
                r1, r2 = rng.randint(2, 11), rng.randint(3, 13)
                unit = rng.randint(4, 25)
                tot = (r1 + r2) * unit
                pieces.append(
                    f"Problem: Two quantities are in ratio {r1}:{r2} with total {tot}. Find each part.\n"
                    f"<think>Total parts = {r1} + {r2} = {r1+r2}. One part = {tot} / {r1+r2} = {unit}. First = {r1}*{unit} = {r1*unit}, second = {r2}*{unit} = {r2*unit}.</think>\n"
                    f"Parts: {r1*unit} and {r2*unit}. Check: {r1*unit} + {r2*unit} = {tot}.\n\\boxed{{{r1*unit}}}\n\n"
                )
            elif kind == 5:
                a = rng.randint(2, 12)
                b = rng.randint(2, 12)
                # 1/a + 1/b = (a+b)/(a*b)
                num, den = a + b, a * b
                g = math.gcd(num, den)
                rn, rd = num // g, den // g
                pieces.append(
                    f"Problem: Pipe A fills a tank in {a} hours and Pipe B in {b} hours. Together rate = 1/{a} + 1/{b}.\n"
                    f"<think>1/{a} + 1/{b} = ({b}+{a})/({a}*{b}) = {num}/{den} = {rn}/{rd}. Time = {rd}/{rn} = {rd/rn:.2f} hours.</think>\n"
                    f"Combined rate = {rn}/{rd} tank/hr, time = {rd}/{rn} hours.\n\\boxed{{{rd}/{rn}}}\n\n"
                )
            elif kind == 6:
                p1, n1 = rng.randint(12, 95) + 0.5, rng.randint(2, 9)
                p2, n2 = rng.randint(15, 85) + 0.25, rng.randint(2, 9)
                s1, s2 = round(p1 * n1, 2), round(p2 * n2, 2)
                st = round(s1 + s2, 2)
                pieces.append(
                    f"Problem: Buy {n1} notebooks at ${p1:.2f} and {n2} pens at ${p2:.2f}. Find total cost.\n"
                    f"<think>{n1} * {p1:.2f} = {s1:.2f}; {n2} * {p2:.2f} = {s2:.2f}; total = {s1:.2f} + {s2:.2f} = {st:.2f}.</think>\n"
                    f"Total = ${s1:.2f} + ${s2:.2f} = ${st:.2f}\n\\boxed{{{st:.2f}}}\n\n"
                )
            else:
                P = rng.choice([1000, 2000, 5000, 8000, 12000, 20000])
                r = rng.choice([5, 10, 20])
                y1 = P * (100 + r) // 100
                y2 = y1 * (100 + r) // 100
                pieces.append(
                    f"โจทย์: ฝากเงิน {P} บาท ดอกเบี้ยทบต้นปีละ {r}% ครบ 2 ปีได้เงินรวมเท่าไร?\n"
                    f"<think>ปีที่ 1: {P} * (1 + {r}/100) = {y1}. ปีที่ 2: {y1} * (1 + {r}/100) = {y2}.</think>\n"
                    f"ครบ 2 ปี = {y2} บาท\n\\boxed{{{y2}}}\n\n"
                )
        ids = tok.encode("".join(pieces), add_special_tokens=False)
        blocks = [ids[i * 512 : (i + 1) * 512] for i in range(n_blocks)]
        assert len(blocks) == n_blocks and all(len(b) == 512 for b in blocks)
        return torch.tensor(blocks, dtype=torch.long)

    calib_by_dom["math"] = build_synthetic_math_blocks(seed=202601, n_blocks=12)
    val_math = build_synthetic_math_blocks(seed=202602, n_blocks=12)

    raw_val = load_val_sets()
    val_by_dom = {}
    for dom, n_take in (("th", 20), ("en", 14), ("py", 14)):
        arr = []
        for it in raw_val[dom]:
            if len(arr) >= n_take:
                break
            ids = tok.encode(it["text"], add_special_tokens=False)
            if len(ids) >= 512:
                arr.append(ids[:512])
        val_by_dom[dom] = torch.tensor(arr, dtype=torch.long)
    val_by_dom["tool"] = torch.tensor(val_tool, dtype=torch.long)
    val_by_dom["ifeval"] = torch.tensor(val_if, dtype=torch.long)
    val_by_dom["math"] = val_math

    @torch.no_grad()
    def eval_5pillar(engram_on: bool, keep_bool=None, mora_biases=None):
        inst["mode"] = "eval"
        inst["keep_bool"] = keep_bool
        inst["mora_biases"] = mora_biases
        set_engram(engram_on, full_grad=False)
        out = {}
        for dom in DOMS:
            ten = val_by_dom[dom]
            ns, tc = 0.0, 0
            for i0 in range(0, ten.shape[0], 4):
                xb = ten[i0 : i0 + 4]
                inst["call_cnt"] = [0] * n_layers
                _, pt = wrapper(xb, labels=xb, return_per_token_nll=True)
                ns += float(pt.sum().item())
                tc += int(pt.numel())
            out[dom] = round(math.exp(min(ns / max(tc, 1), 20.0)), 4)
        out["macro5"] = round(sum(out[d] for d in ("th", "en", "py", "tool", "ifeval")) / 5.0, 4)
        out["macro6"] = round(sum(out[d] for d in DOMS) / float(len(DOMS)), 4)
        out["reason3"] = round((out["py"] + out["tool"] + out["ifeval"] + out["math"]) / 4.0, 4)
        inst["keep_bool"] = None
        inst["mora_biases"] = None
        return out

    base_off = eval_5pillar(False)
    base_on = eval_5pillar(True)
    print(
        f"  [BASE K=128 OFF] macro6={base_off['macro6']:.4f} (m5={base_off['macro5']:.4f}) | th={base_off['th']:.3f} "
        f"en={base_off['en']:.3f} py={base_off['py']:.3f} tool={base_off['tool']:.2f} if={base_off['ifeval']:.3f} math={base_off['math']:.3f}",
        flush=True,
    )
    print(
        f"  [BASE K=128 ON ] macro6={base_on['macro6']:.4f} (m5={base_on['macro5']:.4f}) | th={base_on['th']:.3f} "
        f"en={base_on['en']:.3f} py={base_on['py']:.3f} tool={base_on['tool']:.2f} if={base_on['ifeval']:.3f} math={base_on['math']:.3f}",
        flush=True,
    )

    reset_prof()
    inst["mode"] = "profile"
    for eng_flag in (False, True):
        set_engram(eng_flag, full_grad=False)
        tp0 = time.perf_counter()
        with torch.no_grad():
            for dom in DOMS:
                inst["domain"] = dom
                ten = calib_by_dom[dom]
                for i0 in range(0, ten.shape[0], 3):
                    xb = ten[i0 : i0 + 3]
                    inst["call_cnt"] = [0] * n_layers
                    # Pass labels=xb so ShardedInkling2Wrapper uses chunked lm_head (~200 MB) instead of 1.15 GiB full logits!
                    wrapper(xb, labels=xb, use_cache=False, return_per_token_nll=True)
        print(f"  [PROFILE] engram_on={eng_flag} finished in {time.perf_counter()-tp0:.1f}s", flush=True)

    def build_pa_5pillar_score(tag: str):
        pbuf = inst["prof"][tag]
        dom_norm = {}
        for d in DOMS:
            arr = pbuf["reap_dom"][d]
            dom_norm[d] = arr / (arr.mean(axis=1, keepdims=True) + 1e-12)
        dom_max = np.maximum.reduce([dom_norm[d] for d in DOMS])
        reason_max = np.maximum.reduce([dom_norm["py"], dom_norm["tool"], dom_norm["ifeval"], dom_norm["math"]])

        pass_arr = pbuf["reap_pass"]
        pass_max = np.zeros((n_layers, n_exp), dtype=np.float64)
        for li in range(n_layers):
            if ls <= li < le:
                ps = [pass_arr[li, p] / (pass_arr[li, p].mean() + 1e-12) for p in range(n_passes)]
                pass_max[li] = np.maximum.reduce(ps)
            else:
                pass_max[li] = pass_arr[li, 0] / (pass_arr[li, 0].mean() + 1e-12)
        return 0.5 * dom_max + 0.5 * pass_max, reason_max

    score_blind, _ = build_pa_5pillar_score("off")
    score_ecrp_pure, reason_on_norm = build_pa_5pillar_score("on")

    tot_off = sum(inst["prof"]["off"]["reap_dom"][d] for d in DOMS)
    tot_on = sum(inst["prof"]["on"]["reap_dom"][d] for d in DOMS)
    e_drop = np.clip((tot_off - tot_on) / (tot_off + 1e-12), 0.0, 1.0)
    score_ecrp_guarded = np.copy(score_ecrp_pure)
    for li in range(n_layers):
        reas_pct = np.argsort(np.argsort(reason_on_norm[li])) / float(n_exp)
        safe_mask = (reas_pct < 0.50).astype(np.float64)
        score_ecrp_guarded[li] = score_ecrp_pure[li] / (1.0 + 0.15 * e_drop[li] * safe_mask)

    def make_keep(scores_2d, keep_k: int):
        kbool, kmap = {}, {}
        k_drop = n_exp - keep_k
        for li in range(n_layers):
            order = np.argsort(scores_2d[li])
            keep_idx = sorted(order[k_drop:].tolist())
            m = np.zeros(n_exp, dtype=bool)
            m[keep_idx] = True
            kbool[li] = torch.from_numpy(m).to(wrapper.layer_devices[li])
            kmap[str(li)] = keep_idx
        return kbool, kmap

    print("\n=== [STEP 2] EXACT SLICED-GGUF 6-PILLAR EVAL (BlindON_PA vs ECRP_Pure vs ECRP_Guarded) ===", flush=True)
    verify_rows = []
    ecrp_keep_maps = {}
    blind_keep_maps = {}
    ecrp_winners = {}
    for keep_k in k_list:
        cand_scores = {"BlindON_PA": score_blind, "ECRP_Pure": score_ecrp_pure, "ECRP_Guarded": score_ecrp_guarded}
        cand_res = {}
        cand_kmaps = {}
        for cname, sc in cand_scores.items():
            kb, km = make_keep(sc, keep_k)
            cand_res[cname] = eval_5pillar(True, keep_bool=kb)
            cand_kmaps[cname] = km
        blind_keep_maps[f"K{keep_k}"] = cand_kmaps["BlindON_PA"]
        best_ecrp = "ECRP_Pure" if cand_res["ECRP_Pure"]["macro6"] <= cand_res["ECRP_Guarded"]["macro6"] else "ECRP_Guarded"
        best_overall = min(cand_res.keys(), key=lambda c: cand_res[c]["macro6"])
        ecrp_keep_maps[f"K{keep_k}"] = cand_kmaps[best_ecrp]
        ecrp_winners[f"K{keep_k}"] = {"best_ecrp": best_ecrp, "best_overall": best_overall}
        verify_rows.append({"keep_k": keep_k, "best_ecrp": best_ecrp, "best_overall": best_overall, "results": cand_res})
        b_r, p_r, g_r = cand_res["BlindON_PA"], cand_res["ECRP_Pure"], cand_res["ECRP_Guarded"]
        print(
            f"  [K={keep_k:3d}] "
            f"BlindON_PA={b_r['macro6']:.4f}(th={b_r['th']:.3f},tool={b_r['tool']:.2f},if={b_r['ifeval']:.3f},math={b_r['math']:.3f}) | "
            f"ECRP_Pure={p_r['macro6']:.4f}(th={p_r['th']:.3f},tool={p_r['tool']:.2f},if={p_r['ifeval']:.3f},math={p_r['math']:.3f}) | "
            f"ECRP_Guarded={g_r['macro6']:.4f}(th={g_r['th']:.3f},tool={g_r['tool']:.2f},if={g_r['ifeval']:.3f},math={g_r['math']:.3f}) "
            f"=> ECRP={best_ecrp} (overall={best_overall})",
            flush=True,
        )

    # Mandatory Arithmetic Clique Survival Audit (Pure PyTorch Greedy Check on 8 exact computations!)
    @torch.no_grad()
    def arith_greedy_check(km_dict):
        inst["mode"] = "eval"
        inst["mora_biases"] = None
        set_engram(True, full_grad=False)
        kb = {}
        for li in range(n_layers):
            m = np.zeros(n_exp, dtype=bool)
            m[km_dict[str(li)]] = True
            kb[li] = torch.from_numpy(m).to(wrapper.layer_devices[li])
        inst["keep_bool"] = kb
        tests = [
            ("200+25", "Compute 200 + 25 = ", "225"),
            ("75*8", "Compute 75 * 8 = ", "600"),
            ("30/6", "Compute 30 / 6 = ", "5"),
            ("126+54", "Compute 126 + 54 = ", "180"),
            ("80*120", "Compute 80 * 120 = ", "9600"),
            ("120/20", "Compute 120 / 20 = ", "6"),
            ("7*18+9*12", "Compute step by step: 7 * 18 = 126, 9 * 12 = 108, so 126 + 108 = ", "234"),
            ("10000*1.21", "Compute 10000 * 1.1 * 1.1 = ", "12100"),
        ]
        hits, details = 0, {}
        for tname, pr, gold in tests:
            cur = torch.tensor([tok.encode(pr, add_special_tokens=True)], dtype=torch.long)
            outs = []
            for _ in range(6):
                inst["call_cnt"] = [0] * n_layers
                logits, _ = wrapper(cur, labels=None, use_cache=False)
                nxt = int(logits[0, -1].argmax().item())
                outs.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                if nxt == tok.eos_token_id:
                    break
            txt = tok.decode(outs, skip_special_tokens=True).strip()
            ok = txt.startswith(gold)
            hits += int(ok)
            details[tname] = {"pred": txt[:20], "gold": gold, "ok": ok}
        inst["keep_bool"] = None
        return hits, details

    arith_audit = {}
    print("\n=== [ARITHMETIC CLIQUE SURVIVAL CHECK (8/8 PURE PYTORCH GREEDY)] ===", flush=True)
    for keep_k in k_list:
        ktag = f"K{keep_k}"
        hits, det = arith_greedy_check(ecrp_keep_maps[ktag])
        arith_audit[ktag] = {"hits": hits, "total": 8, "details": det}
        summary_s = " ".join(f"{k}:{'OK' if v['ok'] else v['pred']!r}" for k, v in det.items())
        print(f"  [6-PILLAR ECRP {ktag}] {hits}/8 | {summary_s}", flush=True)

    mora_results = {}
    mora_bias_tensors = {}
    if args.skip_mora:
        summary = {
            "gate_tau": args.gate_tau,
            "layer_scale": args.layer_scale,
            "pillars": list(DOMS),
            "lora_info": lora_info,
            "base_k128_off": base_off,
            "base_k128_on": base_on,
            "ecrp_verify_rows": verify_rows,
            "ecrp_winners": ecrp_winners,
            "arith_audit": arith_audit,
            "mora_results": {},
            "bias_std_min": round(min(b_stds), 6),
            "bias_std_max": round(max(b_stds), 6),
            "total_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        }
        json.dump(summary, open(os.path.join(args.out_dir, "phase2_summary.json"), "w", encoding="utf-8"), indent=2)
        json.dump(
            {"ecrp": ecrp_keep_maps, "blind": blind_keep_maps, "winners": ecrp_winners},
            open(os.path.join(args.out_dir, "phase2_keep_maps.json"), "w", encoding="utf-8"),
        )
        print(f"\n=== [PHASE 2 (6-PILLAR REAL-BIAS ECRP, --skip-mora) COMPLETE in {summary['total_minutes']}m] Saved to {args.out_dir} ===", flush=True)
        return

    # Step 3: Pure-FP32 Layer-Wise Output-Matching MoRA Router Bias Calibration (~10 KB total, ZERO NaN!)
    # Collects exact unpruned K=128 MoE outputs y_128 & layer hidden states h_in on 5-pillar calibration chunks,
    # then optimizes each layer's K scalar exp_probs_b.bias floats in pure FP32 so surviving top-8 routing
    # minimizes ||y_K(b_K) - y_128||^2 + l2 * ||b_K - b_0||^2, verified strictly on held-out 5-pillar Val PPL!
    mora_cal_batches = [calib_by_dom[d][i : i + 1] for i in range(2) for d in DOMS]  # 10 balanced 5-pillar chunks (5,120 tokens)
    capture = {"on": False, "hs": {li: [] for li in range(n_layers)}}

    def make_capture_hook(li: int):
        def _pre_hook(mod, inp):
            if capture["on"]:
                # Take every 2nd token to keep RAM tiny (~2,560 balanced 5-pillar tokens/layer across passes)
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])[::2].to("cpu", dtype=torch.float16)
                capture["hs"][li].append(x)
        return _pre_hook

    cap_handles = [wrapper.model.model.layers[li].mlp.register_forward_pre_hook(make_capture_hook(li)) for li in range(n_layers)]
    t_cap0 = time.perf_counter()
    capture["on"] = True
    inst["mode"] = "eval"
    inst["keep_bool"] = None
    inst["mora_biases"] = None
    set_engram(True, full_grad=False)
    with torch.no_grad():
        for xb in mora_cal_batches:
            inst["call_cnt"] = [0] * n_layers
            wrapper(xb, labels=xb, use_cache=False, return_per_token_nll=True)
    capture["on"] = False
    for h in cap_handles:
        h.remove()
    layer_hs_cpu = {li: torch.cat(capture["hs"][li], dim=0) for li in range(n_layers)}
    capture["hs"].clear()
    print(f"\n=== [STEP 3] PURE-FP32 LAYER-WISE MoRA ROUTER BIAS CALIBRATION (captured {layer_hs_cpu[0].shape[0]} tok/outer, {layer_hs_cpu[ls].shape[0]} tok/loop in {time.perf_counter()-t_cap0:.1f}s) ===", flush=True)

    @torch.no_grad()
    def run_experts_for_subset(exp_mod, h_dev: torch.Tensor, cand_idx: torch.Tensor) -> torch.Tensor:
        """Evaluates individual FP32 expert outputs [T, M, D] for candidate indices cand_idx [T, M]."""
        T, M = cand_idx.shape
        D = h_dev.shape[-1]
        hs_in = h_dev.to(exp_mod.compute_dtype)
        ch_sz = exp_mod.EXPERTS_CHUNK_NVFP4 if exp_mod.is_nvfp4 else exp_mod.EXPERTS_CHUNK_MXFP8
        flat_exp = cand_idx.reshape(-1)
        order = torch.argsort(flat_exp, stable=False)
        sorted_exp = flat_exp[order]
        tok_idx = order // M
        counts = torch.bincount(sorted_exp, minlength=exp_mod.num_experts).tolist()
        chunks = {}
        off = 0
        for eidx, c in enumerate(counts):
            if c > 0:
                ch = eidx // ch_sz
                chunks.setdefault(ch, []).append((eidx, off, off + c))
                off += c
        hs_sorted = hs_in.index_select(0, tok_idx)
        if exp_mod.is_nvfp4:
            f13_all = exp_mod.w13_factor_1d[sorted_exp].unsqueeze(-1)
            f2_all = exp_mod.w2_factor_1d[sorted_exp].unsqueeze(-1)
        ch_keys = sorted(chunks.keys())
        gu_parts = []
        for ch in ch_keys:
            e0 = ch * ch_sz
            e1 = min(exp_mod.num_experts, e0 + ch_sz)
            eslices = chunks[ch]
            w13_c = exp_mod._dequant_chunk(exp_mod.w13_weight, exp_mod.w13_scale, e0, e1, interleave_rows=True)
            gu_parts.append(exp_mod._chunk_gemm(hs_sorted[eslices[0][1] : eslices[-1][2]], w13_c, eslices, e0, e1 - e0))
            del w13_c
        gu_all = torch.cat(gu_parts, dim=0); del gu_parts
        gu_f = (gu_all.float() * f13_all) if exp_mod.is_nvfp4 else gu_all
        g_all, u_all = gu_f.chunk(2, dim=-1)
        act_all = _get_swiglu_fn(hs_in.device)(g_all, u_all, exp_mod.g_cap, exp_mod.u_cap).to(exp_mod.compute_dtype)
        del gu_all, gu_f, g_all, u_all
        out_parts = []
        for ch in ch_keys:
            e0 = ch * ch_sz
            e1 = min(exp_mod.num_experts, e0 + ch_sz)
            eslices = chunks[ch]
            w2_c = exp_mod._dequant_chunk(exp_mod.w2_weight, exp_mod.w2_scale, e0, e1, interleave_rows=False)
            out_parts.append(exp_mod._chunk_gemm(act_all[eslices[0][1] : eslices[-1][2]], w2_c, eslices, e0, e1 - e0))
            del w2_c
        del act_all
        outs_f = torch.cat(out_parts, dim=0).float(); del out_parts
        if exp_mod.is_nvfp4:
            outs_f = outs_f * f2_all
        out_grid = torch.empty((T * M, D), dtype=torch.float16, device=hs_in.device)
        out_grid[order] = outs_f.half()
        return out_grid.view(T, M, D)

    def calibrate_layer_mora_fp32(li: int, keep_bool_li: torch.Tensor):
        """Optimizes scalar bias[li] in pure FP32 on tokens affected by pruning at layer li."""
        dev = wrapper.layer_devices[li]
        gate_mod = wrapper.model.model.layers[li].mlp.gate
        exp_mod = wrapper.model.model.layers[li].mlp.experts
        b0 = orig_biases[li].to(dev, dtype=torch.float32)

        # Sample up to 1,536 tokens (including all 3 passes for loop layers)
        h_all = layer_hs_cpu[li]
        if h_all.shape[0] > 1536:
            idx_sub = torch.linspace(0, h_all.shape[0] - 1, 1536).long()
            h_all = h_all[idx_sub]
        h_dev = h_all.to(dev)

        with torch.no_grad():
            logits = F.linear(h_dev.float(), gate_mod.weight)
            scores = gate_mod.score_fn(logits)  # [T, 128]
            idx_128 = torch.topk(scores + b0, gate_mod.top_k, dim=-1, sorted=False).indices
            # Filter to tokens where at least 1 unpruned top-8 expert was dropped (otherwise pruning changed nothing!)
            dropped_hit = (~keep_bool_li[idx_128]).any(dim=-1)
            n_aff = int(dropped_hit.sum().item())
            if n_aff < 16:
                return b0.detach().cpu(), {"n_aff": n_aff, "mse_before": 0.0, "mse_after": 0.0, "improved": False}

            h_aff = h_dev[dropped_hit][:768]
            scores_aff = scores[dropped_hit][:768]
            idx128_aff = idx_128[dropped_hit][:768]
            w128 = scores_aff.gather(1, idx128_aff)
            w128 = (w128 / (w128.sum(dim=-1, keepdim=True) + 1e-20)) * gate_mod.routed_scaling_factor
            # Exact unpruned K=128 target output [Ta, D]
            e128_out = run_experts_for_subset(exp_mod, h_aff, idx128_aff).float()
            y_target = (e128_out * w128.unsqueeze(-1)).sum(dim=1)  # [Ta, D]
            del e128_out

            # Candidate pool: top-16 surviving experts per affected token -> exact FP32 outputs [Ta, 16, D]
            M_cand = 16
            sel0_kept = (scores_aff + b0).masked_fill(~keep_bool_li.unsqueeze(0), -1e9)
            cand_idx = torch.topk(sel0_kept, M_cand, dim=-1, sorted=False).indices  # [Ta, 16]
            cand_scores = scores_aff.gather(1, cand_idx)  # [Ta, 16]
            cand_outs = run_experts_for_subset(exp_mod, h_aff, cand_idx)  # [Ta, 16, D] fp16 to save VRAM

            def hard_mse(b_vec: torch.Tensor) -> float:
                sel_k = (scores_aff + b_vec).masked_fill(~keep_bool_li.unsqueeze(0), -1e9)
                sel_c = cand_scores + b_vec[cand_idx]
                top8_loc = torch.topk(sel_c, gate_mod.top_k, dim=-1, sorted=False).indices
                w_h = cand_scores.gather(1, top8_loc)
                w_h = (w_h / (w_h.sum(dim=-1, keepdim=True) + 1e-20)) * gate_mod.routed_scaling_factor
                o_h = torch.gather(cand_outs, 1, top8_loc.unsqueeze(-1).expand(-1, -1, cand_outs.shape[-1])).float()
                y_h = (o_h * w_h.unsqueeze(-1)).sum(dim=1)
                return float(F.mse_loss(y_h, y_target).item())

            mse_before = hard_mse(b0)

        # Pure FP32 optimization of ONLY the 128 scalar bias entries (masked to keep_bool_li)!
        b_param = nn.Parameter(b0.clone(), requires_grad=True)
        opt = torch.optim.Adam([b_param], lr=args.mora_lr)
        best_b = b0.clone()
        best_mse = mse_before
        cand_outs_f = cand_outs.float()
        del cand_outs

        for step in range(1, args.mora_steps + 1):
            opt.zero_grad(set_to_none=True)
            temp = max(0.03, args.mora_temp * (0.35 ** (step / args.mora_steps)))
            sel_c = cand_scores + b_param[cand_idx]  # [Ta, 16] FP32
            # Smooth differentiable top-k gate (pure FP32, exact monotone in b_param!)
            gate_soft = torch.softmax(sel_c / temp, dim=-1)
            w_soft = gate_soft * cand_scores
            w_soft = (w_soft / (w_soft.sum(dim=-1, keepdim=True) + 1e-12)) * gate_mod.routed_scaling_factor
            y_pred = torch.einsum("tm,tmd->td", w_soft, cand_outs_f)
            loss = F.mse_loss(y_pred, y_target) + args.mora_l2 * ((b_param - b0) ** 2).mean()
            loss.backward()
            if not torch.isfinite(loss):
                break
            opt.step()
            with torch.no_grad():
                delta = torch.clamp(b_param.data - b0, -args.mora_clip, args.mora_clip) * keep_bool_li.float()
                b_param.data.copy_(b0 + delta)
                if step % 20 == 0 or step == args.mora_steps:
                    sel_c_h = cand_scores + b_param.data[cand_idx]
                    top8_loc = torch.topk(sel_c_h, gate_mod.top_k, dim=-1, sorted=False).indices
                    w_h = cand_scores.gather(1, top8_loc)
                    w_h = (w_h / (w_h.sum(dim=-1, keepdim=True) + 1e-20)) * gate_mod.routed_scaling_factor
                    o_h = torch.gather(cand_outs_f, 1, top8_loc.unsqueeze(-1).expand(-1, -1, cand_outs_f.shape[-1]))
                    cur_mse = float(F.mse_loss((o_h * w_h.unsqueeze(-1)).sum(dim=1), y_target).item())
                    if cur_mse < best_mse:
                        best_mse = cur_mse
                        best_b = b_param.data.clone()

        del cand_outs_f, y_target, h_aff, scores_aff
        improved = best_mse < mse_before * 0.999
        return (best_b if improved else b0).detach().cpu(), {
            "n_aff": n_aff,
            "mse_before": round(mse_before, 6),
            "mse_after": round(best_mse, 6),
            "mse_delta_pct": round(100.0 * (best_mse - mse_before) / max(mse_before, 1e-12), 2),
            "improved": bool(improved),
            "max_db": round(float((best_b - b0).abs().max().item()), 4),
        }

    mora_results = {}
    mora_bias_tensors = {}
    for keep_k in mora_k_list:
        ktag = f"K{keep_k}"
        kmap = ecrp_keep_maps[ktag]
        kbool = {}
        for li in range(n_layers):
            m = np.zeros(n_exp, dtype=bool)
            m[kmap[str(li)]] = True
            kbool[li] = torch.from_numpy(m).to(wrapper.layer_devices[li])

        t_m0 = time.perf_counter()
        before_val = eval_5pillar(True, keep_bool=kbool, mora_biases=None)
        cal_biases_dev = {}
        cal_biases_cpu = {}
        layer_stats = []
        n_imp = 0
        for li in range(n_layers):
            b_cpu, st = calibrate_layer_mora_fp32(li, kbool[li])
            cal_biases_cpu[li] = b_cpu
            cal_biases_dev[li] = b_cpu.to(wrapper.layer_devices[li])
            if st["improved"]:
                n_imp += 1
            layer_stats.append({"layer": li, **st})
        torch.cuda.empty_cache()

        after_val = eval_5pillar(True, keep_bool=kbool, mora_biases=cal_biases_dev)
        # Also test damped 0.5x blend in case full bias step slightly overfits local MSE
        blend_dev = {li: (0.5 * orig_biases[li].cpu() + 0.5 * cal_biases_cpu[li]).to(wrapper.layer_devices[li]) for li in range(n_layers)}
        blend_val = eval_5pillar(True, keep_bool=kbool, mora_biases=blend_dev)

        best_mode = "orig"
        best_val = before_val
        best_cpu = {li: orig_biases[li].detach().cpu() for li in range(n_layers)}
        for mname, mval, mcpu in (
            ("mora_1.0", after_val, cal_biases_cpu),
            ("mora_0.5", blend_val, {li: 0.5 * orig_biases[li].cpu() + 0.5 * cal_biases_cpu[li] for li in range(n_layers)}),
        ):
            if mval["macro5"] < best_val["macro5"] - 1e-4:
                best_mode = mname
                best_val = mval
                best_cpu = mcpu

        use_mora = best_mode != "orig"
        mean_mse_d = round(sum(x.get("mse_delta_pct", 0.0) for x in layer_stats) / n_layers, 2)
        mora_results[ktag] = {
            "before_val": before_val,
            "after_mora_1.0": after_val,
            "after_mora_0.5": blend_val,
            "best_mode": best_mode,
            "best_val": best_val,
            "delta_macro5": round(best_val["macro5"] - before_val["macro5"], 4),
            "use_mora": bool(use_mora),
            "improved_layers_local_mse": n_imp,
            "mean_local_mse_delta_pct": mean_mse_d,
            "layer_stats": layer_stats,
            "seconds": round(time.perf_counter() - t_m0, 1),
        }
        mora_bias_tensors[ktag] = {
            "use_mora": bool(use_mora),
            "best_mode": best_mode,
            "biases_sliced_f32": {str(li): best_cpu[li][kmap[str(li)]].numpy().astype(np.float32).tolist() for li in range(n_layers)},
            "orig_sliced_f32": {str(li): orig_biases[li].cpu()[kmap[str(li)]].numpy().astype(np.float32).tolist() for li in range(n_layers)},
        }
        print(
            f"  [MoRA {ktag} VERDICT] local_imp={n_imp}/{n_layers} (mean_mse={mean_mse_d:+.2f}%) | "
            f"before={before_val['macro5']:.4f} | mora1.0={after_val['macro5']:.4f} | mora0.5={blend_val['macro5']:.4f} "
            f"=> best={best_mode} ({best_val['macro5']:.4f}, delta={best_val['macro5']-before_val['macro5']:+.4f}) use_mora={use_mora} ({mora_results[ktag]['seconds']}s)",
            flush=True,
        )

    summary = {
        "gate_tau": args.gate_tau,
        "layer_scale": args.layer_scale,
        "lora_info": lora_info,
        "base_k128_off": base_off,
        "base_k128_on": base_on,
        "ecrp_verify_rows": verify_rows,
        "ecrp_winners": ecrp_winners,
        "mora_results": mora_results,
        "total_minutes": round((time.perf_counter() - t0) / 60.0, 2),
    }
    json.dump(summary, open(os.path.join(args.out_dir, "phase2_summary.json"), "w", encoding="utf-8"), indent=2)
    json.dump(
        {"ecrp": ecrp_keep_maps, "blind": blind_keep_maps, "winners": ecrp_winners},
        open(os.path.join(args.out_dir, "phase2_keep_maps.json"), "w", encoding="utf-8"),
    )
    json.dump(mora_bias_tensors, open(os.path.join(args.out_dir, "phase2_mora_biases.json"), "w", encoding="utf-8"))
    print(f"\n=== [PHASE 2 COMPLETE in {summary['total_minutes']}m] Saved to {args.out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
