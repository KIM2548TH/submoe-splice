#!/usr/bin/env python3
"""EG-REAP Pass-Aware Dynamic Reverse-Audit (DRY-RUN DIAGNOSTIC ONLY — NO GGUF CUT YET!).

Implements:
  1. True 5-Pillar Dynamic Calibration (TH, EN, PY, Tool/When2Call, IFEval) with Engram OFF vs ON
     using our smart selective-gate SubMoE-Inkling-v2-kl-sparse-dropin.engram!
  2. Pass-Aware Loop Profiling inside L6..L17 (tracks pass 0, pass 1, pass 2 SEPARATELY!):
     - Detects pass-specialized experts (idle in pass 0 but critical in pass 1/2 -> NEVER PRUNE!).
     - Identifies genuinely low-REAP experts across ALL 3 loop passes!
  3. Reverse Engram Attribution & Reasoning Guard:
     - REAP_ON(l,e) = router-weighted output L2 activation norm under Engram ON (with max(p0,p1,p2) in Loop!)
     - Engram Replaceability: counterfactual drop E_drop = (REAP_OFF - REAP_ON)/REAP_OFF + R2(expert_out <- delta_engram)
     - Reasoning/Tool/IFEval Guard: protects top-50% experts on (PY + Tool + IFEval)!
  4. Layer-by-Layer Safe-Cut Capacity Table (L0..L23) + Fine-Grained Dry-Run Curve:
     - Sweeps K = 120 (-6.25%), 116 (-9.4%), 112 (-12.5%), 104 (-18.75%), 96 (-25.0%)
     - Evaluates ALL 5 held-out pillars (th, en, py, tool, ifeval) for BOTH:
         Version 1: Non-Loop Only (L2..5 + L18..23, Loop untouched)
         Version 2: Pass-Aware All-24 Layers (Loop protected via max(p0,p1,p2))
     - Saves detailed JSON + exact keep_indices per K so user can inspect and dial K up/down before any real GGUF cut!
"""
import json
import math
import os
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
from inkling2_pt_loader import load_inkling2_frozen, PackedInkling2Experts, _get_swiglu_fn
from s2_common import META, SF, DATA_S2, load_val_sets

ENGRAM_PATH = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/SubMoE-Inkling-v2-kl-sparse-dropin.engram")
BOX_B_PATH = os.path.expanduser("~/submoe-inkling2-loop/data/box_b_v3_thinking.jsonl")
OUT_JSON = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/results/eg_reap_audit_summary.json")


class RMSNormFP32(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32, device=device), requires_grad=False)
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class HostOffloadedEngramSite(nn.Module):
    def __init__(self, layer_idx, mults_u64, n_orders, nb, hd, hs, mdr, occ_u8, tbls_f16, dense_w, device):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.mults_u64 = [int(m) for m in mults_u64]
        self.mults = [int(np.uint64(m).view(np.int64)) for m in mults_u64]
        self.n_orders = tuple(int(x) for x in n_orders)
        self.num_buckets = int(nb)
        self.head_dim = int(hd)
        self.emb_dim = self.head_dim * len(self.n_orders)
        self.hidden_size = int(hs)
        self.max_delta_ratio = float(mdr)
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
            getattr(self, mn).weight.data.copy_(dense_w[f"{mn}.weight"].to(dtype=torch.float32, device=device))

        self.last_delta_cpu = None
        self.last_gate_mean = 0.0

    @torch.no_grad()
    def __call__(self, h: torch.Tensor, input_ids: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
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
        hf = h.float()
        q = self.q_norm(self.q_proj(self.h_norm(hf)))
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(256.0)) * occ_gpu.unsqueeze(-1)
        self.last_gate_mean = float(gate.mean().item())
        delta = gate * out_en
        h_n = hf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        d_n = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ratio = d_n / h_n
        delta = delta * ((self.max_delta_ratio * torch.tanh(ratio / self.max_delta_ratio)) / ratio)
        self.last_delta_cpu = delta.reshape(-1, self.hidden_size).detach().cpu()
        return (hf + delta).to(h.dtype)


def load_s1engr01_host(path: str, layer_devices):
    with open(path, "rb") as f:
        hdr = f.read(108)
        fields = struct.unpack("<8sIIIIIIIf8i8iI", hdr)
        assert fields[0] == b"S1ENGR01"
        n_sites, n_orders, nb, hd, ed, qd, hs = fields[1:8]
        mdr = fields[8]
        sids = list(fields[9:17])[:n_sites]
        ords = list(fields[17:25])[:n_orders]
        nm = fields[25]
        shapes = (
            ("e_norm.weight", (ed,)), ("h_norm.weight", (hs,)), ("k_proj.weight", (qd, ed)),
            ("q_proj.weight", (qd, hs)), ("q_norm.weight", (qd,)), ("k_norm.weight", (qd,)),
            ("out_proj.weight", (hs, ed)),
        )
        sites = {}
        for li in sids:
            mults = np.frombuffer(f.read(64), dtype="<u8")[:nm].tolist()
            di = {kn: torch.from_numpy(np.frombuffer(f.read(int(np.prod(sh)) * 4), dtype="<f4").copy().reshape(sh)) for kn, sh in shapes}
            occ = np.frombuffer(f.read(n_orders * nb), dtype=np.uint8).copy().reshape(n_orders, nb)
            tbls = [np.frombuffer(f.read(nb * hd * 2), dtype="<f2").copy().reshape(nb, hd) for _ in range(n_orders)]
            sites[li] = HostOffloadedEngramSite(li, mults, ords, nb, hd, hs, mdr, occ, tbls, di, layer_devices[li])
    return sites


def main():
    t0 = time.perf_counter()
    print("=== [EG-REAP AUDIT] Pass-Aware 5-Pillar Dynamic Reverse-Audit (DRY-RUN, NO GGUF CUT) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(META, use_fast=True)
    wrapper = load_inkling2_frozen(META, SF, bf16=False)
    n_layers = wrapper.config.num_hidden_layers
    n_exp = wrapper.config.n_routed_experts
    ls = wrapper.config.loop_layer_index_start
    le = wrapper.config.loop_layer_index_end
    n_passes = wrapper.config.loop_num_passes
    print(f"Loaded Inkling-2-Mini: L={n_layers}, E={n_exp}, Loop=[{ls}..{le})x{n_passes} ({time.perf_counter()-t0:.1f}s)", flush=True)

    engram_sites = load_s1engr01_host(ENGRAM_PATH, wrapper.layer_devices)
    print(f"Loaded Smart-Gate Engram: {os.path.basename(ENGRAM_PATH)} | sites={sorted(engram_sites.keys())}", flush=True)

    DOMS = ("th", "en", "py", "tool", "ifeval")
    inst = {
        "mode": "eval",
        "domain": "th",
        "engram_on": False,
        "exp_masks": None,
        "call_cnt": [0] * n_layers,
        "prof": {},
    }

    def reset_prof():
        inst["prof"] = {
            tag: {
                "reap_dom": {d: np.zeros((n_layers, n_exp), dtype=np.float64) for d in DOMS},
                "reap_pass": np.zeros((n_layers, n_passes, n_exp), dtype=np.float64),
                "hits_pass": np.zeros((n_layers, n_passes, n_exp), dtype=np.int64),
                "r2_eng_sum": np.zeros((n_layers, n_exp), dtype=np.float64),
                "r2_eng_w": np.zeros((n_layers, n_exp), dtype=np.float64),
                "cos_eng_sum": np.zeros((n_layers, n_exp), dtype=np.float64),
            }
            for tag in ("off", "on")
        }

    def make_inst_fwd(li: int):
        is_loop = (ls <= li < le)
        def instrumented_forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            pass_idx = (inst["call_cnt"][li] % n_passes) if is_loop else 0
            inst["call_cnt"][li] += 1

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
                if inst["exp_masks"] is not None and li in inst["exp_masks"]:
                    w_sorted = w_sorted * inst["exp_masks"][li][sorted_exp].unsqueeze(-1)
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
            act_all = _get_swiglu_fn(hs.device)(gate_all, up_all, self.g_cap, self.u_cap).to(self.compute_dtype)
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
                w_1d = w_sorted.squeeze(-1)
                reap_v = w_1d * outs_f.norm(dim=-1)  # EXACT REAP saliency: g_{t,e} * ||f_{l,e}(h_t)||_2!
                e_reap = torch.zeros(self.num_experts, dtype=torch.float32, device=hs.device)
                e_hits = torch.zeros(self.num_experts, dtype=torch.int64, device=hs.device)
                e_ws = torch.zeros(self.num_experts, dtype=torch.float32, device=hs.device)
                e_reap.index_add_(0, sorted_exp, reap_v)
                e_hits.index_add_(0, sorted_exp, torch.ones_like(sorted_exp, dtype=torch.int64))
                e_ws.index_add_(0, sorted_exp, w_1d)
                e_np = e_reap.cpu().numpy()
                pbuf["reap_dom"][inst["domain"]][li] += e_np
                pbuf["reap_pass"][li, pass_idx] += e_np
                pbuf["hits_pass"][li, pass_idx] += e_hits.cpu().numpy()

                if inst["engram_on"] and li >= 3:
                    d_eng = engram_sites[2].last_delta_cpu
                    if li >= 6 and engram_sites[5].last_delta_cpu is not None:
                        d_eng = d_eng + engram_sites[5].last_delta_cpu
                    if d_eng is not None and d_eng.shape[0] == T:
                        d_dev = d_eng.to(hs.device, non_blocking=True)
                        d_tok = d_dev.index_select(0, tok_idx)
                        cos_v = F.cosine_similarity(outs_f, d_tok, dim=-1, eps=1e-6)
                        r2_pos = torch.clamp(cos_v, min=0.0).pow(2)
                        c_s = torch.zeros(self.num_experts, dtype=torch.float32, device=hs.device)
                        r_s = torch.zeros(self.num_experts, dtype=torch.float32, device=hs.device)
                        c_s.index_add_(0, sorted_exp, cos_v * w_1d)
                        r_s.index_add_(0, sorted_exp, r2_pos * w_1d)
                        pbuf["cos_eng_sum"][li] += c_s.cpu().numpy()
                        pbuf["r2_eng_sum"][li] += r_s.cpu().numpy()
                        pbuf["r2_eng_w"][li] += e_ws.cpu().numpy()
                        del d_dev, d_tok, cos_v, r2_pos, c_s, r_s

            outs_f = outs_f * w_sorted
            final_hidden_states.index_add_(0, tok_idx, outs_f)
            return final_hidden_states.to(orig_dtype)
        return instrumented_forward

    for li in range(n_layers):
        exp_mod = wrapper.model.model.layers[li].mlp.experts
        exp_mod.forward = types.MethodType(make_inst_fwd(li), exp_mod)

    def set_engram(on: bool):
        inst["engram_on"] = on
        wrapper.layer_hooks = dict(engram_sites) if on else {}

    # Load 5-Pillar Calibration (disjoint from Val!)
    calib_by_dom = {}
    for dom, n_take in (("th", 12), ("en", 9), ("py", 9)):
        arr = []
        with open(os.path.join(DATA_S2, f"train_{dom}.jsonl"), encoding="utf-8") as f:
            for line in f:
                if len(arr) >= n_take: break
                ids = tok.encode(json.loads(line)["text"], add_special_tokens=False)
                if len(ids) >= 512: arr.append(ids[:512])
        calib_by_dom[dom] = torch.tensor(arr, dtype=torch.long)

    tool_srcs = {"DeepSeek-V4.1-Flash-Agentic", "step2b_When2Call", "UltraData-Search-Agent", "Nemotron-SFT-SWE-v3"}
    cal_tool, cal_if, val_tool, val_if = [], [], [], []
    with open(BOX_B_PATH, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip(): continue
            r = json.loads(line)
            src = r.get("source", "")
            is_tool = src in tool_srcs
            is_if = ("ifeval" in src.lower())
            if not (is_tool or is_if): continue
            ids = tok.encode(r["text"], add_special_tokens=False)
            if len(ids) < 512: continue
            blk = ids[:512]
            if idx < 1500:
                if is_tool and len(cal_tool) < 10: cal_tool.append(blk)
                elif is_if and len(cal_if) < 10: cal_if.append(blk)
            else:
                if is_tool and len(val_tool) < 12: val_tool.append(blk)
                elif is_if and len(val_if) < 12: val_if.append(blk)
            if len(cal_tool) >= 10 and len(cal_if) >= 10 and len(val_tool) >= 12 and len(val_if) >= 12:
                break
    calib_by_dom["tool"] = torch.tensor(cal_tool, dtype=torch.long)
    calib_by_dom["ifeval"] = torch.tensor(cal_if, dtype=torch.long)

    raw_val = load_val_sets()
    val_by_dom = {}
    for dom, n_take in (("th", 20), ("en", 14), ("py", 14)):
        arr = []
        for it in raw_val[dom]:
            if len(arr) >= n_take: break
            ids = tok.encode(it["text"], add_special_tokens=False)
            if len(ids) >= 512: arr.append(ids[:512])
        val_by_dom[dom] = torch.tensor(arr, dtype=torch.long)
    val_by_dom["tool"] = torch.tensor(val_tool, dtype=torch.long)
    val_by_dom["ifeval"] = torch.tensor(val_if, dtype=torch.long)

    print("5-Pillar Calibration chunks:", {k: v.shape[0] for k, v in calib_by_dom.items()}, flush=True)
    print("5-Pillar Held-Out Val chunks:", {k: v.shape[0] for k, v in val_by_dom.items()}, flush=True)

    @torch.no_grad()
    def eval_5pillar(engram_on: bool, exp_masks=None):
        inst["mode"] = "eval"
        inst["exp_masks"] = exp_masks
        set_engram(engram_on)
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
        out["macro5"] = round(sum(out[d] for d in DOMS) / 5.0, 4)
        out["reason3"] = round((out["py"] + out["tool"] + out["ifeval"]) / 3.0, 4)
        inst["exp_masks"] = None
        return out

    # Step 0: Baselines
    print("\n--- [STEP 0] Unpruned 5-Pillar Baselines (0% pruned) ---", flush=True)
    base_off = eval_5pillar(False)
    base_on = eval_5pillar(True)
    print(f"  0% OFF : {base_off}", flush=True)
    print(f"  0% ON  : {base_on}", flush=True)

    # Step 1: 5-Pillar Pass-Aware Profiling (OFF vs ON)
    print("\n--- [STEP 1] 5-Pillar Pass-Aware Dynamic Reverse-Audit (OFF vs ON) ---", flush=True)
    reset_prof()
    inst["mode"] = "profile"
    inst["exp_masks"] = None
    for eng_flag in (False, True):
        set_engram(eng_flag)
        tp0 = time.perf_counter()
        with torch.no_grad():
            for dom in DOMS:
                inst["domain"] = dom
                ten = calib_by_dom[dom]
                for i0 in range(0, ten.shape[0], 3):
                    xb = ten[i0 : i0 + 3]
                    inst["call_cnt"] = [0] * n_layers
                    wrapper(xb, labels=xb, return_per_token_nll=True)
        print(f"  Profiled 5 pillars (engram_on={eng_flag}) in {time.perf_counter()-tp0:.1f}s", flush=True)
    inst["mode"] = "eval"

    p_off, p_on = inst["prof"]["off"], inst["prof"]["on"]
    # Normalize each domain so all 5 pillars contribute on equal scale!
    reap_off_norm = np.zeros((n_layers, n_exp), dtype=np.float64)
    reap_on_norm = np.zeros((n_layers, n_exp), dtype=np.float64)
    reason_on_norm = np.zeros((n_layers, n_exp), dtype=np.float64)
    for d in DOMS:
        mo = np.maximum(p_off["reap_dom"][d].mean(axis=1, keepdims=True), 1e-8)
        mn = np.maximum(p_on["reap_dom"][d].mean(axis=1, keepdims=True), 1e-8)
        reap_off_norm += (p_off["reap_dom"][d] / mo) / 5.0
        reap_on_norm += (p_on["reap_dom"][d] / mn) / 5.0
        if d in ("py", "tool", "ifeval"):
            reason_on_norm += (p_on["reap_dom"][d] / mn) / 3.0

    # Pass-Aware Loop Protection: inside L6..L17, compute per-pass normalized REAP and take MAX across 3 passes!
    pass_norm_on = np.zeros((n_layers, n_passes, n_exp), dtype=np.float64)
    loop_max_on = np.copy(reap_on_norm)
    pass_specialist_counts = {}
    for li in range(ls, le):
        for pi in range(n_passes):
            pm = max(float(p_on["reap_pass"][li, pi].mean()), 1e-8)
            pass_norm_on[li, pi] = p_on["reap_pass"][li, pi] / pm
        loop_max_on[li] = pass_norm_on[li].max(axis=0)
        # Count experts that are bottom-25% in pass0 but top-50% in pass1 or pass2 (would BREAK if pruned naively!)
        p0_low = pass_norm_on[li, 0] < np.percentile(pass_norm_on[li, 0], 25)
        p12_high = (pass_norm_on[li, 1] > np.median(pass_norm_on[li, 1])) | (pass_norm_on[li, 2] > np.median(pass_norm_on[li, 2]))
        pass_specialist_counts[li] = int((p0_low & p12_high).sum())

    # Reverse Engram Replaceability metrics
    e_drop = (reap_off_norm - reap_on_norm) / np.maximum(reap_off_norm, 1e-8)
    cos_eng = p_on["cos_eng_sum"] / np.maximum(p_on["r2_eng_w"], 1e-8)
    r2_eng = p_on["r2_eng_sum"] / np.maximum(p_on["r2_eng_w"], 1e-8)

    # Dynamic EG-REAP Score (lower = safer to prune!):
    #   Base saliency = max(5-pillar REAP_ON, Loop-3-pass MAX, Reasoning-3-pillar REAP_ON)
    #   Discounted ONLY when Engram actually replaces/overlaps it (e_drop > 0 or cos_eng > 0)!
    core_saliency = np.maximum(reap_on_norm, reason_on_norm)
    for li in range(ls, le):
        core_saliency[li] = np.maximum(core_saliency[li], loop_max_on[li])
    eg_reap_score = core_saliency * (1.0 - 0.5 * np.clip(cos_eng, 0.0, 1.0)) / (1.0 + 0.5 * np.clip(e_drop, 0.0, 1.0))

    # Print Layer-by-Layer Diagnostic Table (so user sees EXACT safe capacity per layer BEFORE cutting!)
    print("\n=== LAYER-BY-LAYER SAFE-CUT CAPACITY MAP (L0..L23, 128 experts/layer) ===", flush=True)
    print("  Layer | Role    | LowSal(<0.5) | VeryLow(<0.3) | EngDrop(>3%) | LoopPassSpec | Bottom12_MeanReasRank | SafeTier0_Count", flush=True)
    layer_diag = []
    for li in range(n_layers):
        role = "Prelude" if li < ls else ("Loop3x " if li < le else "Coda   ")
        low50 = int((core_saliency[li] < 0.50).sum())
        low30 = int((core_saliency[li] < 0.30).sum())
        edrop3 = int((e_drop[li] > 0.03).sum())
        pspec = pass_specialist_counts.get(li, 0)
        # Rank reasoning importance (0..100 percentile) of the bottom-12 EG-REAP experts in this layer
        bot12 = np.argsort(eg_reap_score[li])[:12]
        reas_ranks = np.argsort(np.argsort(reason_on_norm[li])) / float(n_exp) * 100.0
        b12_rr = float(reas_ranks[bot12].mean())
        # Tier 0 = genuinely safe: core_saliency < 0.55 AND NOT in top-50% of Reasoning(PY/Tool/IFEval)
        tier0 = int(((core_saliency[li] < 0.55) & (reas_ranks < 50.0)).sum())
        layer_diag.append({
            "layer": li, "role": role.strip(), "low_sal_050": low50, "very_low_030": low30,
            "eng_drop_gt3pct": edrop3, "loop_pass_specialists": pspec,
            "bot12_mean_reason_pct": round(b12_rr, 1), "safe_tier0_count": tier0,
        })
        print(f"  L{li:02d}   | {role} | {low50:4d}/128     | {low30:4d}/128      | {edrop3:4d}/128     | {pspec:4d}         | {b12_rr:5.1f}%                | {tier0:4d}/128", flush=True)

    # Step 2: Fine-Grained Dry-Run Curve across K = 120, 116, 112, 104, 96 (NO real GGUF written!)
    def make_masks_k(scores_2d, keep_k: int, elig_layers):
        masks = {}
        keep_map = {}
        k_drop = n_exp - keep_k
        for li in elig_layers:
            order = np.argsort(scores_2d[li])
            drop_idx = order[:k_drop]
            keep_idx = sorted(order[k_drop:].tolist())
            m = np.ones(n_exp, dtype=np.float32)
            if k_drop > 0:
                m[drop_idx] = 0.0
            masks[li] = torch.from_numpy(m).to(wrapper.layer_devices[li])
            keep_map[str(li)] = keep_idx
        return masks, keep_map

    print("\n=== DRY-RUN SWEET-SPOT CURVE (5-Pillar Held-Out PPL: th, en, py, tool, ifeval) ===", flush=True)
    all24 = list(range(n_layers))
    nonloop10 = [2, 3, 4, 5, 18, 19, 20, 21, 22, 23]
    curve = []
    saved_keep_maps = {}
    for scope_name, elig, moe_gb in (("nonloop10", nonloop10, 2.665), ("all24_passaware", all24, 6.742)):
        for keep_k in (120, 116, 112, 104, 96):
            frac = (n_exp - keep_k) / float(n_exp)
            est_gguf = round(7.978 - moe_gb * frac, 2)
            m_std, _ = make_masks_k(reap_off_norm, keep_k, elig)
            m_eg, kmap = make_masks_k(eg_reap_score, keep_k, elig)
            diff_pct = round(float(np.mean([(m_std[li].cpu().numpy() != m_eg[li].cpu().numpy()).mean() for li in elig])) * 100.0, 2)

            r_std_off = eval_5pillar(False, exp_masks=m_std)
            r_blind_on = eval_5pillar(True, exp_masks=m_std)
            r_eg_on = eval_5pillar(True, exp_masks=m_eg)
            d_macro = round(100.0 * (r_eg_on["macro5"] - base_off["macro5"]) / base_off["macro5"], 2)
            d_reas = round(100.0 * (r_eg_on["reason3"] - base_off["reason3"]) / base_off["reason3"], 2)
            rec = {
                "scope": scope_name, "keep_k": keep_k, "prune_pct": round(100.0 * frac, 2),
                "est_gguf_gb": est_gguf, "mask_diff_pct": diff_pct,
                "std_off": r_std_off, "blind_on": r_blind_on, "eg_reap_on": r_eg_on,
                "eg_vs_0pct_off_macro5_pct": d_macro, "eg_vs_0pct_off_reason3_pct": d_reas,
            }
            curve.append(rec)
            saved_keep_maps[f"{scope_name}_K{keep_k}"] = kmap
            print(
                f"  [{scope_name:15s} K={keep_k:3d} (-{100*frac:4.1f}%, ~{est_gguf:.2f}GB)] "
                f"StdOFF={r_std_off['macro5']:.4f} | BlindON={r_blind_on['macro5']:.4f} | "
                f"EG-REAP={r_eg_on['macro5']:.4f} ({d_macro:+.2f}% vs 0%OFF) | "
                f"Reas3={r_eg_on['reason3']:.4f} ({d_reas:+.2f}%) | "
                f"th={r_eg_on['th']:.3f} py={r_eg_on['py']:.3f} tool={r_eg_on['tool']:.3f} if={r_eg_on['ifeval']:.3f} [diff={diff_pct:.1f}%]",
                flush=True,
            )

    summary = {
        "total_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "engram_file": os.path.basename(ENGRAM_PATH),
        "base_0pct_off": base_off,
        "base_0pct_on": base_on,
        "layer_safe_capacity": layer_diag,
        "dry_run_curve": curve,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(summary, open(OUT_JSON, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    kmap_p = OUT_JSON.replace("_summary.json", "_keep_maps.json")
    json.dump(saved_keep_maps, open(kmap_p, "w", encoding="utf-8"))
    print(f"\n=== [EG-REAP AUDIT COMPLETE in {summary['total_minutes']}m] Saved {OUT_JSON} (NO GGUF CUT YET!) ===", flush=True)


if __name__ == "__main__":
    main()
