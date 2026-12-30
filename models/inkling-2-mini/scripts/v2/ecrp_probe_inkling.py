#!/usr/bin/env python3
"""Exp ECRP-01: World-First Engram-Conditioned Expert & Sub-Neuron Redundancy Pruning Probe
on Looped MoE (Inkling-2-Mini) + Cross-Tokenizer Qwen4-FP8 Grafted Engram (2.17 GB).

Measures on FREE Nillapat 4x RTX 2080 Ti (0% cost):
  1. Layer-by-layer (L0..L23) functional redundancy between MoE experts/neurons and Engram L2/L5 residuals:
     - Per-expert weighted output energy E_OFF vs E_ON (and E_drop = (E_OFF - E_ON)/E_OFF)
     - Direct vector cosine similarity cos(expert_out, delta_engram)
     - Per-neuron SwiGLU activation energy N_OFF vs N_ON across (layer, expert, neuron)
  2. Controlled Head-to-Head Pruning Shootout (same exact parameter drop budget!):
     - Whole-Expert Pruning (10%, 20%, 30%): Standard OFF vs Blind OFF+Engram vs ECRP-Energy vs ECRP-Redundancy
     - Intra-Expert Sub-Neuron Pruning (20%, 35%, 50%): Standard N_OFF vs Blind N_OFF+Engram vs ECRP-Neuron
     - Layer-sensitivity ablation: Non-looped (L2..L5 + L18..L23) vs All 24 layers (incl. 3-pass loop L6..L17)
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

ENGRAM_PATH = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/SubMoE-Inkling-v2-pro-dropin.engram")
OUT_JSON = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/results/ecrp_probe_summary.json")


class RMSNormFP32(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32, device=device), requires_grad=False)
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class HostOffloadedEngramSite(nn.Module):
    """Exact S1ENGR01 site with host-RAM fp16 tables (0 MB table VRAM) and GPU dense Q-Gate."""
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

        # Keep huge 1 GB/site tables in CPU RAM -> 0 MB GPU table VRAM!
        self.occ_cpu = torch.from_numpy(occ_u8)  # (n_orders, nb) uint8
        self.tables_cpu = [torch.from_numpy(t) for t in tbls_f16]  # list of (nb, hd) float16

        self.e_norm = RMSNormFP32(self.emb_dim, device=device)
        self.h_norm = RMSNormFP32(self.hidden_size, device=device)
        self.k_proj = nn.Linear(self.emb_dim, 256, bias=False, device=device, dtype=torch.float32)
        self.q_proj = nn.Linear(self.hidden_size, 256, bias=False, device=device, dtype=torch.float32)
        self.q_norm = RMSNormFP32(256, device=device)
        self.k_norm = RMSNormFP32(256, device=device)
        self.out_proj = nn.Linear(self.emb_dim, self.hidden_size, bias=False, device=device, dtype=torch.float32)
        for mn in ("e_norm", "h_norm", "k_proj", "q_proj", "q_norm", "k_norm", "out_proj"):
            getattr(self, mn).weight.data.copy_(dense_w[f"{mn}.weight"].to(dtype=torch.float32, device=device))

        self.last_delta_cpu = None  # (B*S, hidden_size) float32 on CPU for redundancy cosine!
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


def load_s1engr01_host(path: str, device: torch.device):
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
            sites[li] = HostOffloadedEngramSite(li, mults, ords, nb, hd, hs, mdr, occ, tbls, di, device)
    return sites


def main():
    t0 = time.perf_counter()
    print("=== [EXP ECRP-01] Engram-Conditioned Expert & Sub-Neuron Redundancy Pruning ===", flush=True)
    tok = AutoTokenizer.from_pretrained(META, use_fast=True)
    wrapper = load_inkling2_frozen(META, SF, bf16=False)
    n_layers = wrapper.config.num_hidden_layers
    n_exp = wrapper.config.n_routed_experts
    d_ff = wrapper.config.moe_intermediate_size
    d_hid = wrapper.config.hidden_size
    print(f"Loaded Inkling-2-Mini: L={n_layers}, E={n_exp}, d_ff={d_ff}, d_hid={d_hid}, loop=[{wrapper.config.loop_layer_index_start}..{wrapper.config.loop_layer_index_end})x{wrapper.config.loop_num_passes} ({time.perf_counter()-t0:.1f}s)", flush=True)

    engram_sites = load_s1engr01_host(ENGRAM_PATH, wrapper.layer_devices[2])
    print(f"Loaded Host-Offloaded Engram: {os.path.basename(ENGRAM_PATH)} | sites={sorted(engram_sites.keys())}", flush=True)

    # Shared instrumentation state for all 24 PackedInkling2Experts layers
    inst = {
        "mode": "eval",      # "profile" or "eval"
        "domain": "th",      # "th", "en", "py"
        "engram_on": False,
        "exp_masks": None,   # dict[li -> Tensor(E,) float32 on layer dev]
        "neu_masks": None,   # dict[li -> Tensor(E, d_ff) fp16 on layer dev]
        # Profiling accumulators on CPU
        "prof": {},
    }

    def reset_prof():
        inst["prof"] = {
            tag: {
                "exp_energy": np.zeros((n_layers, n_exp), dtype=np.float64),
                "exp_wsum": np.zeros((n_layers, n_exp), dtype=np.float64),
                "exp_hits": np.zeros((n_layers, n_exp), dtype=np.int64),
                "exp_dom_energy": {d: np.zeros((n_layers, n_exp), dtype=np.float64) for d in ("th", "en", "py")},
                "exp_eng_cos_sum": np.zeros((n_layers, n_exp), dtype=np.float64),
                "exp_eng_cos_w": np.zeros((n_layers, n_exp), dtype=np.float64),
                "neu_energy": np.zeros((n_layers, n_exp, d_ff), dtype=np.float32),
            }
            for tag in ("off", "on")
        }

    def make_instrumented_forward(li: int):
        def instrumented_forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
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

                # Apply whole-expert pruning mask if active!
                if inst["exp_masks"] is not None and li in inst["exp_masks"]:
                    em = inst["exp_masks"][li]
                    w_sorted = w_sorted * em[sorted_exp].unsqueeze(-1)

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
            act_fn_c = _get_swiglu_fn(hs.device)
            act_all = act_fn_c(gate_all, up_all, self.g_cap, self.u_cap).to(self.compute_dtype)
            del gu_all, gu_f, gate_all, up_all

            # Apply intra-expert sub-neuron pruning mask if active!
            if inst["neu_masks"] is not None and li in inst["neu_masks"]:
                nm = inst["neu_masks"][li]
                act_all = act_all * nm[sorted_exp]

            # Record per-neuron activation energy during profiling!
            if inst["mode"] == "profile":
                tag = "on" if inst["engram_on"] else "off"
                neu_acc = torch.zeros((self.num_experts, self.intermediate_dim), dtype=torch.float32, device=hs.device)
                neu_acc.index_add_(0, sorted_exp, act_all.float().abs() * w_sorted)
                inst["prof"][tag]["neu_energy"][li] += neu_acc.cpu().numpy()
                del neu_acc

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

            # Record per-expert output energy & Engram cosine redundancy during profiling!
            if inst["mode"] == "profile":
                tag = "on" if inst["engram_on"] else "off"
                pbuf = inst["prof"][tag]
                out_norm = outs_f.norm(dim=-1)  # (N_act,)
                w_1d = w_sorted.squeeze(-1)
                w_en = w_1d * out_norm
                e_en = torch.zeros(self.num_experts, dtype=torch.float32, device=hs.device)
                e_ws = torch.zeros(self.num_experts, dtype=torch.float32, device=hs.device)
                e_ht = torch.zeros(self.num_experts, dtype=torch.int64, device=hs.device)
                e_en.index_add_(0, sorted_exp, w_en)
                e_ws.index_add_(0, sorted_exp, w_1d)
                e_ht.index_add_(0, sorted_exp, torch.ones_like(sorted_exp, dtype=torch.int64))
                e_en_np = e_en.cpu().numpy()
                pbuf["exp_energy"][li] += e_en_np
                pbuf["exp_wsum"][li] += e_ws.cpu().numpy()
                pbuf["exp_hits"][li] += e_ht.cpu().numpy()
                pbuf["exp_dom_energy"][inst["domain"]][li] += e_en_np

                # Direct vector cosine similarity with Engram delta (L2 for L3..5, L2+L5 for L6..23)!
                if inst["engram_on"] and li >= 3:
                    d_eng = engram_sites[2].last_delta_cpu
                    if li >= 6 and engram_sites[5].last_delta_cpu is not None:
                        d_eng = d_eng + engram_sites[5].last_delta_cpu
                    if d_eng is not None and d_eng.shape[0] == T:
                        d_dev = d_eng.to(hs.device, non_blocking=True)
                        d_tok = d_dev.index_select(0, tok_idx)
                        cos_v = F.cosine_similarity(outs_f, d_tok, dim=-1, eps=1e-6)
                        c_sum = torch.zeros(self.num_experts, dtype=torch.float32, device=hs.device)
                        c_sum.index_add_(0, sorted_exp, cos_v * w_1d)
                        pbuf["exp_eng_cos_sum"][li] += c_sum.cpu().numpy()
                        pbuf["exp_eng_cos_w"][li] += e_ws.cpu().numpy()
                        del d_dev, d_tok, cos_v, c_sum

            outs_f = outs_f * w_sorted
            final_hidden_states.index_add_(0, tok_idx, outs_f)
            return final_hidden_states.to(orig_dtype)
        return instrumented_forward

    for li in range(n_layers):
        exp_mod = wrapper.model.model.layers[li].mlp.experts
        assert isinstance(exp_mod, PackedInkling2Experts)
        exp_mod.forward = types.MethodType(make_instrumented_forward(li), exp_mod)

    def set_engram(on: bool):
        inst["engram_on"] = on
        wrapper.layer_hooks = dict(engram_sites) if on else {}

    # Load disjoint calibration chunks (12 TH, 9 EN, 9 PY -> 30 x 512 = 15,360 tokens)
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
    print(f"Loaded calibration chunks (disjoint from val): { {k: v.shape[0] for k,v in calib_by_dom.items()} }", flush=True)

    # Load held-out validation chunks (24 TH, 16 EN, 16 PY -> 56 x 512 = 28,672 tokens)
    raw_val = load_val_sets()
    val_by_dom = {}
    for dom, n_take in (("th", 24), ("en", 16), ("py", 16)):
        arr = []
        for it in raw_val[dom]:
            if len(arr) >= n_take:
                break
            ids = tok.encode(it["text"], add_special_tokens=False)
            if len(ids) >= 512:
                arr.append(ids[:512])
        val_by_dom[dom] = torch.tensor(arr, dtype=torch.long)
    print(f"Loaded held-out val chunks: { {k: v.shape[0] for k,v in val_by_dom.items()} }", flush=True)

    @torch.no_grad()
    def eval_ppl(engram_on: bool, exp_masks=None, neu_masks=None):
        inst["mode"] = "eval"
        inst["exp_masks"] = exp_masks
        inst["neu_masks"] = neu_masks
        set_engram(engram_on)
        out = {}
        for dom, ten in val_by_dom.items():
            nll_sum, tok_cnt = 0.0, 0
            for i0 in range(0, ten.shape[0], 4):
                xb = ten[i0 : i0 + 4]
                _, pt = wrapper(xb, labels=xb, return_per_token_nll=True)
                nll_sum += float(pt.sum().item())
                tok_cnt += int(pt.numel())
            out[dom] = round(math.exp(min(nll_sum / max(tok_cnt, 1), 20.0)), 4)
        out["macro"] = round((out["th"] + out["en"] + out["py"]) / 3.0, 4)
        inst["exp_masks"] = None
        inst["neu_masks"] = None
        return out

    # Step 0: Baselines (0% pruned)
    print("\n--- [STEP 0] Unpruned Baselines (0% pruned) ---", flush=True)
    base_off = eval_ppl(False)
    base_on = eval_ppl(True)
    base_delta = {k: round(100.0 * (base_on[k] - base_off[k]) / base_off[k], 2) for k in base_off}
    print(f"  0% Pruned OFF : {base_off}", flush=True)
    print(f"  0% Pruned ON  : {base_on} (delta vs OFF: {base_delta})", flush=True)

    # Step 1: Calibration Profiling (OFF vs ON)
    print("\n--- [STEP 1] Profiling Per-Expert & Per-Neuron Redundancy (Engram OFF vs ON) ---", flush=True)
    reset_prof()
    inst["mode"] = "profile"
    inst["exp_masks"] = None
    inst["neu_masks"] = None
    for eng_flag in (False, True):
        set_engram(eng_flag)
        t_p0 = time.perf_counter()
        with torch.no_grad():
            for dom, ten in calib_by_dom.items():
                inst["domain"] = dom
                for i0 in range(0, ten.shape[0], 3):
                    xb_c = ten[i0 : i0 + 3]
                    wrapper(xb_c, labels=xb_c, return_per_token_nll=True)
        print(f"  Profiled engram_on={eng_flag} in {time.perf_counter()-t_p0:.1f}s", flush=True)
    inst["mode"] = "eval"

    p_off = inst["prof"]["off"]
    p_on = inst["prof"]["on"]
    E_off = p_off["exp_energy"]
    E_on = p_on["exp_energy"]
    N_off = p_off["neu_energy"]
    N_on = p_on["neu_energy"]
    cos_eng = p_on["exp_eng_cos_sum"] / np.maximum(p_on["exp_eng_cos_w"], 1e-8)
    drop_ratio = (E_off - E_on) / np.maximum(E_off, 1e-8)

    # Layer-by-layer Redundancy Analysis
    layer_stats = []
    print("\n  Layer | Role    | SumE_OFF -> SumE_ON (dE%)  | MeanCos(exp,eng) | MaxCos | FracExpDropped(>5%)", flush=True)
    for li in range(n_layers):
        role = "Prelude" if li < 6 else ("Loop3x " if li < 18 else "Coda   ")
        so, sn = float(E_off[li].sum()), float(E_on[li].sum())
        de = 100.0 * (sn - so) / max(so, 1e-8)
        mc = float(cos_eng[li].mean()) if li >= 3 else 0.0
        xc = float(cos_eng[li].max()) if li >= 3 else 0.0
        fd = float((drop_ratio[li] > 0.05).mean()) * 100.0
        layer_stats.append({"layer": li, "role": role.strip(), "dE_pct": round(de, 2), "mean_cos": round(mc, 4), "max_cos": round(xc, 4), "frac_exp_drop_gt5pct": round(fd, 1)})
        print(f"  L{li:02d}   | {role} | {so:8.1f} -> {sn:8.1f} ({de:+5.2f}%) | {mc:+.4f}          | {xc:+.4f} | {fd:5.1f}%", flush=True)

    # Helper to build per-layer masks from score arrays (keep top (1-frac) in each eligible layer)
    def make_exp_masks(scores_2d: np.ndarray, prune_frac: float, layers_eligible):
        masks = {}
        for li in layers_eligible:
            k_drop = int(round(n_exp * prune_frac))
            m = np.ones(n_exp, dtype=np.float32)
            if k_drop > 0:
                drop_idx = np.argsort(scores_2d[li])[:k_drop]
                m[drop_idx] = 0.0
            masks[li] = torch.from_numpy(m).to(wrapper.layer_devices[li])
        return masks

    def make_neu_masks(scores_3d: np.ndarray, prune_frac: float, layers_eligible):
        masks = {}
        for li in layers_eligible:
            k_drop = int(round(d_ff * prune_frac))
            m = np.ones((n_exp, d_ff), dtype=np.float16)
            if k_drop > 0:
                # Per-expert intra-expert neuron pruning (keeps same shape/balance per expert!)
                order = np.argsort(scores_3d[li], axis=-1)[:, :k_drop]
                rows = np.arange(n_exp)[:, None]
                m[rows, order] = 0.0
            masks[li] = torch.from_numpy(m).to(wrapper.layer_devices[li])
        return masks

    # Compute ECRP Redundancy-Aware Expert Score:
    # Penalizes experts whose output aligns with Engram (cos_eng > 0) OR whose energy dropped when Engram turned ON!
    # Also protects Python/Code experts via balanced domain weight!
    ecrp_red_score = E_on * (1.0 - 0.5 * np.clip(cos_eng, 0.0, 1.0)) / (1.0 + np.clip(drop_ratio, 0.0, 1.0))
    # Domain-balanced ECRP (protects reasoning/code experts while pruning Engram-covered factual experts!)
    E_on_th = p_on["exp_dom_energy"]["th"]
    E_on_en = p_on["exp_dom_energy"]["en"]
    E_on_py = p_on["exp_dom_energy"]["py"]
    ecrp_reason_score = (0.25 * E_on_th + 0.35 * E_on_en + 0.40 * E_on_py) * (1.0 - 0.5 * np.clip(cos_eng, 0.0, 1.0))

    # Step 2A: Whole-Expert Pruning Shootout (10%, 20%, 30%) across ALL 24 layers AND Non-Loop (L2..5 + L18..23)
    print("\n--- [STEP 2A] Whole-Expert Pruning Shootout (All 24 layers vs Non-Loop L2..5,L18..23) ---", flush=True)
    all_layers = list(range(n_layers))
    nonloop_layers = [2, 3, 4, 5, 18, 19, 20, 21, 22, 23]
    exp_results = []
    for scope_name, elig in (("all24", all_layers), ("nonloop10", nonloop_layers)):
        for frac in (0.10, 0.20, 0.30):
            m_off = make_exp_masks(E_off, frac, elig)
            m_ecrp_e = make_exp_masks(E_on, frac, elig)
            m_ecrp_r = make_exp_masks(ecrp_red_score, frac, elig)
            m_ecrp_c = make_exp_masks(ecrp_reason_score, frac, elig)

            # Check mask overlap (% different experts chosen by ECRP vs Standard OFF!)
            diff_e = float(np.mean([(m_off[li].cpu().numpy() != m_ecrp_e[li].cpu().numpy()).mean() for li in elig])) * 100.0
            diff_r = float(np.mean([(m_off[li].cpu().numpy() != m_ecrp_r[li].cpu().numpy()).mean() for li in elig])) * 100.0

            r_std_off = eval_ppl(False, exp_masks=m_off)
            r_blind_on = eval_ppl(True, exp_masks=m_off)
            r_ecrp_e = eval_ppl(True, exp_masks=m_ecrp_e)
            r_ecrp_r = eval_ppl(True, exp_masks=m_ecrp_r)
            r_ecrp_c = eval_ppl(True, exp_masks=m_ecrp_c)

            rec = {
                "scope": scope_name, "prune_frac": frac,
                "mask_diff_ecrp_e_pct": round(diff_e, 2), "mask_diff_ecrp_r_pct": round(diff_r, 2),
                "std_off": r_std_off, "blind_on": r_blind_on,
                "ecrp_energy": r_ecrp_e, "ecrp_redundancy": r_ecrp_r, "ecrp_reason_protect": r_ecrp_c,
            }
            exp_results.append(rec)
            print(
                f"  [EXP {scope_name:9s} {int(frac*100):2d}%] "
                f"StdOFF={r_std_off['macro']:.4f} (th={r_std_off['th']:.3f},py={r_std_off['py']:.3f}) | "
                f"BlindON={r_blind_on['macro']:.4f} | "
                f"ECRP-E={r_ecrp_e['macro']:.4f} | "
                f"ECRP-Red={r_ecrp_r['macro']:.4f} | "
                f"ECRP-Reas={r_ecrp_c['macro']:.4f} (th={r_ecrp_c['th']:.3f},py={r_ecrp_c['py']:.3f}) [diff={diff_r:.1f}%]",
                flush=True,
            )

    # Step 2B: Intra-Expert Sub-Neuron Pruning Shootout (20%, 35%, 50% FFN channels pruned!)
    print("\n--- [STEP 2B] Intra-Expert Sub-Neuron Pruning Shootout (20%, 35%, 50% channels) ---", flush=True)
    neu_drop = (N_off - N_on) / np.maximum(N_off, 1e-8)
    N_ecrp_red = N_on / (1.0 + np.clip(neu_drop, 0.0, 1.0))
    neu_results = []
    for scope_name, elig in (("all24", all_layers), ("nonloop10", nonloop_layers)):
        for frac in (0.20, 0.35, 0.50):
            mn_off = make_neu_masks(N_off, frac, elig)
            mn_on = make_neu_masks(N_on, frac, elig)
            mn_red = make_neu_masks(N_ecrp_red, frac, elig)

            diff_n = float(np.mean([(mn_off[li].cpu().numpy() != mn_on[li].cpu().numpy()).mean() for li in elig])) * 100.0
            r_std_off = eval_ppl(False, neu_masks=mn_off)
            r_blind_on = eval_ppl(True, neu_masks=mn_off)
            r_ecrp_n = eval_ppl(True, neu_masks=mn_on)
            r_ecrp_nr = eval_ppl(True, neu_masks=mn_red)

            rec = {
                "scope": scope_name, "prune_frac": frac, "mask_diff_pct": round(diff_n, 2),
                "std_off": r_std_off, "blind_on": r_blind_on, "ecrp_neuron": r_ecrp_n, "ecrp_neuron_red": r_ecrp_nr,
            }
            neu_results.append(rec)
            print(
                f"  [NEU {scope_name:9s} {int(frac*100):2d}%] "
                f"StdOFF={r_std_off['macro']:.4f} (th={r_std_off['th']:.3f},py={r_std_off['py']:.3f}) | "
                f"BlindON={r_blind_on['macro']:.4f} | "
                f"ECRP-Neu={r_ecrp_n['macro']:.4f} | "
                f"ECRP-NeuRed={r_ecrp_nr['macro']:.4f} (th={r_ecrp_nr['th']:.3f},py={r_ecrp_nr['py']:.3f}) [diff={diff_n:.1f}%]",
                flush=True,
            )

    summary = {
        "total_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "model": {"n_layers": n_layers, "n_experts": n_exp, "d_ff": d_ff, "d_hid": d_hid},
        "engram_file": os.path.basename(ENGRAM_PATH),
        "unpruned_off": base_off,
        "unpruned_on": base_on,
        "unpruned_delta_pct": base_delta,
        "layer_redundancy_map": layer_stats,
        "whole_expert_pruning": exp_results,
        "sub_neuron_pruning": neu_results,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(summary, open(OUT_JSON, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\n=== [EXP ECRP-01 DONE in {summary['total_minutes']}m] Saved {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
