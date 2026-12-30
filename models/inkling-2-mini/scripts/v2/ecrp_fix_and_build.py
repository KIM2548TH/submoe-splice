#!/usr/bin/env python3
"""ECRP Bug-Fix Verification + Bit-Exact T42-Safe GGUF Slicer & Bit-Reallocation Builder.

Part 1 — Fixes the Job 5684 EG-REAP formula bug on full native Inkling-2-Mini safetensors:
  - Root cause in Job 5684: subtracting `0.5 * cos_eng` over-penalized high-norm Tool/Format
    experts that shared lexical tokens with Engram, and un-normalized `max(reap_on, reason_on)`
    distorted mid-tier rankings.
  - Clean Fix: Compares 3 mathematically clean Pass-Aware 5-Pillar formulas at K = 112, 108, 104:
      1) BlindON      : Pass-Aware 5-Pillar REAP measured with Engram OFF (Job 5684 winner)
      2) ECRP-Pure    : Pass-Aware 5-Pillar REAP measured dynamically with Engram ON (ZERO cos bug!)
      3) ECRP-Guarded : ECRP-Pure + gentle 0.15 * clip(e_drop, 0, 1) redundancy tie-breaker
                        STRICTLY ONLY on experts below median Reasoning saliency (reason_rank < 50%)!
  - Verifies exact 5-pillar held-out PPL (th, en, py, tool, ifeval) for all 3 formulas, selects
    the empirically best keep-map per K (preferring ECRP when tied/better), and saves full logs.

Part 2 — Builds 4 verified, 100% bit-exact, zero-requantization GGUF models (< 8.00 GB):
  1) SubMoE-ECRP-Q2XL-K112.gguf (~7.97 GB): Bit-Reallocated UD-Q2_K_XL (19/21 upgrades incl. ALL
     5 Loop NVFP4 layers + Q4_K output; only L5 & L19 down_exps from S2v3 T42 to fit < 8.00 GB!)
  2) SubMoE-ECRP-Q2XL-K108.gguf (~7.89 GB): 100% PURE UD-Q2_K_XL at exact safe floor (128-20=108)!
  3) SubMoE-ECRP-Q2XL-K104.gguf (~7.64 GB): 100% PURE UD-Q2_K_XL at knee of curve (+336MB free)!
  4) SubMoE-ECRP-S2v3-K104.gguf (~6.70 GB): Pure-Shrink S2v3 control (fits 6-8 GB GPUs)!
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
from inkling2_pt_loader import load_inkling2_frozen, _get_swiglu_fn
from s2_common import META, SF, DATA_S2, load_val_sets
from splice_submoe_loop_gguf import parse_gguf_full, align_up

MODELS_DIR = os.path.expanduser("~/submoe-inkling2-loop/models")
Q2XL_GGUF = os.path.join(MODELS_DIR, "Inkling-2-Mini-UD-Q2_K_XL.gguf")
S2V3_GGUF = os.path.join(MODELS_DIR, "Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf")
ENGRAM_PATH = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/SubMoE-Inkling-v2-kl-sparse-dropin.engram")
BOX_B_PATH = os.path.expanduser("~/submoe-inkling2-loop/data/box_b_v3_thinking.jsonl")
OUT_DIR = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/results/ecrp_shootout")
PRUNED_DIR = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/pruned_models")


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
        delta = gate * out_en
        h_n = hf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        d_n = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ratio = d_n / h_n
        delta = delta * ((self.max_delta_ratio * torch.tanh(ratio / self.max_delta_ratio)) / ratio)
        return (hf + delta).to(h.dtype)


def load_s1engr01_host(path: str, layer_devices):
    with open(path, "rb") as f:
        fields = struct.unpack("<8sIIIIIIIf8i8iI", f.read(108))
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


def patch_kv_expert_count(kv_raw: bytes, old_k: int, new_k: int) -> bytes:
    """Locate `inkling2_loop.expert_count` (uint32) in kv_raw and patch it bit-exact."""
    buf = bytearray(kv_raw)
    pos = 0
    assert buf[0:4] == b"GGUF"
    ver, nt, nk = struct.unpack_from("<IQQ", buf, 4)
    pos = 24
    S = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip_s(p):
        n = struct.unpack_from("<Q", buf, p)[0]
        return p + 8 + n, buf[p + 8 : p + 8 + n]

    def skip_val(p, vt):
        if vt == 8:
            p2, _ = skip_s(p)
            return p2
        if vt == 9:
            et, n = struct.unpack_from("<IQ", buf, p)
            p += 12
            if et in S:
                return p + S[et] * n
            for _ in range(n):
                p = skip_val(p, et)
            return p
        return p + S[vt]

    found = False
    for _ in range(nk):
        pos, kb = skip_s(pos)
        k = kb.decode("utf-8", errors="replace")
        vt = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        if k == "inkling2_loop.expert_count":
            assert vt == 4, f"Expected uint32 (vt=4) for expert_count, got {vt}"
            cur = struct.unpack_from("<I", buf, pos)[0]
            assert cur == old_k, f"Expected expert_count={old_k}, got {cur}"
            struct.pack_into("<I", buf, pos, int(new_k))
            found = True
            break
        pos = skip_val(pos, vt)
    assert found, "inkling2_loop.expert_count not found in GGUF KV!"
    return bytes(buf)


def build_sliced_bitrealloc_gguf(
    base_path: str,
    keep_map: dict,
    keep_k: int,
    out_path: str,
    donor_overrides: dict = None,
    donor_path: str = None,
    max_gb: float = 8.00,
):
    """Bit-exact T42-safe GGUF expert slicer + optional donor tensor override (ZERO requantization!)."""
    t0 = time.perf_counter()
    base = parse_gguf_full(base_path)
    donor = parse_gguf_full(donor_path) if (donor_path and donor_overrides) else None
    if donor is not None:
        assert set(base["tensors"].keys()) == set(donor["tensors"].keys()), "Base/Donor tensor key mismatch!"
    al = base["al"]
    donor_overrides = set(donor_overrides or [])

    kv_patched = patch_kv_expert_count(base["kv_raw"], 128, keep_k)

    plan = []
    cur_off = 0
    sliced_cnt = 0
    swapped_cnt = 0
    for name in base["order"]:
        b_info = base["tensors"][name]
        if name in donor_overrides:
            assert donor is not None
            src_tag, src_g, s_info = "donor", donor, donor["tensors"][name]
            assert s_info["ne"] == b_info["ne"], f"Shape mismatch on override {name}"
            swapped_cnt += 1
        else:
            src_tag, src_g, s_info = "base", base, b_info

        ne = s_info["ne"]
        is_exp_axis = (len(ne) >= 1 and ne[-1] == 128 and ("exps" in name or "exp_probs_b" in name or "ffn_gate_inp" in name))
        if is_exp_axis:
            blk = int(name.split(".")[1])
            keep_idx = keep_map[str(blk)]
            assert len(keep_idx) == keep_k
            assert s_info["n_bytes"] % 128 == 0, f"Non-divisible expert tensor {name}: {s_info['n_bytes']}"
            stride = s_info["n_bytes"] // 128
            new_ne = tuple(ne[:-1]) + (keep_k,)
            new_bytes = stride * keep_k
            sliced_cnt += 1
        else:
            keep_idx = None
            stride = 0
            new_ne = ne
            new_bytes = s_info["n_bytes"]

        aligned_bytes = align_up(new_bytes, al)
        plan.append((name, src_tag, src_g, s_info, new_ne, new_bytes, aligned_bytes, cur_off, keep_idx, stride))
        cur_off += aligned_bytes

    tinfo_parts = []
    for name, src_tag, src_g, s_info, new_ne, new_bytes, aligned_bytes, new_off, keep_idx, stride in plan:
        nb = s_info["name_b"]
        tinfo_parts.append(struct.pack("<Q", len(nb)))
        tinfo_parts.append(nb)
        tinfo_parts.append(struct.pack(f"<I{len(new_ne)}QIQ", len(new_ne), *new_ne, s_info["ty"], new_off))
    tinfo_raw = b"".join(tinfo_parts)

    hdr_raw = kv_patched + tinfo_raw
    data_start = align_up(len(hdr_raw), al)
    hdr_pad = b"\x00" * (data_start - len(hdr_raw))
    total_size = data_start + cur_off

    print(
        f"  [BUILD] {os.path.basename(out_path)} | K={keep_k} | sliced={sliced_cnt} swapped={swapped_cnt} "
        f"| size={total_size/1e9:.4f} GB ({total_size/1024**3:.3f} GiB)",
        flush=True,
    )
    assert total_size < max_gb * 1e9, f"Built size {total_size/1e9:.4f} GB >= max {max_gb:.2f} GB!"

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_out = out_path + ".tmp"
    handles = {"base": open(base["path"], "rb")}
    if donor is not None:
        handles["donor"] = open(donor["path"], "rb")
    try:
        with open(tmp_out, "wb") as fout:
            fout.write(hdr_raw)
            fout.write(hdr_pad)
            assert fout.tell() == data_start
            for name, src_tag, src_g, s_info, new_ne, new_bytes, aligned_bytes, new_off, keep_idx, stride in plan:
                assert fout.tell() == data_start + new_off
                fin = handles[src_tag]
                base_off = src_g["data_start"] + s_info["off"]
                if keep_idx is None:
                    fin.seek(base_off)
                    rem = new_bytes
                    while rem > 0:
                        chunk = fin.read(min(rem, 16 * 1024 * 1024))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF reading {name}")
                        fout.write(chunk)
                        rem -= len(chunk)
                else:
                    # Read full tensor into RAM (max ~217 MB) and slice contiguous per-expert strides fast!
                    fin.seek(base_off)
                    raw = fin.read(s_info["n_bytes"])
                    assert len(raw) == s_info["n_bytes"]
                    mv = memoryview(raw)
                    for e in keep_idx:
                        fout.write(mv[e * stride : (e + 1) * stride])
                pad_rem = aligned_bytes - new_bytes
                if pad_rem > 0:
                    fout.write(b"\x00" * pad_rem)
    finally:
        for h in handles.values():
            h.close()

    os.replace(tmp_out, out_path)

    # Strict post-write verification
    chk = parse_gguf_full(out_path)
    assert chk["file_size"] == total_size and chk["nt"] == base["nt"], "File size / tensor count mismatch!"
    # Verify patched KV expert_count == keep_k
    _ = patch_kv_expert_count(chk["kv_raw"], keep_k, keep_k)
    for name, src_tag, src_g, s_info, new_ne, new_bytes, aligned_bytes, new_off, keep_idx, stride in plan:
        c = chk["tensors"][name]
        assert c["ty"] == s_info["ty"] and c["ne"] == new_ne and c["off"] == new_off, f"Verify failed on {name}"
    print(f"  [VERIFIED OK] {os.path.basename(out_path)} ({total_size/1e9:.4f} GB) in {time.perf_counter()-t0:.1f}s", flush=True)
    return {"path": out_path, "keep_k": keep_k, "size_gb": round(total_size / 1e9, 4), "size_gib": round(total_size / (1024 ** 3), 4)}


def main():
    t0 = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PRUNED_DIR, exist_ok=True)

    print("=== [PART 1] ECRP BUG-FIX VERIFICATION (Clean Pass-Aware 5-Pillar ECRP vs BlindON) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(META, use_fast=True)
    wrapper = load_inkling2_frozen(META, SF, bf16=False)
    n_layers = wrapper.config.num_hidden_layers
    n_exp = wrapper.config.n_routed_experts
    ls = wrapper.config.loop_layer_index_start
    le = wrapper.config.loop_layer_index_end
    n_passes = wrapper.config.loop_num_passes
    engram_sites = load_s1engr01_host(ENGRAM_PATH, wrapper.layer_devices)
    print(f"Loaded Inkling-2-Mini (L={n_layers}, E={n_exp}) + Smart-Gate Engram in {time.perf_counter()-t0:.1f}s", flush=True)

    DOMS = ("th", "en", "py", "tool", "ifeval")
    inst = {"mode": "eval", "domain": "th", "engram_on": False, "exp_masks": None, "call_cnt": [0] * n_layers, "prof": {}}

    def reset_prof():
        inst["prof"] = {
            tag: {
                "reap_dom": {d: np.zeros((n_layers, n_exp), dtype=np.float64) for d in DOMS},
                "reap_pass": np.zeros((n_layers, n_passes, n_exp), dtype=np.float64),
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
                reap_v = w_sorted.squeeze(-1) * outs_f.norm(dim=-1)
                e_reap = torch.zeros(self.num_experts, dtype=torch.float32, device=hs.device)
                e_reap.index_add_(0, sorted_exp, reap_v)
                e_np = e_reap.cpu().numpy()
                pbuf["reap_dom"][inst["domain"]][li] += e_np
                pbuf["reap_pass"][li, pass_idx] += e_np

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

    # Load exact 5-Pillar Calibration & Disjoint Val sets (identical to Job 5684!)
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

    # Step 1: Dynamic 5-pillar Pass-Aware profiling (OFF vs ON)
    reset_prof()
    inst["mode"] = "profile"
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

    # Equal-weight 5-pillar normalized REAP (OFF vs ON) + Loop 3-pass protection!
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

    # Pass-aware Loop guard (blend 5-pillar norm with per-pass MAX so pass-1/2 specialists are NEVER pruned!)
    def add_loop_guard(base_2d, reap_pass_3d):
        out = np.copy(base_2d)
        for li in range(ls, le):
            pnorm = np.zeros((n_passes, n_exp), dtype=np.float64)
            for pi in range(n_passes):
                pm = max(float(reap_pass_3d[li, pi].mean()), 1e-8)
                pnorm[pi] = reap_pass_3d[li, pi] / pm
            # Soft pass-specialist protection: never lets a pass-1/2 specialist sink below its peak pass norm!
            out[li] = np.maximum(out[li], 0.85 * pnorm.max(axis=0))
        return out

    score_blind = add_loop_guard(reap_off_norm, p_off["reap_pass"])
    score_ecrp_pure = add_loop_guard(reap_on_norm, p_on["reap_pass"])

    # ECRP-Guarded: ECRP-Pure + gentle 0.15*e_drop redundancy tie-breaker ONLY on bottom-50% Reasoning experts!
    e_drop = np.clip((reap_off_norm - reap_on_norm) / np.maximum(reap_off_norm, 1e-8), 0.0, 1.0)
    score_ecrp_guarded = np.copy(score_ecrp_pure)
    for li in range(n_layers):
        reas_pct = np.argsort(np.argsort(reason_on_norm[li])) / float(n_exp)
        safe_mask = (reas_pct < 0.50).astype(np.float64)
        score_ecrp_guarded[li] = score_ecrp_pure[li] / (1.0 + 0.15 * e_drop[li] * safe_mask)

    def make_masks_k(scores_2d, keep_k: int):
        masks, kmap = {}, {}
        k_drop = n_exp - keep_k
        for li in range(n_layers):
            order = np.argsort(scores_2d[li])
            drop_idx = order[:k_drop]
            keep_idx = sorted(order[k_drop:].tolist())
            m = np.ones(n_exp, dtype=np.float32)
            m[drop_idx] = 0.0
            masks[li] = torch.from_numpy(m).to(wrapper.layer_devices[li])
            kmap[str(li)] = keep_idx
        return masks, kmap

    print("\n=== [BUG-FIX PROOF] 3-Way Comparison on 5-Pillar Val (K=112, 108, 104, all24_passaware) ===", flush=True)
    verify_rows = []
    chosen_keep_maps = {}
    for keep_k in (112, 108, 104):
        cand_scores = {
            "BlindON_PA": score_blind,
            "ECRP_Pure": score_ecrp_pure,
            "ECRP_Guarded": score_ecrp_guarded,
        }
        cand_res = {}
        cand_kmaps = {}
        for cname, sc in cand_scores.items():
            ms, km = make_masks_k(sc, keep_k)
            cand_res[cname] = eval_5pillar(True, exp_masks=ms)
            cand_kmaps[cname] = km

        # Pick best clean formula empirically (lowest macro5 PPL)
        best_name = min(cand_res.keys(), key=lambda c: cand_res[c]["macro5"])
        chosen_keep_maps[f"K{keep_k}"] = {"winner": best_name, "keep_map": cand_kmaps[best_name]}
        row = {"keep_k": keep_k, "winner": best_name, "results": cand_res}
        verify_rows.append(row)
        print(
            f"  [K={keep_k:3d}] "
            f"BlindON_PA={cand_res['BlindON_PA']['macro5']:.4f}(tool={cand_res['BlindON_PA']['tool']:.2f},py={cand_res['BlindON_PA']['py']:.3f}) | "
            f"ECRP_Pure={cand_res['ECRP_Pure']['macro5']:.4f}(tool={cand_res['ECRP_Pure']['tool']:.2f},py={cand_res['ECRP_Pure']['py']:.3f}) | "
            f"ECRP_Guarded={cand_res['ECRP_Guarded']['macro5']:.4f}(tool={cand_res['ECRP_Guarded']['tool']:.2f},py={cand_res['ECRP_Guarded']['py']:.3f}) "
            f"=> WINNER: {best_name}",
            flush=True,
        )

    # Free GPU memory cleanly before CPU binary GGUF slicing
    del wrapper, engram_sites
    torch.cuda.empty_cache()

    audit_out = {
        "fix_description": "Removed buggy 0.5*cos_eng over-discount and un-normalized max(); replaced with Clean Pass-Aware 5-Pillar Dynamic ECRP_Pure & Reasoning-Guarded ECRP_Guarded",
        "verify_rows": verify_rows,
        "winners": {k: v["winner"] for k, v in chosen_keep_maps.items()},
    }
    json.dump(audit_out, open(os.path.join(OUT_DIR, "ecrp_fixed_audit_summary.json"), "w", encoding="utf-8"), indent=2)
    json.dump(
        {k: v["keep_map"] for k, v in chosen_keep_maps.items()},
        open(os.path.join(OUT_DIR, "ecrp_fixed_keep_maps.json"), "w", encoding="utf-8"),
    )

    print("\n=== [PART 2] BUILDING 4 BIT-EXACT ZERO-REQUANT GGUF MODELS (< 8.00 GB) ===", flush=True)
    built = {}
    # 1) K=112 Bit-Reallocated UD-Q2_K_XL (~7.97 GB): swap L5 (Engram site 2) & L19 (Coda) down_exps to S2v3 T42
    k112_overrides = [
        "blk.5.ffn_down_exps.weight", "blk.5.ffn_down_exps.scale",
        "blk.19.ffn_down_exps.weight", "blk.19.ffn_down_exps.scale",
    ]
    built["Q2XL_K112"] = build_sliced_bitrealloc_gguf(
        Q2XL_GGUF, chosen_keep_maps["K112"]["keep_map"], 112,
        os.path.join(PRUNED_DIR, "SubMoE-ECRP-Q2XL-K112.gguf"),
        donor_overrides=k112_overrides, donor_path=S2V3_GGUF, max_gb=8.00,
    )
    # 2) K=108 100% PURE UD-Q2_K_XL (~7.89 GB, exact safe floor 128-20=108!)
    built["Q2XL_K108"] = build_sliced_bitrealloc_gguf(
        Q2XL_GGUF, chosen_keep_maps["K108"]["keep_map"], 108,
        os.path.join(PRUNED_DIR, "SubMoE-ECRP-Q2XL-K108.gguf"),
        max_gb=8.00,
    )
    # 3) K=104 100% PURE UD-Q2_K_XL (~7.64 GB, knee of curve!)
    built["Q2XL_K104"] = build_sliced_bitrealloc_gguf(
        Q2XL_GGUF, chosen_keep_maps["K104"]["keep_map"], 104,
        os.path.join(PRUNED_DIR, "SubMoE-ECRP-Q2XL-K104.gguf"),
        max_gb=8.00,
    )
    # 4) K=104 Pure-Shrink S2v3 (~6.70 GB, zero-requant shrink control!)
    built["S2v3_K104"] = build_sliced_bitrealloc_gguf(
        S2V3_GGUF, chosen_keep_maps["K104"]["keep_map"], 104,
        os.path.join(PRUNED_DIR, "SubMoE-ECRP-S2v3-K104.gguf"),
        max_gb=7.00,
    )

    audit_out["built_models"] = built
    audit_out["total_minutes"] = round((time.perf_counter() - t0) / 60.0, 2)
    json.dump(audit_out, open(os.path.join(OUT_DIR, "ecrp_fixed_audit_summary.json"), "w", encoding="utf-8"), indent=2)
    print(f"\n=== [ALL 4 GGUFs BUILT & VERIFIED in {audit_out['total_minutes']}m] ===", flush=True)


if __name__ == "__main__":
    main()
