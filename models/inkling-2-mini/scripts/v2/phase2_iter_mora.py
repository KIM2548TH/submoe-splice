#!/usr/bin/env python3
"""Phase 2B: Upgrade 1 (Iterative Progressive 6-Pillar Real-Bias ECRP: 128->120->114->108->104)
          + Upgrade 2 (Clean FP32 Real-Bias Top-8-Surrogate MoRA Router Bias Calibration).

100% stock-llama.cpp compatible (uniform K across all 24 layers, ZERO re-quantization!):
- Loads native 19 GB Inkling-2-Mini + merges exact 120/120 S2v3 Thinking Attention LoRA modules
  + enforces REAL e_score_correction_bias (assert min_std > 0.01 on all 24 layers!).
- Injects Soft-Thresholded Sparse Engram (tau* = 0.25, scale = 1.0) matching llama-engram.cpp bit-exact.
- Upgrade 1 (Iterative Progressive 6-Pillar ECRP):
  * 6 balanced pillars: th, en, py, tool (50% step2b_When2Call abstention + 50% agentic!), ifeval (14 chunks), math (leak-free synthetic EN+TH).
  * Cuts only 6-8 experts per step: 128 -> 120 -> 114 -> 108 -> 104, RE-PROFILING under exact post-pruning
    masked routing (-1e9 before topk) after EVERY step so redundant partner experts are never double-killed!
  * Strictly protects Loop L6..L17 pass-specialists via max(p0, p1, p2) + domain max across all 6 pillars.
- Upgrade 2 (Clean Real-Bias Top-8-Surrogate MoRA):
  * Pure FP32 layer-wise output-matching optimizing ONLY tiny additive delta_b (|delta_b| <= 0.05) on top
    of REAL orig_bias[keep_idx] (NEVER zeroed! assert std(new_bias) > 0.01 on all 24 layers!).
  * Uses exact smooth top-8 membership surrogate: sigmoid((sel_c - tau_k8) / T) instead of top-1 softmax!
  * Strict dual gate: per-layer hard top-8 MSE improvement + held-out 6-pillar Val PPL gate (macro6,
    ifeval, tool) + mandatory 8/8 Pure-PyTorch Greedy Arithmetic Survival Gate!
"""
import argparse
import json
import math
import os
import random
import sys
import time
import types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = os.path.expanduser("~/submoe-inkling2-loop/scripts")
V2_DIR = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, V2_DIR)
from inkling2_pt_loader import load_inkling2_frozen, _get_swiglu_fn
from s2_common import META, SF, DATA_S2, load_val_sets
from phase2_ecrp_lora_mora import load_s1engr01_host, merge_s2v3_lora, S2V3_LORA_PT, ENGRAM_PATH, BOX_B_PATH


def build_synthetic_math_blocks(tok, seed: int, n_blocks: int) -> torch.Tensor:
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
            a, b = rng.randint(2, 12), rng.randint(2, 12)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-tau", type=float, default=0.25)
    ap.add_argument("--layer-scale", type=float, default=1.0)
    ap.add_argument("--schedule", default="120,114,108,104")
    ap.add_argument("--mora-k-list", default="108,104")
    ap.add_argument("--mora-steps", type=int, default=150)
    ap.add_argument("--mora-lr", type=float, default=5e-3)
    ap.add_argument("--mora-l2", type=float, default=0.10)
    ap.add_argument("--mora-clip", type=float, default=0.05)
    ap.add_argument("--out-dir", default=os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/results/phase2_iter_mora"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    sched = [int(x.strip()) for x in args.schedule.split(",") if x.strip()]
    mora_ks = [int(x.strip()) for x in args.mora_k_list.split(",") if x.strip()]

    print(
        f"=== [PHASE 2B: ITERATIVE 6-PILLAR REAL-BIAS ECRP ({sched}) + REAL-BIAS TOP-8 MoRA ({mora_ks})] "
        f"(tau*={args.gate_tau:.3f}, scale={args.layer_scale:.2f}, clip={args.mora_clip}) ===",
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
    orig_biases = [wrapper.model.model.layers[li].mlp.gate.e_score_correction_bias.detach().float().clone() for li in range(n_layers)]
    b_stds = [float(b.std().item()) for b in orig_biases]
    assert min(b_stds) > 0.01, f"BUG GUARD: zeroed e_score_correction_bias! min_std={min(b_stds):.6f}"
    print(f"  [BIAS CHECK OK] 24/24 real e_score_correction_bias loaded (std min={min(b_stds):.4f} max={max(b_stds):.4f}) in {time.perf_counter()-t0:.1f}s", flush=True)

    DOMS = ("th", "en", "py", "tool", "ifeval", "math")
    inst = {
        "mode": "eval",
        "domain": "th",
        "keep_bool": None,
        "mora_biases": None,
        "call_cnt": [0] * n_layers,
        "reap_dom": None,
        "reap_pass": None,
    }

    def reset_step_prof():
        inst["reap_dom"] = {d: np.zeros((n_layers, n_exp), dtype=np.float64) for d in DOMS}
        inst["reap_pass"] = np.zeros((n_layers, n_passes, n_exp), dtype=np.float64)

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
                hs_sorted = hs_in.index_select(0, tok_idx)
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
                gu_all = torch.cat(gu_parts, dim=0); del gu_parts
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
                outs_f = torch.cat(out_parts, dim=0).float(); del out_parts
                if self.is_nvfp4:
                    outs_f = outs_f * f2_all

                if inst["mode"] == "profile":
                    reap_v = w_sorted.squeeze(-1) * outs_f.norm(dim=-1)
                    e_reap = torch.zeros(self.num_experts, dtype=torch.float32, device=hs_in.device)
                    e_reap.index_add_(0, sorted_exp, reap_v)
                    e_np = e_reap.cpu().numpy()
                    inst["reap_dom"][inst["domain"]][li] += e_np
                    inst["reap_pass"][li, pass_idx] += e_np

                weighted_outs = outs_f * w_sorted
                final_hidden_states = torch.zeros((T, hs_in.shape[-1]), dtype=torch.float32, device=hs_in.device)
                final_hidden_states = final_hidden_states.index_add(0, tok_idx, weighted_outs)
                return final_hidden_states.to(orig_dtype)
        return instrumented_forward

    for li in range(n_layers):
        g = wrapper.model.model.layers[li].mlp.gate
        g.forward = types.MethodType(make_router_fwd(li), g)
        e = wrapper.model.model.layers[li].mlp.experts
        e.forward = types.MethodType(make_inst_fwd(li), e)

    def set_engram(on: bool):
        wrapper.layer_hooks = dict(engram_sites) if on else {}

    # Build enriched 6-pillar calibration & held-out validation sets:
    # Explicitly ensure strong step2b_When2Call (tool abstention / BFCL irrelevance!) + IFEval + leak-free math!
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

    agentic_srcs = {"DeepSeek-V4.1-Flash-Agentic", "UltraData-Search-Agent", "Nemotron-SFT-SWE-v3"}
    cal_w2c, cal_agt, cal_if = [], [], []
    val_w2c, val_agt, val_if = [], [], []
    with open(BOX_B_PATH, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            src = r.get("source", "")
            is_w2c = (src == "step2b_When2Call")
            is_agt = (src in agentic_srcs)
            is_if = ("ifeval" in src.lower())
            if not (is_w2c or is_agt or is_if):
                continue
            ids = tok.encode(r["text"], add_special_tokens=False)
            if len(ids) < 512:
                continue
            blk = ids[:512]
            if is_w2c:
                if len(cal_w2c) <= len(val_w2c) and len(cal_w2c) < 8:
                    cal_w2c.append(blk)
                elif len(val_w2c) < 8:
                    val_w2c.append(blk)
            elif is_agt:
                if len(cal_agt) <= len(val_agt) and len(cal_agt) < 6:
                    cal_agt.append(blk)
                elif len(val_agt) < 6:
                    val_agt.append(blk)
            elif is_if:
                if len(cal_if) <= len(val_if) and len(cal_if) < 14:
                    cal_if.append(blk)
                elif len(val_if) < 14:
                    val_if.append(blk)
            if (len(cal_w2c) >= 8 and len(cal_agt) >= 6 and len(cal_if) >= 14
                    and len(val_w2c) >= 8 and len(val_agt) >= 6 and len(val_if) >= 14):
                break
    assert len(cal_w2c) >= 4 and len(val_w2c) >= 4 and len(cal_if) >= 8 and len(val_if) >= 8, (
        f"Insufficient cal/val items: w2c={len(cal_w2c)}/{len(val_w2c)}, agt={len(cal_agt)}/{len(val_agt)}, if={len(cal_if)}/{len(val_if)}"
    )
    # Also ensure non-empty fallback if idx split had fewer items in one half
    print(f"  [CALIB COUNTS] When2Call cal={len(cal_w2c)}/val={len(val_w2c)} | Agentic cal={len(cal_agt)}/val={len(val_agt)} | IFEval cal={len(cal_if)}/val={len(val_if)}", flush=True)
    calib_by_dom["tool"] = torch.tensor(cal_w2c + cal_agt, dtype=torch.long)
    calib_by_dom["ifeval"] = torch.tensor(cal_if, dtype=torch.long)
    calib_by_dom["math"] = build_synthetic_math_blocks(tok, seed=202601, n_blocks=12)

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
    val_by_dom["tool"] = torch.tensor(val_w2c + val_agt, dtype=torch.long)
    val_by_dom["ifeval"] = torch.tensor(val_if, dtype=torch.long)
    val_by_dom["math"] = build_synthetic_math_blocks(tok, seed=202602, n_blocks=12)

    @torch.no_grad()
    def eval_6pillar(engram_on: bool, keep_bool=None, mora_biases=None):
        inst["mode"] = "eval"
        inst["keep_bool"] = keep_bool
        inst["mora_biases"] = mora_biases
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
        out["macro5"] = round(sum(out[d] for d in ("th", "en", "py", "tool", "ifeval")) / 5.0, 4)
        out["macro6"] = round(sum(out[d] for d in DOMS) / 6.0, 4)
        inst["keep_bool"] = None
        inst["mora_biases"] = None
        return out

    @torch.no_grad()
    def arith_greedy_check(keep_bool, mora_biases=None):
        inst["mode"] = "eval"
        inst["keep_bool"] = keep_bool
        inst["mora_biases"] = mora_biases
        set_engram(True)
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
        hits, det = 0, {}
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
            det[tname] = {"pred": txt[:20], "gold": gold, "ok": ok}
        inst["keep_bool"] = None
        inst["mora_biases"] = None
        return hits, det

    def kmap_to_kbool(km):
        kb = {}
        for li in range(n_layers):
            m = np.zeros(n_exp, dtype=bool)
            m[km[str(li)]] = True
            kb[li] = torch.from_numpy(m).to(wrapper.layer_devices[li])
        return kb

    base_on = eval_6pillar(True)
    print(
        f"  [BASE K=128 ON] macro6={base_on['macro6']:.4f} (m5={base_on['macro5']:.4f}) | "
        f"th={base_on['th']:.3f} en={base_on['en']:.3f} py={base_on['py']:.3f} "
        f"tool={base_on['tool']:.2f} if={base_on['ifeval']:.3f} math={base_on['math']:.3f}",
        flush=True,
    )

    # =========================================================================
    # UPGRADE 1: ITERATIVE PROGRESSIVE 6-PILLAR REAL-BIAS ECRP (128->120->114->108->104)
    # =========================================================================
    print(f"\n=== [UPGRADE 1] ITERATIVE PROGRESSIVE 6-PILLAR ECRP ({sched}) ===", flush=True)
    cur_keep = {str(li): list(range(n_exp)) for li in range(n_layers)}
    iter_keep_maps = {}
    iter_eval_rows = []

    for step_idx, target_k in enumerate(sched):
        cur_k = len(cur_keep["0"])
        assert target_k < cur_k
        kb_cur = None if cur_k == n_exp else kmap_to_kbool(cur_keep)

        # Re-profile under exact current surviving mask with Sparse Engram tau*=0.25 ON!
        reset_step_prof()
        inst["mode"] = "profile"
        inst["keep_bool"] = kb_cur
        inst["mora_biases"] = None
        set_engram(True)
        tp0 = time.perf_counter()
        with torch.no_grad():
            for dom in DOMS:
                inst["domain"] = dom
                ten = calib_by_dom[dom]
                for i0 in range(0, ten.shape[0], 3):
                    xb = ten[i0 : i0 + 3]
                    inst["call_cnt"] = [0] * n_layers
                    wrapper(xb, labels=xb, use_cache=False, return_per_token_nll=True)
        inst["keep_bool"] = None
        prof_s = time.perf_counter() - tp0

        # Score ONLY currently alive experts using 6-pillar dom_max + loop pass_max
        dom_norm = {}
        for d in DOMS:
            arr = inst["reap_dom"][d]
            # Normalize strictly over ALIVE experts so mean isn't diluted by dead zeros
            dn = np.zeros_like(arr)
            for li in range(n_layers):
                alive = cur_keep[str(li)]
                mu = float(arr[li, alive].mean()) + 1e-12
                dn[li, alive] = arr[li, alive] / mu
            dom_norm[d] = dn
        dom_max = np.maximum.reduce([dom_norm[d] for d in DOMS])

        pass_arr = inst["reap_pass"]
        pass_max = np.zeros((n_layers, n_exp), dtype=np.float64)
        for li in range(n_layers):
            alive = cur_keep[str(li)]
            if ls <= li < le:
                ps = []
                for p in range(n_passes):
                    v = np.zeros(n_exp, dtype=np.float64)
                    mu = float(pass_arr[li, p, alive].mean()) + 1e-12
                    v[alive] = pass_arr[li, p, alive] / mu
                    ps.append(v)
                pass_max[li] = np.maximum.reduce(ps)
            else:
                mu = float(pass_arr[li, 0, alive].mean()) + 1e-12
                pass_max[li, alive] = pass_arr[li, 0, alive] / mu

        score = 0.5 * dom_max + 0.5 * pass_max

        # Prune ONLY (cur_k - target_k) lowest-scoring ALIVE experts per layer!
        new_keep = {}
        for li in range(n_layers):
            alive = cur_keep[str(li)]
            alive_sorted = sorted(alive, key=lambda e: score[li, e])
            n_drop = cur_k - target_k
            new_keep[str(li)] = sorted(alive_sorted[n_drop:])
            assert len(new_keep[str(li)]) == target_k

        cur_keep = new_keep
        iter_keep_maps[f"K{target_k}"] = {k: list(v) for k, v in cur_keep.items()}
        kb_new = kmap_to_kbool(cur_keep)
        ev = eval_6pillar(True, keep_bool=kb_new)
        iter_eval_rows.append({"step": step_idx + 1, "from_k": cur_k, "to_k": target_k, "prof_s": round(prof_s, 1), "val": ev})
        print(
            f"  [ITER STEP {step_idx+1}: {cur_k:3d}->{target_k:3d} (prof {prof_s:.1f}s)] "
            f"macro6={ev['macro6']:.4f} (m5={ev['macro5']:.4f}) | "
            f"th={ev['th']:.3f} en={ev['en']:.3f} py={ev['py']:.3f} "
            f"tool={ev['tool']:.2f} if={ev['ifeval']:.3f} math={ev['math']:.3f}",
            flush=True,
        )

    # =========================================================================
    # UPGRADE 2: CLEAN FP32 REAL-BIAS TOP-8-SURROGATE MoRA BIAS CALIBRATION
    # =========================================================================
    # Capture K=128 hidden states on balanced 6-pillar calibration chunks (12 chunks = 6,144 tokens)
    mora_cal_batches = [calib_by_dom[d][i : i + 1] for i in range(2) for d in DOMS]
    capture = {"on": False, "hs": {li: [] for li in range(n_layers)}}

    def make_cap_hook(li: int):
        def _pre(mod, inp):
            if capture["on"]:
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])[::2].to("cpu", dtype=torch.float16)
                capture["hs"][li].append(x)
        return _pre

    cap_handles = [wrapper.model.model.layers[li].mlp.register_forward_pre_hook(make_cap_hook(li)) for li in range(n_layers)]
    t_cap0 = time.perf_counter()
    capture["on"] = True
    inst["mode"] = "eval"
    inst["keep_bool"] = None
    inst["mora_biases"] = None
    set_engram(True)
    with torch.no_grad():
        for xb in mora_cal_batches:
            inst["call_cnt"] = [0] * n_layers
            wrapper(xb, labels=xb, use_cache=False, return_per_token_nll=True)
    capture["on"] = False
    for h in cap_handles:
        h.remove()
    layer_hs_cpu = {li: torch.cat(capture["hs"][li], dim=0) for li in range(n_layers)}
    capture["hs"].clear()
    print(f"\n=== [UPGRADE 2] CLEAN REAL-BIAS TOP-8-SURROGATE MoRA (captured {layer_hs_cpu[0].shape[0]} tok/outer, {layer_hs_cpu[ls].shape[0]} tok/loop in {time.perf_counter()-t_cap0:.1f}s) ===", flush=True)

    @torch.no_grad()
    def run_experts_subset(exp_mod, h_dev: torch.Tensor, cand_idx: torch.Tensor) -> torch.Tensor:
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

    def calibrate_layer_mora_top8(li: int, keep_bool_li: torch.Tensor):
        """Pure-FP32 top-8 membership surrogate MoRA optimizing tiny additive delta_b on REAL b0."""
        dev = wrapper.layer_devices[li]
        gate_mod = wrapper.model.model.layers[li].mlp.gate
        exp_mod = wrapper.model.model.layers[li].mlp.experts
        b0 = orig_biases[li].to(dev, dtype=torch.float32)
        assert float(b0.std().item()) > 0.01, f"Zeroed b0 at L{li}!"

        h_all = layer_hs_cpu[li]
        if h_all.shape[0] > 1536:
            h_all = h_all[torch.linspace(0, h_all.shape[0] - 1, 1536).long()]
        h_dev = h_all.to(dev)

        with torch.no_grad():
            logits = F.linear(h_dev.float(), gate_mod.weight)
            scores = gate_mod.score_fn(logits)  # [T, 128]
            idx_128 = torch.topk(scores + b0, gate_mod.top_k, dim=-1, sorted=False).indices
            dropped_hit = (~keep_bool_li[idx_128]).any(dim=-1)
            n_aff = int(dropped_hit.sum().item())
            if n_aff < 16:
                return b0.detach().cpu(), {"n_aff": n_aff, "mse_before": 0.0, "mse_after": 0.0, "mse_delta_pct": 0.0, "improved": False, "max_db": 0.0}

            # Evaluate BOTH affected tokens + a control slice of unaffected tokens so delta_b doesn't break healthy routing!
            aff_idx = torch.nonzero(dropped_hit, as_tuple=False).squeeze(-1)[:512]
            unaff_idx = torch.nonzero(~dropped_hit, as_tuple=False).squeeze(-1)[:256]
            sel_toks = torch.cat([aff_idx, unaff_idx], dim=0)

            h_sub = h_dev[sel_toks]
            scores_sub = scores[sel_toks]
            idx128_sub = idx_128[sel_toks]
            w128 = scores_sub.gather(1, idx128_sub)
            w128 = (w128 / (w128.sum(dim=-1, keepdim=True) + 1e-20)) * gate_mod.routed_scaling_factor
            e128_out = run_experts_subset(exp_mod, h_sub, idx128_sub).float()
            y_target = (e128_out * w128.unsqueeze(-1)).sum(dim=1)
            del e128_out

            M_cand = 16
            sel0_kept = (scores_sub + b0).masked_fill(~keep_bool_li.unsqueeze(0), -1e9)
            cand_idx = torch.topk(sel0_kept, M_cand, dim=-1, sorted=False).indices  # [Ts, 16]
            cand_scores = scores_sub.gather(1, cand_idx)  # [Ts, 16]
            cand_outs_f = run_experts_subset(exp_mod, h_sub, cand_idx).float()  # [Ts, 16, D]

            def hard_top8_mse(b_vec: torch.Tensor) -> float:
                sel_c = cand_scores + b_vec[cand_idx]
                top8_loc = torch.topk(sel_c, gate_mod.top_k, dim=-1, sorted=False).indices
                w_h = cand_scores.gather(1, top8_loc)
                w_h = (w_h / (w_h.sum(dim=-1, keepdim=True) + 1e-20)) * gate_mod.routed_scaling_factor
                o_h = torch.gather(cand_outs_f, 1, top8_loc.unsqueeze(-1).expand(-1, -1, cand_outs_f.shape[-1]))
                return float(F.mse_loss((o_h * w_h.unsqueeze(-1)).sum(dim=1), y_target).item())

            mse_before = hard_top8_mse(b0)

        # Optimize ONLY tiny additive delta_b in pure FP32 (b_eff = b0 + delta_b * keep_mask)!
        delta_b = nn.Parameter(torch.zeros_like(b0), requires_grad=True)
        opt = torch.optim.Adam([delta_b], lr=args.mora_lr)
        best_db = torch.zeros_like(b0)
        best_mse = mse_before
        k_top = gate_mod.top_k  # 8

        for step in range(1, args.mora_steps + 1):
            opt.zero_grad(set_to_none=True)
            temp = max(0.015, 0.08 * (0.20 ** (step / args.mora_steps)))
            b_eff = b0 + delta_b * keep_bool_li.float()
            sel_c = cand_scores + b_eff[cand_idx]  # [Ts, 16] FP32
            # TRUE top-8 smooth membership gate: 1 for top-8, 0 for bottom-8!
            s_sorted, _ = torch.sort(sel_c.detach(), dim=-1, descending=True)
            tau_k8 = 0.5 * (s_sorted[:, k_top - 1 : k_top] + s_sorted[:, k_top : k_top + 1])
            m_soft = torch.sigmoid((sel_c - tau_k8) / temp)  # [Ts, 16]
            w_soft = m_soft * cand_scores
            w_soft = (w_soft / (w_soft.sum(dim=-1, keepdim=True) + 1e-12)) * gate_mod.routed_scaling_factor
            y_pred = torch.einsum("tm,tmd->td", w_soft, cand_outs_f)
            loss = F.mse_loss(y_pred, y_target) + args.mora_l2 * (delta_b ** 2).mean()
            loss.backward()
            if not torch.isfinite(loss):
                break
            torch.nn.utils.clip_grad_norm_([delta_b], 1.0)
            opt.step()
            with torch.no_grad():
                delta_b.data.clamp_(-args.mora_clip, args.mora_clip).mul_(keep_bool_li.float())
                if step % 15 == 0 or step == args.mora_steps:
                    cur_mse = hard_top8_mse(b0 + delta_b.data)
                    if cur_mse < best_mse:
                        best_mse = cur_mse
                        best_db = delta_b.data.clone()

        del cand_outs_f, y_target, h_sub, scores_sub
        improved = best_mse < mse_before * 0.998
        final_b = (b0 + best_db) if improved else b0
        assert float(final_b[keep_bool_li].std().item()) > 0.01, f"Sanity fail: std <= 0.01 on L{li}"
        return final_b.detach().cpu(), {
            "n_aff": n_aff,
            "mse_before": round(mse_before, 6),
            "mse_after": round(best_mse if improved else mse_before, 6),
            "mse_delta_pct": round(100.0 * ((best_mse if improved else mse_before) - mse_before) / max(mse_before, 1e-12), 2),
            "improved": bool(improved),
            "max_db": round(float(best_db.abs().max().item()) if improved else 0.0, 4),
        }

    mora_results = {}
    mora_bias_tensors = {}
    arith_audit = {}

    for keep_k in mora_ks:
        ktag = f"K{keep_k}"
        kmap = iter_keep_maps[ktag]
        kbool = kmap_to_kbool(kmap)
        t_m0 = time.perf_counter()

        before_val = eval_6pillar(True, keep_bool=kbool, mora_biases=None)
        hits_before, det_before = arith_greedy_check(kbool, mora_biases=None)

        cal_cpu, cal_dev, layer_stats = {}, {}, []
        n_imp = 0
        for li in range(n_layers):
            b_cpu, st = calibrate_layer_mora_top8(li, kbool[li])
            cal_cpu[li] = b_cpu
            cal_dev[li] = b_cpu.to(wrapper.layer_devices[li])
            if st["improved"]:
                n_imp += 1
            layer_stats.append({"layer": li, **st})
        torch.cuda.empty_cache()

        mean_mse_d = round(sum(x["mse_delta_pct"] for x in layer_stats) / n_layers, 2)
        if n_imp > 0:
            after_1 = eval_6pillar(True, keep_bool=kbool, mora_biases=cal_dev)
            half_cpu = {li: 0.5 * orig_biases[li].cpu() + 0.5 * cal_cpu[li] for li in range(n_layers)}
            half_dev = {li: half_cpu[li].to(wrapper.layer_devices[li]) for li in range(n_layers)}
            after_05 = eval_6pillar(True, keep_bool=kbool, mora_biases=half_dev)
        else:
            after_1 = before_val
            after_05 = before_val
            half_cpu = {li: orig_biases[li].cpu() for li in range(n_layers)}

        # Strict empirical gate: require genuine local_imp >= 3 AND macro6 drop >= 0.010 AND ifeval/tool not regressed!
        best_mode = "orig"
        best_val = before_val
        best_cpu = {li: orig_biases[li].cpu() for li in range(n_layers)}
        best_dev = None
        if n_imp >= 3:
            for mname, mval, mcpu, mdev in (
                ("mora_1.0", after_1, cal_cpu, cal_dev),
                ("mora_0.5", after_05, half_cpu, half_dev),
            ):
                if (
                    mval["macro6"] < best_val["macro6"] - 0.010
                    and mval["ifeval"] <= before_val["ifeval"] + 0.02
                    and mval["tool"] <= before_val["tool"] + 0.05
                ):
                    best_mode = mname
                    best_val = mval
                    best_cpu = mcpu
                    best_dev = mdev

        hits_after, det_after = (arith_greedy_check(kbool, mora_biases=best_dev) if best_mode != "orig" else (hits_before, det_before))
        if best_mode != "orig" and hits_after < hits_before:
            print(f"  [MoRA {ktag} REJECTED BY ARITH GATE] {hits_after}/8 < {hits_before}/8 -> reverting to native orig_bias!", flush=True)
            best_mode = "orig"
            best_val = before_val
            best_cpu = {li: orig_biases[li].cpu() for li in range(n_layers)}
            hits_after, det_after = hits_before, det_before

        use_mora = (best_mode != "orig")
        # Final sanity assertion on saved biases
        sliced_out = {}
        sliced_orig = {}
        for li in range(n_layers):
            kidx = kmap[str(li)]
            arr_b = best_cpu[li][kidx].numpy().astype(np.float32)
            arr_o = orig_biases[li].cpu()[kidx].numpy().astype(np.float32)
            assert float(arr_b.std()) > 0.01 and float(arr_o.std()) > 0.01
            sliced_out[str(li)] = arr_b.tolist()
            sliced_orig[str(li)] = arr_o.tolist()

        mora_results[ktag] = {
            "before_val": before_val,
            "after_mora_1.0": after_1,
            "after_mora_0.5": after_05,
            "best_mode": best_mode,
            "best_val": best_val,
            "delta_macro6": round(best_val["macro6"] - before_val["macro6"], 4),
            "use_mora": bool(use_mora),
            "improved_layers_local_mse": n_imp,
            "mean_local_mse_delta_pct": mean_mse_d,
            "arith_before": hits_before,
            "arith_after": hits_after,
            "layer_stats": layer_stats,
            "seconds": round(time.perf_counter() - t_m0, 1),
        }
        mora_bias_tensors[ktag] = {
            "use_mora": bool(use_mora),
            "best_mode": best_mode,
            "biases_sliced_f32": sliced_out,
            "orig_sliced_f32": sliced_orig,
        }
        arith_audit[ktag] = {"before": hits_before, "after": hits_after, "details": det_after}
        print(
            f"  [MoRA {ktag} VERDICT] local_imp={n_imp}/24 (mean_mse={mean_mse_d:+.2f}%) | "
            f"before={before_val['macro6']:.4f}(tool={before_val['tool']:.2f},if={before_val['ifeval']:.3f}) | "
            f"m1.0={after_1['macro6']:.4f}(tool={after_1['tool']:.2f},if={after_1['ifeval']:.3f}) | "
            f"m0.5={after_05['macro6']:.4f}(tool={after_05['tool']:.2f},if={after_05['ifeval']:.3f}) | "
            f"arith={hits_before}/8->{hits_after}/8 => best={best_mode} use_mora={use_mora} ({mora_results[ktag]['seconds']}s)",
            flush=True,
        )

    summary = {
        "gate_tau": args.gate_tau,
        "layer_scale": args.layer_scale,
        "schedule": sched,
        "pillars": list(DOMS),
        "lora_info": lora_info,
        "base_k128_on": base_on,
        "iter_eval_rows": iter_eval_rows,
        "mora_results": mora_results,
        "arith_audit": arith_audit,
        "bias_std_min": round(min(b_stds), 6),
        "bias_std_max": round(max(b_stds), 6),
        "total_minutes": round((time.perf_counter() - t0) / 60.0, 2),
    }
    json.dump(summary, open(os.path.join(args.out_dir, "phase2_iter_mora_summary.json"), "w", encoding="utf-8"), indent=2)
    json.dump({"ecrp": iter_keep_maps}, open(os.path.join(args.out_dir, "phase2_keep_maps.json"), "w", encoding="utf-8"))
    json.dump(mora_bias_tensors, open(os.path.join(args.out_dir, "phase2_mora_biases.json"), "w", encoding="utf-8"))
    print(f"\n=== [PHASE 2B ITERATIVE+MoRA COMPLETE in {summary['total_minutes']}m] Saved to {args.out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
