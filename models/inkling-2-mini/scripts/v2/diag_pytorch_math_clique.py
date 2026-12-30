#!/usr/bin/env python3
"""60-second smoking-gun PyTorch diagnostic: Arithmetic Clique vs GGUF slicing bug!

1. Loads Inkling-2-Mini + S2v3 LoRA (with fixed real e_score_correction_bias) on RTX 2080 Ti.
2. Tests exact PyTorch (ZERO GGUF, ZERO llama.cpp!) on:
   - Math/arithmetic NLL/PPL at K=128 vs K=108 vs K=104 (using 5-pillar no-math keep_maps!)
   - Exact greedy PyTorch generation on 6 simple arithmetic prompts (200+25, 75*8, 30/6, 126+54, 80*120, 10000*1.21)
     at K=128 vs K=108 vs K=104!
   - Profiles Math REAP expert importance at K=128 and reports how many top-ranked Math experts were DROPPED
     by the 5-pillar (th/en/py/tool/ifeval, NO-MATH) K=108 and K=104 masks!
"""
import json
import math
import os
import sys
import types
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, os.path.expanduser("~/submoe-inkling2-loop/scripts"))
sys.path.insert(0, os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval"))
from inkling2_pt_loader import load_inkling2_frozen, _get_swiglu_fn
from s2_common import META, SF
from phase2_ecrp_lora_mora import merge_s2v3_lora, S2V3_LORA_PT

KMAPS_PATH = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/results/phase2_ecrp_realbias/phase2_keep_maps.json")

# Pure arithmetic / multi-step math corpus (100% disjoint from GSM8K eval!)
MATH_CORPUS = [
    "Calculate carefully step by step:\n"
    "1) 200 + 25 = 225. Check: 200 + 20 = 220, 220 + 5 = 225.\n"
    "2) 75 * 8 = 600. Check: 70 * 8 = 560, 5 * 8 = 40, 560 + 40 = 600.\n"
    "3) 30 / 6 = 5. Check: 5 * 6 = 30.\n"
    "4) 126 + 54 = 180. Check: 126 + 50 = 176, 176 + 4 = 180.\n"
    "5) 80 * 120 = 9600. Check: 8 * 12 = 96, times 100 = 9600.\n"
    "6) 3 * 4 * 2 * 1 * 3 * 2 = 144. Check: 24 * 6 = 144.\n"
    "7) 120 / 20 = 6, and 7 * 6 = 42.\n"
    "8) 10000 * 1.10 = 11000, and 11000 * 1.10 = 12100.\n"
    "9) 1/6 + 1/12 = 2/12 + 1/12 = 3/12 = 1/4, and 1 / (1/4) = 4.\n"
    "10) 48.50 + 66.50 = 115.00; 3 * 16.50 = 49.50; 3 * 22.50 = 67.50; 49.50 + 67.50 = 117.00.\n",

    "Arithmetic drill and word problems:\n"
    "Problem A: A factory produces 37 boxes per hour for 14 hours. 37 * 14 = 37 * 10 + 37 * 4 = 370 + 148 = 518 boxes.\n"
    "Problem B: A train travels 85 km/h for 6 hours, covering 85 * 6 = 510 km. Returning at 60 km/h takes 510 / 60 = 8.5 hours.\n"
    "Problem C: 18% of 450 = 0.18 * 450 = 81. Adding 450 + 81 = 531.\n"
    "Problem D: Ratio 5:9 with total 168 means 14 parts, each part = 168 / 14 = 12, so 5*12 = 60 and 9*12 = 108.\n"
    "Problem E: 749 + 386 = 1135; 1135 - 478 = 657; 657 * 3 = 1971; 1971 / 9 = 219.\n"
    "Problem F: Compound interest of 8% on 25000 for 2 years: 25000 * 1.08 = 27000; 27000 * 1.08 = 29160.\n"
    "Problem G: Rectangle 45 cm by 32 cm has area 45 * 32 = 1440 sq cm and perimeter 2 * (45 + 32) = 154 cm.\n",
]

ARITH_PROMPTS = [
    ("200+25",  "Compute 200 + 25 = "),
    ("75*8",    "Compute 75 * 8 = "),
    ("30/6",    "Compute 30 / 6 = "),
    ("126+54",  "Compute 126 + 54 = "),
    ("80*120",  "Compute 80 * 120 = "),
    ("120/20",  "Compute 120 / 20 = "),
    ("7*18+9*12", "Compute step by step: 7 * 18 = 126, 9 * 12 = 108, so 126 + 108 = "),
    ("10000*1.21", "Compute 10000 * 1.1 * 1.1 = "),
]


def main():
    tok = AutoTokenizer.from_pretrained(META, use_fast=True)
    wrapper = load_inkling2_frozen(META, SF, bf16=False)
    merge_s2v3_lora(wrapper, S2V3_LORA_PT)
    kmaps = json.load(open(KMAPS_PATH))

    n_layers = wrapper.config.num_hidden_layers
    n_exp = wrapper.config.n_routed_experts
    inst = {"keep_bool": None, "prof": False, "math_reap": np.zeros((n_layers, n_exp), dtype=np.float64)}

    def make_router_fwd(li):
        def fwd(self, hidden_states):
            hs = hidden_states.float()
            flat = hs.reshape(-1, self.hidden_dim)
            logits = F.linear(flat, self.weight)
            scores = self.score_fn(logits)
            sel = scores + self.e_score_correction_bias
            if inst["keep_bool"] is not None:
                sel = sel.masked_fill(~inst["keep_bool"][li].unsqueeze(0), -1e9)
            indices = torch.topk(sel, self.top_k, dim=-1, sorted=False).indices
            weights = scores.gather(1, indices)
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            return logits, weights * self.routed_scaling_factor, indices
        return fwd

    def make_exp_fwd(li):
        orig_fwd = wrapper.model.model.layers[li].mlp.experts.forward
        def fwd(self, hidden_states, top_k_index, top_k_weights):
            if inst["prof"]:
                # Simple routing-weight mass proxy per expert (super fast!)
                e_mass = torch.zeros(self.num_experts, dtype=torch.float32, device=hidden_states.device)
                e_mass.index_add_(0, top_k_index.reshape(-1), top_k_weights.reshape(-1).float())
                inst["math_reap"][li] += e_mass.cpu().numpy()
            return orig_fwd(hidden_states, top_k_index, top_k_weights)
        return fwd

    for li in range(n_layers):
        g = wrapper.model.model.layers[li].mlp.gate
        g.forward = types.MethodType(make_router_fwd(li), g)
        e = wrapper.model.model.layers[li].mlp.experts
        e.forward = types.MethodType(make_exp_fwd(li), e)

    def make_kb(km):
        out = {}
        for li in range(n_layers):
            m = np.zeros(n_exp, dtype=bool)
            m[km[str(li)]] = True
            out[li] = torch.from_numpy(m).to(wrapper.layer_devices[li])
        return out

    # 1. Measure Math PPL in pure PyTorch (K=128 vs K=108 vs K=104)
    ids_list = [torch.tensor([tok.encode(txt, add_special_tokens=False)], dtype=torch.long) for txt in MATH_CORPUS]

    @torch.no_grad()
    def eval_math_ppl(kb, profile=False):
        inst["keep_bool"] = kb
        inst["prof"] = profile
        ns, tc = 0.0, 0
        for xb in ids_list:
            _, pt = wrapper(xb, labels=xb, return_per_token_nll=True)
            ns += float(pt.sum().item())
            tc += int(pt.numel())
        inst["prof"] = False
        return math.exp(ns / max(tc, 1))

    @torch.no_grad()
    def gen_greedy(prompt: str, kb, max_new: int = 10) -> str:
        inst["keep_bool"] = kb
        inst["prof"] = False
        ids = tok.encode(prompt, add_special_tokens=True)
        cur = torch.tensor([ids], dtype=torch.long)
        out_ids = []
        for _ in range(max_new):
            logits, _ = wrapper(cur, labels=None, use_cache=False)
            nxt = int(logits[0, -1].argmax().item())
            out_ids.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            if nxt == tok.eos_token_id:
                break
        return tok.decode(out_ids, skip_special_tokens=True).replace("\n", "\\n")

    kb108 = make_kb(kmaps["ecrp"]["K108"])
    kb104 = make_kb(kmaps["ecrp"]["K104"])

    ppl128 = eval_math_ppl(None, profile=True)
    ppl108 = eval_math_ppl(kb108)
    ppl104 = eval_math_ppl(kb104)
    print(f"\n=== [PURE PYTORCH MATH PPL (ZERO GGUF, ZERO LLAMA.CPP)] ===")
    print(f"  K=128 (unpruned): {ppl128:.4f}")
    print(f"  K=108 (5-pillar): {ppl108:.4f} (delta={ppl108-ppl128:+.4f}, {(ppl108/ppl128-1)*100:+.2f}%)")
    print(f"  K=104 (5-pillar): {ppl104:.4f} (delta={ppl104-ppl128:+.4f}, {(ppl104/ppl128-1)*100:+.2f}%)")

    print("\n=== [PURE PYTORCH GREEDY ARITHMETIC: K=128 vs K=108 vs K=104] ===")
    for name, pr in ARITH_PROMPTS:
        g128 = gen_greedy(pr, None, 8)
        g108 = gen_greedy(pr, kb108, 8)
        g104 = gen_greedy(pr, kb104, 8)
        print(f"  {name:11s} | K128: {g128!r:20s} | K108: {g108!r:20s} | K104: {g104!r:20s}")

    print("\n=== [TOP-10 MATH EXPERTS DROPPED BY 5-PILLAR NO-MATH K108 / K104] ===")
    for tag, km in [("K108", kmaps["ecrp"]["K108"]), ("K104", kmaps["ecrp"]["K104"])]:
        dropped_top5 = []
        dropped_top10 = []
        dropped_mass_pcts = []
        for li in range(n_layers):
            keep_s = set(km[str(li)])
            mr = inst["math_reap"][li]
            ranks = np.argsort(-mr)
            tot = mr.sum() + 1e-12
            d_mass = sum(mr[e] for e in range(n_exp) if e not in keep_s) / tot * 100.0
            dropped_mass_pcts.append(d_mass)
            for rk, e in enumerate(ranks[:10]):
                if int(e) not in keep_s:
                    if rk < 5:
                        dropped_top5.append((li, rk + 1, int(e), round(mr[e] / tot * 100, 1)))
                    dropped_top10.append((li, rk + 1, int(e), round(mr[e] / tot * 100, 1)))
        print(f"  {tag}: mean_dropped_math_mass={sum(dropped_mass_pcts)/24:.2f}% (max={max(dropped_mass_pcts):.2f}%) | top5_dropped={len(dropped_top5)} | top10_dropped={len(dropped_top10)}")
        if dropped_top10:
            print("    examples (layer, math_rank, exp_id, pct_layer_mass):", dropped_top10[:12])


if __name__ == "__main__":
    main()
