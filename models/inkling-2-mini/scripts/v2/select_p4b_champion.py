#!/usr/bin/env python3
"""Automatic Phase 4B Pruned Champion Selector (Option A: Full Pool incl. One-Shot 6-Pillar K108 + IterMoRA K108/K104)
with >=90.0% Macro5 Gate AND live mandatory binary bias sanity assertion (std > 0.01 across all 24 layers!).
"""
import json
import math
import os
import struct
import sys

V2 = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval")
SCRIPTS = os.path.expanduser("~/submoe-inkling2-loop/scripts")
sys.path.insert(0, V2)
sys.path.insert(0, SCRIPTS)
from splice_submoe_loop_gguf import parse_gguf_full

OUT_DIR = os.path.join(V2, "results/phase4_pruned_champion")
os.makedirs(OUT_DIR, exist_ok=True)


def load_summary_map(sum_path: str) -> dict:
    if not os.path.exists(sum_path):
        return {}
    data = json.load(open(sum_path, encoding="utf-8"))
    rows = data if isinstance(data, list) else (data.get("rows") or data.get("arms") or next((v for v in data.values() if isinstance(v, list)), []))
    out = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        arm = r.get("arm") or r.get("tag")
        m5 = (r.get("exp72") or {}).get("macro5") if isinstance(r.get("exp72"), dict) else r.get("macro5")
        if arm and m5 is not None:
            out[arm] = {"macro5": float(m5), "row": r}
    return out


def extract_macro5_fallback(arm_dir: str):
    if not (os.path.isdir(arm_dir) and os.path.exists(os.path.join(arm_dir, "ifeval.jsonl"))):
        return None
    import eval_quick_shootout as eqs
    sel, _ = eqs.select_quick_tasks()
    sel_ids = {t: [str(x["id"]) for x in items] for t, items in sel.items()}
    sc = eqs.score_exp72_subset(arm_dir, sel_ids)
    return float(sc["macro5"]) if sc.get("macro5") is not None else None


def verify_gguf_biases(gguf_path: str, expected_k: int) -> dict:
    info = parse_gguf_full(gguf_path)
    stds = []
    with open(gguf_path, "rb") as f:
        for li in range(24):
            t = info["tensors"][f"blk.{li}.exp_probs_b.bias"]
            assert t["ty"] == 0 and tuple(t["ne"]) == (expected_k,), f"Shape/type mismatch L{li}: {t}"
            f.seek(info["data_start"] + t["off"])
            vals = struct.unpack(f"<{expected_k}f", f.read(expected_k * 4))
            mu = sum(vals) / expected_k
            st = math.sqrt(sum((v - mu) ** 2 for v in vals) / expected_k)
            assert st > 0.01, f"SANITY FAIL on {os.path.basename(gguf_path)} L{li}: std={st:.6f} <= 0.01!"
            stds.append(st)
    return {"min_std": round(min(stds), 4), "max_std": round(max(stds), 4), "layers_verified": 24}


def main():
    iter_map = load_summary_map(os.path.join(V2, "results/phase3_itermora_shootout/quick_shootout_summary.json"))
    oneshot_map = load_summary_map(os.path.join(V2, "results/phase3_v2_shootout/quick_shootout_summary.json"))

    pool_spec = [
        {
            "key": "OneShot6P-K108",
            "arm": "v2-Q2XL-S2Attn-K108-ON",
            "tag": "V2-OneShot6P-K108-Tau025",
            "k": 108,
            "gguf": os.path.join(V2, "pruned_models_v2/v2-Q2XL-S2Attn-K108.gguf"),
            "src_map": oneshot_map,
            "arm_dir": os.path.join(V2, "results/phase3_v2_shootout/v2-Q2XL-S2Attn-K108-ON"),
        },
        {
            "key": "IterMoRA-K108",
            "arm": "v2-IterMoRA-Q2XL-K108-ON",
            "tag": "V2-IterMoRA-K108-Tau025",
            "k": 108,
            "gguf": os.path.join(V2, "pruned_models_v2_itermora/v2-IterMoRA-Q2XL-S2Attn-K108.gguf"),
            "src_map": iter_map,
            "arm_dir": os.path.join(V2, "results/phase3_itermora_shootout/v2-IterMoRA-Q2XL-K108-ON"),
        },
        {
            "key": "IterMoRA-K104",
            "arm": "v2-IterMoRA-Q2XL-K104-ON",
            "tag": "V2-IterMoRA-K104-Tau025",
            "k": 104,
            "gguf": os.path.join(V2, "pruned_models_v2_itermora/v2-IterMoRA-Q2XL-S2Attn-K104.gguf"),
            "src_map": iter_map,
            "arm_dir": os.path.join(V2, "results/phase3_itermora_shootout/v2-IterMoRA-Q2XL-K104-ON"),
        },
    ]

    evaluated = []
    for item in pool_spec:
        m5 = item["src_map"][item["arm"]]["macro5"] if item["arm"] in item["src_map"] else extract_macro5_fallback(item["arm_dir"])
        exists = os.path.exists(item["gguf"])
        evaluated.append({
            "key": item["key"],
            "arm": item["arm"],
            "tag": item["tag"],
            "k": item["k"],
            "gguf": item["gguf"],
            "gguf_exists": exists,
            "size_gb": round(os.path.getsize(item["gguf"]) / 1e9, 4) if exists else None,
            "macro5_220": m5,
        })

    valid = [c for c in evaluated if c["macro5_220"] is not None and c["gguf_exists"]]
    chosen = None
    reason = ""
    if valid:
        best_overall = max(valid, key=lambda c: c["macro5_220"])
        # Prefer smaller K=104 ONLY if within <= 0.50 pp of the highest-scoring K=108 candidate!
        k104s = [c for c in valid if c["k"] == 104]
        if k104s and best_overall["k"] == 108 and k104s[0]["macro5_220"] >= best_overall["macro5_220"] - 0.50:
            chosen = k104s[0]
            reason = f"{chosen['key']} ({chosen['macro5_220']:.2f}%, {chosen['size_gb']}GB) within 0.50 pp of {best_overall['key']} ({best_overall['macro5_220']:.2f}%)"
        else:
            chosen = best_overall
            reason = f"Highest Macro5 in pruned pool: {chosen['key']} ({chosen['macro5_220']:.2f}%, {chosen['size_gb']}GB)"
    else:
        reason = "No valid completed pruned candidates found"

    passed = (chosen is not None) and (chosen["macro5_220"] >= 90.0)
    bias_check = None
    if passed:
        bias_check = verify_gguf_biases(chosen["gguf"], chosen["k"])

    sel_obj = {
        "run": bool(passed),
        "gate_threshold_pct": 90.0,
        "chosen_key": chosen["key"] if chosen else None,
        "chosen_k": chosen["k"] if chosen else None,
        "tag": chosen["tag"] if chosen else "NONE",
        "gguf": chosen["gguf"] if chosen else "",
        "size_gb": chosen["size_gb"] if chosen else None,
        "macro5_220": chosen["macro5_220"] if chosen else None,
        "bias_binary_check": bias_check,
        "candidates": evaluated,
        "reason": reason if passed else f"SKIPPED: < 90.0% gate ({reason})",
    }
    out_p = os.path.join(OUT_DIR, "selection.json")
    json.dump(sel_obj, open(out_p, "w", encoding="utf-8"), indent=2)
    print(json.dumps(sel_obj, indent=2), flush=True)


if __name__ == "__main__":
    main()
