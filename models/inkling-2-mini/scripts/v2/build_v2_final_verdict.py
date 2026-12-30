#!/usr/bin/env python3
"""Consolidates Phase 1, 2, 3, and 4 results into V2_FINAL_AUTO_VERDICT.json."""
import datetime
import json
import os

V2 = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval")
RES = os.path.join(V2, "results")


def load_if(path):
    if path and os.path.exists(path):
        try:
            return json.load(open(path, encoding="utf-8"))
        except Exception as e:
            return {"error": str(e), "path": path}
    return None


def strip_per_item(d):
    if isinstance(d, dict):
        return {k: v for k, v in d.items() if k != "per_item"}
    return d


def main():
    p4b_sel = load_if(os.path.join(RES, "phase4_pruned_champion/selection.json"))
    p4b_full = None
    if p4b_sel and p4b_sel.get("run") and p4b_sel.get("tag"):
        p4b_full = load_if(os.path.join(RES, "phase4_pruned_champion", f"{p4b_sel['tag']}_full_e2e_summary.json"))

    verdict = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "phase1_sparse_gate": {
            "ppl_sweep": load_if(os.path.join(RES, "phase1_sparse_gate/phase1_ppl_sweep.json")),
            "shootout_220": load_if(os.path.join(RES, "phase1_sparse_gate/quick_shootout_summary.json")),
        },
        "phase2_ablation_progression": {
            "zero_bias_bug_5pillar": load_if(os.path.join(RES, "phase2_ecrp_lora_mora/phase2_summary.json")),
            "real_bias_5pillar_nomath": load_if(os.path.join(RES, "phase2_ecrp_realbias/phase2_summary.json")),
            "real_bias_6pillar_oneshot": load_if(os.path.join(RES, "phase2_ecrp_6pillar/phase2_summary.json")),
            "real_bias_6pillar_iter_mora": load_if(os.path.join(RES, "phase2_iter_mora/phase2_iter_mora_summary.json")),
        },
        "phase3_220_shootouts": {
            "ablation_5pillar_nomath": load_if(os.path.join(RES, "phase3_v2_shootout_5pillar_nomath_ablation/quick_shootout_summary.json")),
            "oneshot_6pillar": load_if(os.path.join(RES, "phase3_v2_shootout/quick_shootout_summary.json")),
            "itermora_6pillar": load_if(os.path.join(RES, "phase3_itermora_shootout/quick_shootout_summary.json")),
        },
        "phase4a_flagship_full_1505": load_if(
            os.path.join(RES, "phase4_flagship_tau025/V2-Flagship-KL-Tau025_full_e2e_summary.json")
        ),
        "phase4b_pruned_selection": p4b_sel,
        "phase4b_pruned_full_1505": p4b_full,
        "paper_gap_fillers": {
            "qwen4_q4ks_thai_exam_250": strip_per_item(load_if(os.path.join(RES, "qwen4_thai_exam_250.json"))),
            "multilingual_leakage_ppl": load_if(os.path.join(RES, "multilingual_leakage_ppl.json")),
        },
    }

    out_p = os.path.join(RES, "V2_FINAL_AUTO_VERDICT.json")
    json.dump(verdict, open(out_p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"=== SAVED MASTER VERDICT: {out_p} ===", flush=True)

    # Crisp executive printout for logs
    for label, obj in [
        ("PHASE 4A FLAGSHIP (V2-Flagship-KL-Tau025, 7.98GB)", verdict["phase4a_flagship_full_1505"]),
        ("PHASE 4B PRUNED CHAMPION", verdict["phase4b_pruned_full_1505"]),
    ]:
        print(f"\n--- {label} ---", flush=True)
        if not obj:
            print("  (not run / skipped)", flush=True)
            continue
        e72 = obj.get("exp72_1255") or {}
        tex = obj.get("thai_exam_250") or {}
        sv = obj.get("speed_vram") or {}
        print(
            f"  ThaiExam250={tex.get('acc_pct')}% ({tex.get('correct')}/{tex.get('n')}) | "
            f"Macro5(768)={e72.get('macro5_budget768_pct')}% | "
            f"Macro5(Unlim)={e72.get('macro5_unlimited_pct')}% | "
            f"VRAM={sv.get('vram_loaded_mib')} MiB | tg={sv.get('mean_tg_tok_s')} tok/s",
            flush=True,
        )
        tks = e72.get("tasks") or {}
        print(
            "  Tasks: " + " | ".join(f"{k}={v.get('acc_pct')}%" for k, v in tks.items()),
            flush=True,
        )
        uif = e72.get("unconstrained_ifeval") or {}
        if uif:
            print(f"  Unconstrained IFEval 4096: {uif.get('acc_pct')}%", flush=True)
        mc = (obj.get("paired_mcnemar_budget768") or {}).get("Standalone_Under8GB", {}).get("pooled_1255")
        mcu = (obj.get("paired_mcnemar_unlimited") or {}).get("Standalone_Under8GB", {}).get("pooled_1255")
        if mc:
            print(f"  Paired McNemar vs Standalone OFF (768): delta={mc['delta_pp']:+.2f}pp (w/l={mc['wins']}/{mc['losses']}, p={mc['p']:.4g})", flush=True)
        if mcu:
            print(f"  Paired McNemar vs Standalone OFF (Unl): delta={mcu['delta_pp']:+.2f}pp (w/l={mcu['wins']}/{mcu['losses']}, p={mcu['p']:.4g})", flush=True)

    q4 = verdict["paper_gap_fillers"]["qwen4_q4ks_thai_exam_250"]
    if q4:
        print(f"\n--- QWEN4 Q4_K_S (20.92GB) THAI EXAM 250 ---\n  {q4.get('acc_pct')}% ({q4.get('correct')}/{q4.get('n')}) by_subject={q4.get('by_subject')}", flush=True)
    ml = verdict["paper_gap_fillers"]["multilingual_leakage_ppl"]
    if ml:
        print("\n--- MULTILINGUAL LEAKAGE PPL (ZH / JA / EU) ---", flush=True)
        print(json.dumps(ml, indent=2), flush=True)


if __name__ == "__main__":
    main()
