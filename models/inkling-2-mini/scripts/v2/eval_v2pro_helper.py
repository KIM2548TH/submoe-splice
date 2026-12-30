#!/usr/bin/env python3
"""Nillapat E2E helper for SubMoE-Inkling v2-Pro (Arm 3-Pro & Arm 4-Pro).

Modes:
  - thai_exam: Run Thai Exam 250 across dual endpoints (exact same prompt/grader as pilot)
  - speed_probe: Measure single-GPU pp/tg tok/s & VRAM MiB
  - summarize: Aggregate PPL, speed/VRAM, Thai Exam 250, Full Exp 72 (1,255) + Unconstrained IFEval
               with exact paired McNemar p-values vs Standalone OFF, v1 Stage 4, Base, Qwen4.
"""
import argparse
import concurrent.futures
import glob
import json
import math
import os
import re
import time
import urllib.request


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return round(float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))), 6)


def chat_req(url_base: str, messages, max_tokens=1280):
    body = json.dumps({
        "model": "inkling2",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }).encode()
    req = urllib.request.Request(
        f"{url_base.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.loads(r.read().decode())


def parse_choice(text: str, n_choices: int) -> int:
    letters = "ABCDE"[:n_choices]
    m = re.findall(r"\\boxed\{([A-E])\}", text)
    if m and m[-1] in letters:
        return letters.index(m[-1])
    m = re.findall(r"(?:คำตอบ|ตอบ|Answer|answer)\s*[:：]?\s*\(?([A-E])\)?", text)
    if m and m[-1] in letters:
        return letters.index(m[-1])
    m = re.findall(r"\b([A-E])\b", text)
    if m and m[-1] in letters:
        return letters.index(m[-1])
    return -1


def cmd_speed_probe(args):
    url = f"http://127.0.0.1:{args.port}"
    res = []
    prompts = [
        ("th_tcp", "อธิบายหลักการทำงานของ TCP 3-way handshake สั้นๆ 3 ข้อเป็นภาษาไทย"),
        ("en_code", "Write a concise Python function to compute the longest increasing subsequence length in O(n log n) time."),
    ]
    for name, pr in prompts:
        t0 = time.perf_counter()
        r = chat_req(url, [{"role": "user", "content": pr}], max_tokens=256)
        dt = time.perf_counter() - t0
        ti = r.get("timings", {})
        res.append({
            "prompt": name,
            "pp_tok_s": round(float(ti.get("prompt_per_second", 0.0)), 2),
            "tg_tok_s": round(float(ti.get("predicted_per_second", 0.0)), 2),
            "wall_s": round(dt, 2),
            "vram_loaded_mib": int(args.vram_mib),
        })
    out = {
        "tag": args.tag,
        "vram_loaded_mib": int(args.vram_mib),
        "mean_pp_tok_s": round(sum(x["pp_tok_s"] for x in res) / len(res), 2),
        "mean_tg_tok_s": round(sum(x["tg_tok_s"] for x in res) / len(res), 2),
        "probes": res,
    }
    json.dump(out, open(args.out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"=== SPEED/VRAM [{args.tag}] VRAM={out['vram_loaded_mib']} MiB | pp={out['mean_pp_tok_s']} tok/s | tg={out['mean_tg_tok_s']} tok/s ===", flush=True)


def cmd_thai_exam(args):
    endpoints = [u.strip() for u in args.endpoints.split(",") if u.strip()]
    items = [json.loads(l) for l in open(args.exam_jsonl, encoding="utf-8") if l.strip()]
    letters = "ABCDE"

    def run_one(idx_it):
        idx, it = idx_it
        ep = endpoints[idx % len(endpoints)]
        ch_lines = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(it["choices"]))
        prompt = f"คำถาม:\n{it['question']}\n\nตัวเลือก:\n{ch_lines}\n\nเลือกตัวเลือกที่ถูกต้องที่สุดเพียงข้อเดียว ตอบสั้นๆ เป็นตัวอักษร A, B, C, D หรือ E ในรูปแบบ \\boxed{{X}}"
        r = chat_req(ep, [{"role": "user", "content": prompt}], max_tokens=1280)
        msg = r["choices"][0]["message"]
        ct = (msg.get("content") or "").strip()
        pred = parse_choice(ct, len(it["choices"]))
        if pred < 0:
            pred = parse_choice((msg.get("reasoning_content") or ""), len(it["choices"]))
        return {
            "idx": idx,
            "subject": it.get("subject", "other"),
            "gold": int(it["answer"]),
            "pred": pred,
            "unparsed": pred < 0,
            "correct": pred == int(it["answer"]),
            "tg_s": float(r.get("timings", {}).get("predicted_per_second", 0.0)),
        }

    t0 = time.perf_counter()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(run_one, enumerate(items)):
            rows.append(res)
    rows.sort(key=lambda x: x["idx"])
    acc = sum(1 for x in rows if x["correct"]) / max(len(rows), 1)
    by_sub = {}
    for x in rows:
        by_sub.setdefault(x["subject"], []).append(1 if x["correct"] else 0)
    sub_acc = {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_sub.items())}
    out = {
        "tag": args.tag,
        "acc_pct": round(100.0 * acc, 2),
        "correct": sum(1 for x in rows if x["correct"]),
        "unparsed": sum(1 for x in rows if x["unparsed"]),
        "total": len(rows),
        "by_subject": sub_acc,
        "seconds": round(time.perf_counter() - t0, 1),
        "mean_slot_tg_s": round(sum(x["tg_s"] for x in rows) / max(len(rows), 1), 2),
        "per_item": [1 if x["correct"] else 0 for x in rows],
    }
    json.dump(out, open(args.out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"=== THAI_EXAM_250 [{args.tag}] {out['correct']}/{out['total']} ({out['acc_pct']}%, unparsed={out['unparsed']}) in {out['seconds']}s | subs={sub_acc} ===", flush=True)


def load_full_exp72(model_dir: str, uncon_dir: str, uncon_tag: str):
    task_key = {"bfcl": "correct", "humaneval": "base_pass", "thai_agent": "correct", "gsm8k": "correct", "ifeval": "prompt_strict"}
    tasks, bools = {}, {}
    tot_c = tot_n = tot_cth = 0
    for t, gkey in task_key.items():
        fp = os.path.join(model_dir, f"{t}.jsonl")
        if not os.path.exists(fp):
            continue
        rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        n = len(rows)
        corr = sum(1 for r in rows if r.get("grade", {}).get(gkey))
        cth = sum(1 for r in rows if r.get("clean_think"))
        ctok = sum(r.get("completion_tokens") or 0 for r in rows)
        tot_c += corr
        tot_n += n
        tot_cth += cth
        bools[t] = {str(r["item_id"]): bool(r.get("grade", {}).get(gkey)) for r in rows}
        info = {
            "n": n,
            "correct": corr,
            "acc_pct": round(100.0 * corr / max(n, 1), 2),
            "clean_think_pct": round(100.0 * cth / max(n, 1), 2),
            "mean_ctok": round(ctok / max(n, 1), 1),
        }
        if t == "bfcl":
            for cat in ("simple", "multiple", "parallel", "irrelevance"):
                sub = [r for r in rows if r.get("category") == cat]
                info[f"{cat}_pct"] = round(100.0 * sum(1 for r in sub if r.get("grade", {}).get("correct")) / max(len(sub), 1), 2)
        elif t == "humaneval":
            info["plus_pass1_pct"] = round(100.0 * sum(1 for r in rows if r.get("grade", {}).get("plus_pass")) / max(n, 1), 2)
        tasks[t] = info

    uncon = None
    bools_u = {k: dict(v) for k, v in bools.items()}
    if uncon_dir and uncon_tag:
        rerun_fp = os.path.join(uncon_dir, f"{uncon_tag}_unconstrained_rerun.jsonl")
        if os.path.exists(rerun_fp) and "ifeval" in bools_u:
            for l in open(rerun_fp, encoding="utf-8"):
                if not l.strip():
                    continue
                r = json.loads(l)
                g = r.get("grade", {})
                bools_u["ifeval"][str(r["item_id"])] = bool(g.get("prompt_strict", g.get("strict_prompt", g.get("correct"))))
        sum_fp = os.path.join(uncon_dir, f"{uncon_tag}_task_b_summary.json")
        if os.path.exists(sum_fp):
            sd = json.load(open(sum_fp, encoding="utf-8"))
            u4 = sd.get("unconstrained_4096") or {}
            if "prompt_strict_pct" in u4:
                uncon = {
                    "n": u4.get("n", 541),
                    "correct": u4.get("prompt_strict_cnt"),
                    "acc_pct": u4["prompt_strict_pct"],
                    "clean_think_pct": u4.get("clean_think_pct"),
                    "macro5_official_pct": u4.get("macro5_official_pct"),
                }
        elif "ifeval" in bools_u and os.path.exists(rerun_fp):
            uc = sum(1 for v in bools_u["ifeval"].values() if v)
            uncon = {"n": len(bools_u["ifeval"]), "correct": uc, "acc_pct": round(100.0 * uc / max(len(bools_u["ifeval"]), 1), 2)}

    macro5_768 = round(sum(tasks[t]["acc_pct"] for t in task_key if t in tasks) / max(len(tasks), 1), 2)
    macro3 = round(sum(tasks[t]["acc_pct"] for t in ("bfcl", "humaneval", "thai_agent") if t in tasks) / 3.0, 2) if all(t in tasks for t in ("bfcl", "humaneval", "thai_agent")) else None
    macro5_uncon = None
    if uncon and all(t in tasks for t in ("bfcl", "humaneval", "thai_agent", "gsm8k")):
        macro5_uncon = round((tasks["bfcl"]["acc_pct"] + tasks["humaneval"]["acc_pct"] + tasks["thai_agent"]["acc_pct"] + tasks["gsm8k"]["acc_pct"] + uncon["acc_pct"]) / 5.0, 2)
    return {
        "macro5_budget768_pct": macro5_768,
        "macro5_unlimited_pct": macro5_uncon,
        "macro3_pct": macro3,
        "pooled_micro_768_pct": round(100.0 * tot_c / max(tot_n, 1), 2),
        "clean_think_all_pct": round(100.0 * tot_cth / max(tot_n, 1), 2),
        "tasks": tasks,
        "unconstrained_ifeval": uncon,
    }, bools, bools_u


def paired_mc(ba, bb):
    out = {}
    tb = tc = ta1 = tb1 = tn = 0
    for t in ("bfcl", "humaneval", "thai_agent", "gsm8k", "ifeval"):
        if t not in ba or t not in bb:
            continue
        common = sorted(set(ba[t]) & set(bb[t]))
        b = sum(1 for k in common if ba[t][k] and not bb[t][k])
        c = sum(1 for k in common if bb[t][k] and not ba[t][k])
        a1 = sum(1 for k in common if ba[t][k])
        b1 = sum(1 for k in common if bb[t][k])
        n = len(common)
        tb += b; tc += c; ta1 += a1; tb1 += b1; tn += n
        out[t] = {"n": n, "a_pct": round(100 * a1 / max(n, 1), 2), "b_pct": round(100 * b1 / max(n, 1), 2), "delta_pp": round(100 * (a1 - b1) / max(n, 1), 2), "wins": b, "losses": c, "p": mcnemar_exact(b, c)}
    out["pooled_1255"] = {"n": tn, "a_pct": round(100 * ta1 / max(tn, 1), 2), "b_pct": round(100 * tb1 / max(tn, 1), 2), "delta_pp": round(100 * (ta1 - tb1) / max(tn, 1), 2), "wins": tb, "losses": tc, "p": mcnemar_exact(tb, tc)}
    return out


def cmd_summarize(args):
    W = os.path.expanduser("~/submoe-inkling2-loop")
    E72_FULL = os.path.expanduser("~/submoe_bench/exp72_agent_eval/results/full")
    out_dir = args.arm_out_dir
    tag = args.tag

    # Parse PPL
    ppl = {}
    for arm in ("OFF", tag):
        ppl[arm] = {}
        for ds in ("th_16k", "val_th", "val_en", "val_py"):
            fp = os.path.join(out_dir, f"ppl_{arm}_{ds}.log")
            if os.path.exists(fp):
                m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", open(fp).read())
                if m:
                    ppl[arm][ds] = float(m.group(1))
    ppl["delta_pct"] = {
        ds: round(100.0 * (ppl[tag][ds] - ppl["OFF"][ds]) / ppl["OFF"][ds], 2)
        for ds in ("th_16k", "val_th", "val_en", "val_py")
        if ds in ppl.get("OFF", {}) and ds in ppl.get(tag, {})
    }

    sv = json.load(open(os.path.join(out_dir, "speed_vram.json"))) if os.path.exists(os.path.join(out_dir, "speed_vram.json")) else None
    ex = json.load(open(os.path.join(out_dir, "thai_exam_250.json"))) if os.path.exists(os.path.join(out_dir, "thai_exam_250.json")) else None
    res, b768, bu = load_full_exp72(os.path.join(out_dir, tag), os.path.join(out_dir, "unconstrained_ifeval"), tag)

    tb_dir = f"{W}/runs/task_b_unconstrained_ifeval"
    refs_spec = {
        "Standalone_Under8GB": (f"{W}/runs/exp72_p23_9070xt/SubMoE-Loop-Under8GB-S2v3", tb_dir, "SubMoE-Loop-Under8GB-S2v3"),
        "v1_Stage4_Wdeq": (f"{W}/runs/stage4_wdeq_l2l5/S4-Wdeq-Under8GB-L2L5-1.0", f"{W}/runs/stage4_wdeq_l2l5/unconstrained_ifeval", "S4-Wdeq-Under8GB-L2L5-1.0"),
        "Inkling_Base_9.14GB": (f"{E72_FULL}/Inkling-2-Mini", tb_dir, "Inkling-2-Mini-Base"),
        "Qwen4_Q4_K_S_20.92GB": (f"{E72_FULL}/Q4_K_S", tb_dir, "Q4_K_S"),
    }
    mc768, mcu, ref_brief = {}, {}, {}
    for rn, (md, ud, ut) in refs_spec.items():
        if not os.path.exists(os.path.join(md, "bfcl.jsonl")):
            continue
        rr, rb768, rbu = load_full_exp72(md, ud, ut)
        ref_brief[rn] = {"macro5_budget768_pct": rr["macro5_budget768_pct"], "macro5_unlimited_pct": rr["macro5_unlimited_pct"], "macro3_pct": rr["macro3_pct"]}
        mc768[rn] = paired_mc(b768, rb768)
        mcu[rn] = paired_mc(bu, rbu)

    final_out = {
        "tag": tag,
        "ppl_matrix": ppl,
        "speed_vram": sv,
        "thai_exam_250": {k: v for k, v in ex.items() if k != "per_item"} if ex else None,
        "exp72_1255": res,
        "references": ref_brief,
        "paired_mcnemar_budget768": mc768,
        "paired_mcnemar_unlimited": mcu,
    }
    out_p = os.path.join(out_dir, f"{tag}_full_e2e_summary.json")
    json.dump(final_out, open(out_p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"=== FULL E2E SUMMARY [{tag}] ===", flush=True)
    print(json.dumps(final_out, indent=2, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("speed_probe")
    p1.add_argument("--tag", required=True)
    p1.add_argument("--port", type=int, required=True)
    p1.add_argument("--vram-mib", type=int, required=True)
    p1.add_argument("--out-json", required=True)

    p2 = sub.add_parser("thai_exam")
    p2.add_argument("--tag", required=True)
    p2.add_argument("--endpoints", required=True)
    p2.add_argument("--exam-jsonl", required=True)
    p2.add_argument("--workers", type=int, default=16)
    p2.add_argument("--out-json", required=True)

    p3 = sub.add_parser("summarize")
    p3.add_argument("--tag", required=True)
    p3.add_argument("--arm-out-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "speed_probe":
        cmd_speed_probe(args)
    elif args.cmd == "thai_exam":
        cmd_thai_exam(args)
    elif args.cmd == "summarize":
        cmd_summarize(args)


if __name__ == "__main__":
    main()
