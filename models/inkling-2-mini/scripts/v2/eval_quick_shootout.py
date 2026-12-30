#!/usr/bin/env python3
"""Quick Stratified 220-Item E2E Shootout Helper (Exact 1-to-1 Paired vs Standalone OFF!).

Stratified 220-item suite (identical prompts, seeds, and graders as Full Exp 72 + Thai Exam 250):
  - Thai Exam 48  (12 evenly spaced per subject: ic, onet, tgat, tpat1)
  - BFCL 40       (10 per category: simple, multiple, parallel, irrelevance)
  - HumanEval 32  (evenly spaced from 164, incl. HumanEval+)
  - GSM8K 32      (evenly spaced from 200)
  - IFEval 48     (evenly spaced from 541)
  - Thai Agent 20 (5 per subtype: math, tool, instruction, logic)

Subcommands:
  - speed_probe : Measure single-GPU pp/tg tok/s & VRAM MiB
  - run_arm     : Run Thai Exam 48 + 172 stratified Exp 72 items with resume caching
  - thai_only   : Run Thai Exam 48 only (for exact paired Standalone OFF baseline!)
  - compare_all : Print & save full paired leaderboard vs Standalone OFF, Base 9.14GB, Arm 3-KL-Budget
"""
import argparse
import concurrent.futures
import glob
import json
import os
import re
import sys
import time
import urllib.request

E72_SCRIPTS = os.path.expanduser("~/submoe_bench/exp72_agent_eval/scripts")
sys.path.insert(0, E72_SCRIPTS)
import run_eval as re72


def select_quick_tasks():
    full_tasks, hep_map = re72.load_tasks("full")
    by_cat = {}
    for x in full_tasks["bfcl"]:
        by_cat.setdefault(x["category"], []).append(x)
    bfcl_sel = []
    for cat in ("simple", "multiple", "parallel", "irrelevance"):
        bfcl_sel.extend(re72.evenly_spaced(by_cat[cat], 10))

    by_st = {}
    for x in full_tasks["thai_agent"]:
        by_st.setdefault(x["subtype"], []).append(x)
    thai_sel = []
    for st in ("math", "tool", "instruction", "logic"):
        thai_sel.extend(re72.evenly_spaced(by_st[st], 5))

    sel = {
        "bfcl": bfcl_sel,
        "humaneval": re72.evenly_spaced(full_tasks["humaneval"], 32),
        "thai_agent": thai_sel,
        "gsm8k": re72.evenly_spaced(full_tasks["gsm8k"], 32),
        "ifeval": re72.evenly_spaced(full_tasks["ifeval"], 48),
    }
    return sel, hep_map


def select_quick_thai_exam(exam_jsonl: str):
    items = [json.loads(l) for l in open(exam_jsonl, encoding="utf-8") if l.strip()]
    by_sub = {}
    for idx, it in enumerate(items):
        by_sub.setdefault(it.get("subject", "other"), []).append((idx, it))
    picked = []
    for sub in sorted(by_sub.keys()):
        picked.extend(re72.evenly_spaced(by_sub[sub], 12))
    picked.sort(key=lambda x: x[0])
    return picked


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


def run_thai_exam_48(tag: str, endpoints: list, exam_jsonl: str, out_json: str, workers: int = 16):
    if os.path.exists(out_json):
        old = json.load(open(out_json, encoding="utf-8"))
        if old.get("total") == 48:
            print(f"  [CACHE HIT] Thai Exam 48 [{tag}]: {old['correct']}/48 ({old['acc_pct']}%)", flush=True)
            return old
    picked = select_quick_thai_exam(exam_jsonl)
    letters = "ABCDE"

    def run_one(pos_pair):
        pos, (orig_idx, it) = pos_pair
        ep = endpoints[pos % len(endpoints)]
        ch_lines = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(it["choices"]))
        prompt = f"คำถาม:\n{it['question']}\n\nตัวเลือก:\n{ch_lines}\n\nเลือกตัวเลือกที่ถูกต้องที่สุดเพียงข้อเดียว ตอบสั้นๆ เป็นตัวอักษร A, B, C, D หรือ E ในรูปแบบ \\boxed{{X}}"
        r = chat_req(ep, [{"role": "user", "content": prompt}], max_tokens=1280)
        msg = r["choices"][0]["message"]
        ct = (msg.get("content") or "").strip()
        pred = parse_choice(ct, len(it["choices"]))
        if pred < 0:
            pred = parse_choice((msg.get("reasoning_content") or ""), len(it["choices"]))
        return {
            "orig_idx": orig_idx,
            "subject": it.get("subject", "other"),
            "gold": int(it["answer"]),
            "pred": pred,
            "correct": pred == int(it["answer"]),
            "tg_s": float(r.get("timings", {}).get("predicted_per_second", 0.0)),
        }

    t0 = time.perf_counter()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(run_one, enumerate(picked)):
            rows.append(res)
    rows.sort(key=lambda x: x["orig_idx"])
    corr = sum(1 for x in rows if x["correct"])
    out = {
        "tag": tag,
        "correct": corr,
        "total": len(rows),
        "acc_pct": round(100.0 * corr / max(len(rows), 1), 2),
        "seconds": round(time.perf_counter() - t0, 1),
        "per_item": {str(x["orig_idx"]): bool(x["correct"]) for x in rows},
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(out, open(out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"  [THAI_EXAM_48] {tag}: {corr}/{len(rows)} ({out['acc_pct']}%) in {out['seconds']}s", flush=True)
    return out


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
        })
    out = {
        "tag": args.tag,
        "vram_loaded_mib": int(args.vram_mib),
        "mean_pp_tok_s": round(sum(x["pp_tok_s"] for x in res) / len(res), 2),
        "mean_tg_tok_s": round(sum(x["tg_tok_s"] for x in res) / len(res), 2),
        "probes": res,
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    json.dump(out, open(args.out_json, "w", encoding="utf-8"), indent=2)
    print(f"  [SPEED/VRAM] {args.tag}: VRAM={out['vram_loaded_mib']} MiB | pp={out['mean_pp_tok_s']} | tg={out['mean_tg_tok_s']} tok/s", flush=True)


def cmd_run_arm(args):
    endpoints = [u.strip() for u in args.endpoints.split(",") if u.strip()]
    arm_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(arm_dir, exist_ok=True)

    run_thai_exam_48(args.tag, endpoints, args.exam_jsonl, os.path.join(arm_dir, "thai_exam_48.json"), workers=args.concurrency)
    sel, hep_map = select_quick_tasks()
    for tname in ("bfcl", "humaneval", "thai_agent", "gsm8k", "ifeval"):
        t0 = time.perf_counter()
        out_p = os.path.join(arm_dir, f"{tname}.jsonl")
        re72.run_task(
            tname, sel[tname], out_p, endpoints, args.concurrency,
            hep_map, max_tokens_override=None, reasoning_budget=768, dump_samples=0,
        )
        print(f"  [TASK DONE] {args.tag} / {tname} ({len(sel[tname])} items) in {time.perf_counter()-t0:.1f}s", flush=True)


def cmd_thai_only(args):
    endpoints = [u.strip() for u in args.endpoints.split(",") if u.strip()]
    arm_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(arm_dir, exist_ok=True)
    run_thai_exam_48(args.tag, endpoints, args.exam_jsonl, os.path.join(arm_dir, "thai_exam_48.json"), workers=args.concurrency)


def score_exp72_subset(model_dir: str, sel_ids: dict):
    gkey = {"bfcl": "correct", "humaneval": "base_pass", "thai_agent": "correct", "gsm8k": "correct", "ifeval": "prompt_strict"}
    out = {}
    for t, ids in sel_ids.items():
        fp = os.path.join(model_dir, f"{t}.jsonl")
        if not os.path.exists(fp):
            continue
        by_id = {}
        for l in open(fp, encoding="utf-8"):
            if not l.strip(): continue
            r = json.loads(l)
            by_id[str(r["item_id"])] = r
        matched = [by_id[i] for i in ids if i in by_id]
        if not matched:
            continue
        c = sum(1 for r in matched if r.get("grade", {}).get(gkey[t]))
        ctok = sum(r.get("completion_tokens") or 0 for r in matched) / len(matched)
        info = {"n": len(matched), "c": c, "acc": round(100.0 * c / len(matched), 2), "ctok": round(ctok, 1)}
        if t == "humaneval":
            cp = sum(1 for r in matched if r.get("grade", {}).get("plus_pass"))
            info["plus_acc"] = round(100.0 * cp / len(matched), 2)
        out[t] = info
    if all(t in out for t in gkey):
        out["macro5"] = round(sum(out[t]["acc"] for t in gkey) / 5.0, 2)
    return out


def cmd_compare_all(args):
    W = os.path.expanduser("~/submoe-inkling2-loop")
    E72_FULL = os.path.expanduser("~/submoe_bench/exp72_agent_eval/results/full")
    sel, _ = select_quick_tasks()
    sel_ids = {t: [str(re72.build_payload(t, x, None, 768)[0]) for x in items] for t, items in sel.items()}
    picked_th = select_quick_thai_exam(args.exam_jsonl)
    th_idxs = [idx for idx, _ in picked_th]

    # Parse PPL files
    ppl_map = {}
    for fp in sorted(glob.glob(os.path.join(args.out_dir, "ppl_*.log"))):
        bn = os.path.basename(fp)[4:-4]  # <arm>_<ds>
        for ds in ("th_16k", "val_th", "val_en", "val_py"):
            if bn.endswith("_" + ds):
                arm = bn[: -(len(ds) + 1)]
                m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", open(fp).read())
                if m:
                    ppl_map.setdefault(arm, {})[ds] = float(m.group(1))

    rows = []
    # Reference baselines (exact same 172 Exp 72 item_ids!)
    refs = [
        ("REF:Standalone-OFF-7.98GB", f"{W}/runs/exp72_p23_9070xt/SubMoE-Loop-Under8GB-S2v3",
         os.path.join(args.out_dir, "Standalone-OFF-7.98GB", "thai_exam_48.json"), None),
        ("REF:Inkling-Base-9.14GB", f"{E72_FULL}/Inkling-2-Mini", None, None),
        ("REF:V2KL-Arm3-7.98GB+Eng", f"{W}/v2_pro_eval/results/arm3_kl_sparse/V2KL-Arm3-DropIn-2GB",
         None, f"{W}/v2_pro_eval/results/arm3_kl_sparse/thai_exam_250.json"),
    ]
    for label, mdir, th48_p, th250_p in refs:
        sc = score_exp72_subset(mdir, sel_ids)
        th_acc = None
        if th48_p and os.path.exists(th48_p):
            th_acc = json.load(open(th48_p))["acc_pct"]
        elif th250_p and os.path.exists(th250_p):
            pi = json.load(open(th250_p)).get("per_item", [])
            if len(pi) == 250:
                th_acc = round(100.0 * sum(pi[i] for i in th_idxs) / len(th_idxs), 2)
        rows.append({"arm": label, "vram": None, "tg_s": None, "ppl": {}, "thai48": th_acc, "exp72": sc})

    # Candidate arms
    arm_order = [
        "Q2XL-K108-OFF", "Q2XL-K108-ON",
        "Q2XL-K112-OFF", "Q2XL-K112-ON",
        "Q2XL-K104-OFF", "Q2XL-K104-ON",
        "S2v3-K104-ON",
    ]
    discovered = [
        d for d in sorted(os.listdir(args.out_dir))
        if os.path.isdir(os.path.join(args.out_dir, d))
        and d != "Standalone-OFF-7.98GB"
        and d not in arm_order
    ]
    for arm in arm_order + discovered:
        adir = os.path.join(args.out_dir, arm)
        if not os.path.isdir(adir):
            continue
        sc = score_exp72_subset(adir, sel_ids)
        th_p = os.path.join(adir, "thai_exam_48.json")
        th_acc = json.load(open(th_p))["acc_pct"] if os.path.exists(th_p) else None
        sv_p = os.path.join(args.out_dir, f"speed_{arm}.json")
        sv = json.load(open(sv_p)) if os.path.exists(sv_p) else {}
        rows.append({
            "arm": arm,
            "vram": sv.get("vram_loaded_mib"),
            "tg_s": sv.get("mean_tg_tok_s"),
            "ppl": ppl_map.get(arm, {}),
            "thai48": th_acc,
            "exp72": sc,
        })

    print("\n=== QUICK STRATIFIED 220-ITEM SHOOTOUT (EXACT PAIRED vs STANDALONE OFF!) ===", flush=True)
    hdr = f"{'Arm':26s} | {'VRAM':6s} | {'tok/s':5s} | {'th16k':6s} | {'ThEx48':6s} | {'BFCL40':6s} | {'HE32':6s} | {'GSM32':6s} | {'ThAg20':6s} | {'IF48':6s} | {'Macro5':6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in rows:
        e = r["exp72"]
        fmt = lambda x: f"{x:6.2f}" if isinstance(x, (int, float)) else "    - "
        vr = f"{r['vram']:5d}M" if r["vram"] else "    - "
        tg = f"{r['tg_s']:5.1f}" if r["tg_s"] else "   - "
        p_th = r["ppl"].get("th_16k")
        print(
            f"{r['arm']:26s} | {vr} | {tg} | {fmt(p_th)} | {fmt(r['thai48'])} | "
            f"{fmt(e.get('bfcl',{}).get('acc'))} | {fmt(e.get('humaneval',{}).get('acc'))} | "
            f"{fmt(e.get('gsm8k',{}).get('acc'))} | {fmt(e.get('thai_agent',{}).get('acc'))} | "
            f"{fmt(e.get('ifeval',{}).get('acc'))} | {fmt(e.get('macro5'))}",
            flush=True,
        )

    out_p = os.path.join(args.out_dir, "quick_shootout_summary.json")
    json.dump({"ppl_all": ppl_map, "rows": rows}, open(out_p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Saved {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("speed_probe")
    p0.add_argument("--tag", required=True)
    p0.add_argument("--port", type=int, required=True)
    p0.add_argument("--vram-mib", type=int, required=True)
    p0.add_argument("--out-json", required=True)

    p1 = sub.add_parser("run_arm")
    p1.add_argument("--tag", required=True)
    p1.add_argument("--endpoints", required=True)
    p1.add_argument("--exam-jsonl", required=True)
    p1.add_argument("--out-dir", required=True)
    p1.add_argument("--concurrency", type=int, default=16)

    p2 = sub.add_parser("thai_only")
    p2.add_argument("--tag", required=True)
    p2.add_argument("--endpoints", required=True)
    p2.add_argument("--exam-jsonl", required=True)
    p2.add_argument("--out-dir", required=True)
    p2.add_argument("--concurrency", type=int, default=16)

    p3 = sub.add_parser("compare_all")
    p3.add_argument("--out-dir", required=True)
    p3.add_argument("--exam-jsonl", required=True)

    args = ap.parse_args()
    if args.cmd == "speed_probe":
        cmd_speed_probe(args)
    elif args.cmd == "run_arm":
        cmd_run_arm(args)
    elif args.cmd == "thai_only":
        cmd_thai_only(args)
    elif args.cmd == "compare_all":
        cmd_compare_all(args)


if __name__ == "__main__":
    main()
