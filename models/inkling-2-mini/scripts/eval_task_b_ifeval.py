#!/usr/bin/env python3
"""Task B: Fair Unconstrained IFEval (--reasoning-budget -1, max_tokens=4096) Transparency Check.

Re-runs ONLY truncated IFEval items (clean_think == False under budget=768) PLUS 5 evenly-spaced
clean_think == True determinism control items using the EXACT same Exp 72 dataset, deterministic
sampling (temperature=0.0, top_p=1.0, seed=42), and official graders.grade_ifeval_item().
Reads existing Exp 72 JSONL strictly READ-ONLY; writes outputs strictly under --out-dir.
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.request

E72_DIR = os.path.expanduser("~/submoe_bench/exp72_agent_eval")
sys.path.insert(0, os.path.join(E72_DIR, "scripts"))
import graders  # noqa: E402


def load_jsonl(path: str):
    return [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]


def chat_completion(base_url: str, payload: dict, timeout: int = 300, retries: int = 2) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(retries + 1):
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                obj["_latency_s"] = round(time.monotonic() - t0, 3)
                return obj
        except Exception as e:
            last_err = repr(e)
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    return {"_error": last_err, "_latency_s": 0.0}


def compute_ifeval_metrics(rows_list):
    n = len(rows_list)
    ps = sum(1 for r in rows_list if r.get("grade", {}).get("prompt_strict"))
    pl = sum(1 for r in rows_list if r.get("grade", {}).get("prompt_loose"))
    ic = sum(r.get("grade", {}).get("inst_strict_pass", 0) for r in rows_list)
    it = sum(r.get("grade", {}).get("inst_strict_total", 0) for r in rows_list)
    ct = sum(1 for r in rows_list if r.get("clean_think"))
    ctok = sum(r.get("completion_tokens") or 0 for r in rows_list)
    return {
        "n": n,
        "prompt_strict_pct": round(100.0 * ps / max(n, 1), 2),
        "prompt_strict_cnt": ps,
        "prompt_loose_pct": round(100.0 * pl / max(n, 1), 2),
        "prompt_loose_cnt": pl,
        "inst_strict_pct": round(100.0 * ic / max(it, 1), 2),
        "clean_think_pct": round(100.0 * ct / max(n, 1), 2),
        "clean_think_cnt": ct,
        "mean_ctok": round(ctok / max(n, 1), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--orig-ifeval-jsonl", required=True)
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--other-4-tasks-sum", type=float, required=True, help="Sum of BFCL+HE+GSM8K+ThaiAgent pcts for exact 5-task macro")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    eps = [x.strip() for x in args.endpoints.split(",") if x.strip()]

    # Load canonical IFEval 541 items & original budget=768 rows (READ-ONLY!)
    ife_items = {str(it["key"]): it for it in load_jsonl(os.path.join(E72_DIR, "data", "ifeval_541.jsonl"))}
    orig_rows = load_jsonl(args.orig_ifeval_jsonl)
    assert len(orig_rows) == 541, f"Expected 541 orig rows, got {len(orig_rows)}"

    trunc_rows = [r for r in orig_rows if not r.get("clean_think")]
    clean_rows = [r for r in orig_rows if r.get("clean_think")]
    # Pick 5 evenly-spaced clean_think==True items for greedy determinism verification
    ctrl_idxs = [round(i * (len(clean_rows) - 1) / 4) for i in range(5)]
    ctrl_rows = [clean_rows[i] for i in ctrl_idxs]

    run_targets = [(r["item_id"], "truncated", r) for r in trunc_rows] + [(r["item_id"], "determinism_ctrl", r) for r in ctrl_rows]
    print(
        f"[{args.model_tag}] orig=541 | truncated={len(trunc_rows)} | determinism_ctrl={len(ctrl_rows)} "
        f"| total_to_run={len(run_targets)} | max_tokens={args.max_tokens} | concurrency={args.concurrency}",
        flush=True,
    )

    out_jsonl = os.path.join(args.out_dir, f"{args.model_tag}_unconstrained_rerun.jsonl")
    cached = {}
    if os.path.exists(out_jsonl):
        for r in load_jsonl(out_jsonl):
            cached[r["item_id"]] = r

    todo = [(i, iid, kind, orig_r) for i, (iid, kind, orig_r) in enumerate(run_targets) if iid not in cached]
    print(f"[{args.model_tag}] cached={len(cached)} todo={len(todo)}", flush=True)

    def worker(job):
        idx, iid, kind, orig_r = job
        it = ife_items[iid]
        payload = {
            "model": "eval-model",
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "stream": False,
            "messages": [{"role": "user", "content": it["prompt"]}],
            "max_tokens": args.max_tokens,
        }
        resp = chat_completion(eps[idx % len(eps)], payload)
        if "_error" in resp:
            return {
                "item_id": iid,
                "rerun_kind": kind,
                "error": resp["_error"],
                "finish_reason": "error",
                "completion_tokens": 0,
                "clean_think": False,
                "final_content": "",
                "grade": {"prompt_strict": False, "prompt_loose": False, "inst_strict_pass": 0, "inst_strict_total": len(it.get("instruction_id_list", [])), "correct": False},
            }
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        finish_reason = choice.get("finish_reason") or ""
        usage = resp.get("usage") or {}
        raw_content = msg.get("content") or ""
        raw_reasoning = msg.get("reasoning_content") or ""
        final_content, merged_reasoning, unclosed = graders.split_reasoning(raw_content, raw_reasoning)
        clean_think = graders.compute_clean_think(final_content, [], finish_reason, unclosed)
        grade = graders.grade_ifeval_item(it, final_content)
        return {
            "item_id": iid,
            "task": "ifeval",
            "rerun_kind": kind,
            "finish_reason": finish_reason,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "latency_s": resp.get("_latency_s", 0.0),
            "reasoning_len": len(merged_reasoning),
            "unclosed_think": unclosed,
            "clean_think": clean_think,
            "final_content": final_content,
            "grade": grade,
        }

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for done_i, rec in enumerate(ex.map(worker, todo), 1):
            cached[rec["item_id"]] = rec
            with open(out_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if done_i % 10 == 0 or done_i == len(todo):
                print(f"  [{args.model_tag}] {done_i}/{len(todo)} done ({time.monotonic()-t0:.1f}s)", flush=True)

    # Verify 5/5 determinism control items
    ctrl_exact_content = 0
    ctrl_exact_grade = 0
    ctrl_details = []
    for orig_r in ctrl_rows:
        iid = orig_r["item_id"]
        new_r = cached[iid]
        c_eq = (orig_r.get("final_content") or "").strip() == (new_r.get("final_content") or "").strip()
        g_eq = bool(orig_r.get("grade", {}).get("prompt_strict")) == bool(new_r.get("grade", {}).get("prompt_strict"))
        ctrl_exact_content += int(c_eq)
        ctrl_exact_grade += int(g_eq)
        ctrl_details.append({
            "item_id": iid,
            "content_exact": c_eq,
            "grade_exact": g_eq,
            "orig_ctok": orig_r.get("completion_tokens"),
            "new_ctok": new_r.get("completion_tokens"),
            "orig_strict": bool(orig_r.get("grade", {}).get("prompt_strict")),
            "new_strict": bool(new_r.get("grade", {}).get("prompt_strict")),
        })

    # Recompute fair unconstrained 541-item metrics by replacing ONLY the truncated items!
    trunc_ids = {r["item_id"] for r in trunc_rows}
    merged_rows = [cached[r["item_id"]] if r["item_id"] in trunc_ids else r for r in orig_rows]

    orig_m = compute_ifeval_metrics(orig_rows)
    uncon_m = compute_ifeval_metrics(merged_rows)
    trunc_orig_pass = sum(1 for r in trunc_rows if r.get("grade", {}).get("prompt_strict"))
    trunc_new_pass = sum(1 for r in trunc_rows if cached[r["item_id"]].get("grade", {}).get("prompt_strict"))
    trunc_new_clean = sum(1 for r in trunc_rows if cached[r["item_id"]].get("clean_think"))

    macro5_768 = round((args.other_4_tasks_sum + orig_m["prompt_strict_pct"]) / 5.0, 2)
    macro5_uncon = round((args.other_4_tasks_sum + uncon_m["prompt_strict_pct"]) / 5.0, 2)

    summary = {
        "model_tag": args.model_tag,
        "truncated_count": len(trunc_rows),
        "truncated_orig_strict_pass": trunc_orig_pass,
        "truncated_unconstrained_strict_pass": trunc_new_pass,
        "truncated_unconstrained_clean_think": trunc_new_clean,
        "determinism_ctrl_5": {
            "content_exact": f"{ctrl_exact_content}/5",
            "grade_exact": f"{ctrl_exact_grade}/5",
            "details": ctrl_details,
        },
        "budget_768": {**orig_m, "macro5_official_pct": macro5_768},
        "unconstrained_4096": {**uncon_m, "macro5_official_pct": macro5_uncon},
        "delta_pp": {
            "prompt_strict": round(uncon_m["prompt_strict_pct"] - orig_m["prompt_strict_pct"], 2),
            "prompt_loose": round(uncon_m["prompt_loose_pct"] - orig_m["prompt_loose_pct"], 2),
            "inst_strict": round(uncon_m["inst_strict_pct"] - orig_m["inst_strict_pct"], 2),
            "macro5": round(macro5_uncon - macro5_768, 2),
        },
    }
    sum_p = os.path.join(args.out_dir, f"{args.model_tag}_task_b_summary.json")
    json.dump(summary, open(sum_p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"SUMMARY [{args.model_tag}]:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
