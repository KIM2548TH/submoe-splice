#!/usr/bin/env python3
"""Track 2 (FREE 2x RX 9070 XT): Build & Forensically Audit Box B v3 (100% Thinking-Only).

Step 2B: On-policy Base-Inkling <|content_thinking|> self-distillation via two local
         llama-server instances (Base Inkling-2-Mini-UD-Q2_K_XL.gguf, NEVER S2LoRA):
           - When2Call irrelevance (target 1,100, attempt up to 1,300)
           - sc2_python_instruct   (target 1,100, attempt up to 1,400, ast.parse gate)
           - tulu3_ifeval_replay   (target 750,   attempt up to 950)
           - thai_qa_replay_clean  (target 750,   attempt up to 950, Thai ratio >= 0.25)
         Incremental saves every 100 items to data/box_b_v3_step2b_raw.jsonl.

Step 2C: Combine verified thinking-only rows from Box B v2:
           - DeepSeek-V4.1-Flash-Agentic (all <|content_thinking|> clean rows)
           - Nemotron-SFT-SWE-v3         (all <|content_thinking|> clean rows)
           - UltraData-SFT-Agent-2609    (300 stratified raw rows: 100/domain)
         + ALL accepted Step 2B on-policy rows.
         Runs ALL 5 mandatory hard assertions (crash if ANY fails):
           1. 100.0% rows contain <|content_thinking|> (+ report % inside 2048 & 3072)
           2. foreign_tags == 0
           3. raw_human_json == 0
           4. exp72_overlap_exact == 0 AND exp72_overlap_13gram == 0 vs ALL 1,255 Exp 72 items
           5. Per-source table + 3 samples w/ exact m5_stage2_lora.py build_asst_labels stats
         Computes Modal H200 cost projections for Full Box B v3 vs Budget-Fit (<= $2.30).
"""
import argparse
import ast
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request

from transformers import AutoTokenizer

ROOT = os.path.expanduser("~/submoe-inkling2-loop")
META = os.path.join(ROOT, "meta", "inkling2")
BOX_B_V2 = os.path.join(ROOT, "data", "box_b_v2_sft_train.jsonl")
STEP2B_RAW = os.path.join(ROOT, "data", "box_b_v3_step2b_raw.jsonl")
OUT_JSONL = os.path.join(ROOT, "data", "box_b_v3_thinking.jsonl")
OUT_AUDIT = os.path.join(ROOT, "runs", "box_b_v3_audit.json")
E72_DATA = os.path.expanduser("~/submoe_bench/exp72_agent_eval/data")

FOREIGN_TAGS = (
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|eot_id|>",
    "<|start_header_id|>",
)
RAW_JSON_MARKERS = ('{"human":', '{"assistant":')

# Empirical Stage 2 H200 anchors from stage2_lora_summary.json
H200_PAD_TOK_S = 3285.0
H200_RATE_HR = 4.99
H200_OVERHEAD_MIN = 7.5
BUDGET_FIT_USD = 2.30

THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
NORM_WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z0-9\u0E00-\u0E7F_]+")


def norm_text(s: str) -> str:
    return NORM_WS_RE.sub(" ", (s or "").lower()).strip()


def sha1_norm(s: str) -> str:
    return hashlib.sha1(norm_text(s).encode("utf-8", "ignore")).hexdigest()


def word_13grams(s: str) -> set:
    ws = WORD_RE.findall(norm_text(s))
    if len(ws) < 13:
        return set()
    return {tuple(ws[i : i + 13]) for i in range(len(ws) - 12)}


def load_exp72_decontam():
    files = (
        ("bfcl", "bfcl_300.jsonl"),
        ("ifeval", "ifeval_541.jsonl"),
        ("humaneval", "humaneval_164.jsonl"),
        ("gsm8k", "gsm8k_200.jsonl"),
        ("thai_agent", "thai_agent_50.jsonl"),
    )
    exact_hashes = set()
    ngram_set = set()
    n_items = 0
    for kind, fn in files:
        p = os.path.join(E72_DATA, fn)
        assert os.path.exists(p), f"Missing Exp 72 file: {p}"
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                n_items += 1
                texts = []
                if kind == "bfcl":
                    for msg in obj.get("question", [[]])[0]:
                        if msg.get("content"):
                            texts.append(str(msg["content"]))
                elif kind == "ifeval":
                    texts.append(str(obj.get("prompt", "")))
                elif kind == "humaneval":
                    texts.append(str(obj.get("prompt", "")))
                elif kind == "gsm8k":
                    texts.append(str(obj.get("question", "")))
                elif kind == "thai_agent":
                    texts.append(str(obj.get("prompt", "")))
                for t in texts:
                    if t.strip():
                        exact_hashes.add(sha1_norm(t))
                        ngram_set.update(word_13grams(t))
    assert n_items == 1255, f"Expected 1255 Exp 72 items, got {n_items}"
    print(f"Loaded Exp 72 decontam: {n_items} items, {len(exact_hashes)} exact hashes, {len(ngram_set):,} 13-grams", flush=True)
    return n_items, exact_hashes, ngram_set


def overlaps_exp72(text: str, exact_hashes: set, ngram_set: set) -> tuple:
    if sha1_norm(text) in exact_hashes:
        return True, "exact"
    for g in word_13grams(text):
        if g in ngram_set:
            return True, "13gram"
    return False, ""


def has_foreign_tag(text: str) -> str:
    for tg in FOREIGN_TAGS:
        if tg in text:
            return tg
    return ""


def has_raw_json(text: str) -> str:
    for m in RAW_JSON_MARKERS:
        if m in text:
            return m
    return ""


def extract_first_user_text(raw_text: str) -> str:
    marker = "<|message_user|><|content_text|>"
    i = raw_text.find(marker)
    if i < 0:
        return ""
    u0 = i + len(marker)
    u1 = raw_text.find("<|end_message|>", u0)
    if u1 < 0:
        return ""
    return raw_text[u0:u1].strip()


def extract_sc2_instruction(user_text: str) -> str:
    # Strip 1-shot '## Example 1' boilerplate by taking ONLY Example 2's instruction
    m = re.search(r"##\s*Example\s*2\s*\n###\s*Instruction\s*\n(.*?)(?:\n###\s*Response|\Z)", user_text, re.DOTALL)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"###\s*Instruction\s*\n(.*?)(?:\n###\s*Response|\Z)", user_text, re.DOTALL)
    if m2 and "huffman_decompress" not in m2.group(1):
        return m2.group(1).strip()
    return ""


def thai_ratio(s: str) -> float:
    ns = [ch for ch in s if not ch.isspace()]
    if not ns:
        return 0.0
    return len(THAI_RE.findall(s)) / float(len(ns))


def extract_valid_python(content: str) -> tuple:
    blocks = PY_BLOCK_RE.findall(content or "")
    for blk in blocks:
        code = blk.strip()
        lines = [ln for ln in code.splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        try:
            ast.parse(code)
            return True, code
        except SyntaxError:
            continue
    return False, ""


def post_chat(base_url: str, payload: dict, timeout_s: int = 180) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"_error": f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:200]}"}
    except Exception as e:
        return {"_error": f"{type(e).__name__}: {str(e)[:200]}"}


def gate_response(cat: str, resp: dict) -> tuple:
    if "_error" in resp:
        return False, "http_error", "", "", []
    choices = resp.get("choices") or []
    if not choices:
        return False, "no_choices", "", "", []
    ch = choices[0]
    fr = ch.get("finish_reason", "")
    msg = ch.get("message") or {}
    reasoning = (msg.get("reasoning_content") or "").strip()
    content = (msg.get("content") or "").strip()
    tcs = msg.get("tool_calls") or []
    if fr != "stop":
        return False, f"finish_{fr}", reasoning, content, tcs
    if not reasoning:
        return False, "empty_reasoning", reasoning, content, tcs
    if has_foreign_tag(reasoning) or has_foreign_tag(content):
        return False, "foreign_tag", reasoning, content, tcs
    if has_raw_json(reasoning) or has_raw_json(content):
        return False, "raw_json", reasoning, content, tcs
    if cat == "When2Call":
        if tcs:
            return False, "unexpected_tool_call", reasoning, content, tcs
        if len(reasoning) < 40:
            return False, "short_reasoning", reasoning, content, tcs
        if len(content) < 20:
            return False, "short_content", reasoning, content, tcs
        return True, "ok", reasoning, content, tcs
    if cat == "sc2_python_instruct":
        if len(reasoning) < 80:
            return False, "short_reasoning", reasoning, content, tcs
        ok_py, _ = extract_valid_python(content)
        if not ok_py:
            return False, "ast_fail", reasoning, content, tcs
        return True, "ok", reasoning, content, tcs
    if cat == "tulu3_ifeval_replay":
        if len(reasoning) < 60:
            return False, "short_reasoning", reasoning, content, tcs
        if len(content) < 20:
            return False, "short_content", reasoning, content, tcs
        return True, "ok", reasoning, content, tcs
    if cat == "thai_qa_replay_clean":
        if len(reasoning) < 60:
            return False, "short_reasoning", reasoning, content, tcs
        if len(content) < 20:
            return False, "short_content", reasoning, content, tcs
        if thai_ratio(content) < 0.25:
            return False, "low_thai_ratio", reasoning, content, tcs
        return True, "ok", reasoning, content, tcs
    raise ValueError(cat)


def build_asst_labels(ids_list, id_model, id_end_msg, id_end_samp):
    labels = [-100] * len(ids_list)
    in_asst = False
    for i, tid in enumerate(ids_list):
        if tid == id_model:
            in_asst = True
            continue
        if in_asst:
            labels[i] = tid
            if tid == id_end_msg:
                in_asst = False
        elif tid == id_end_samp and i > 0 and ids_list[i - 1] == id_end_msg and labels[i - 1] == id_end_msg:
            labels[i] = tid
    return labels


def bucket_of(length: int) -> int:
    if length <= 512:
        return 512
    if length <= 1024:
        return 1024
    if length <= 2048:
        return 2048
    if length <= 3072:
        return 3072
    return -1


def project_h200(padded_toks: int) -> dict:
    train_s = padded_toks / H200_PAD_TOK_S
    train_min = train_s / 60.0
    total_min = train_min + H200_OVERHEAD_MIN
    usd = (total_min / 60.0) * H200_RATE_HR
    return {
        "padded_toks": int(padded_toks),
        "train_min": round(train_min, 2),
        "total_min": round(total_min, 2),
        "est_usd": round(usd, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", default="http://127.0.0.1:18090,http://127.0.0.1:18091")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--smoke", action="store_true", help="Run 4 prompts/cat to verify reasoning_content first")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(OUT_JSONL), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_AUDIT), exist_ok=True)
    rng = random.Random(20261228)
    endpoints = [x.strip() for x in args.endpoints.split(",") if x.strip()]

    tok = AutoTokenizer.from_pretrained(META, use_fast=True)
    ct_path = os.path.join(META, "chat_template.jinja")
    tok.chat_template = open(ct_path, "r", encoding="utf-8").read()
    id_model = tok.convert_tokens_to_ids("<|message_model|>")
    id_end_msg = tok.convert_tokens_to_ids("<|end_message|>")
    id_end_samp = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    id_think = tok.convert_tokens_to_ids("<|content_thinking|>")
    print(f"Tokenizer ready: model={id_model} end_msg={id_end_msg} end_samp={id_end_samp} think={id_think}", flush=True)

    n_e72, e72_exact, e72_13g = load_exp72_decontam()

    # Load Box B v2 rows grouped by source
    v2_by_src = collections.defaultdict(list)
    with open(BOX_B_V2, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                v2_by_src[r.get("source", "?")].append(r)
    print("Box B v2 counts:", {k: len(v) for k, v in sorted(v2_by_src.items())}, flush=True)

    # Prepare Step 2B candidate prompts (strictly decontaminated vs Exp 72!)
    cat_specs = {
        "When2Call": {
            "target_keep": 1100,
            "max_attempt": 1300,
            "max_tokens": 768,
            "reasoning_budget": 384,
            "system": "You are a helpful AI assistant. You do not have any tools available that can fulfill this request directly. Think briefly about what is missing or impossible, then politely refuse or ask the user for the missing information clearly without attempting any tool call.",
        },
        "sc2_python_instruct": {
            "target_keep": 1100,
            "max_attempt": 1400,
            "max_tokens": 1152,
            "reasoning_budget": 512,
            "system": "You are an expert Python programmer. Think step by step about the problem and edge cases, then provide a clean, complete, syntactically valid Python solution inside a single ```python ... ``` code block.",
        },
        "tulu3_ifeval_replay": {
            "target_keep": 750,
            "max_attempt": 950,
            "max_tokens": 896,
            "reasoning_budget": 384,
            "system": "You are a helpful, precise assistant. Follow every instruction and formatting constraint carefully.",
        },
        "thai_qa_replay_clean": {
            "target_keep": 750,
            "max_attempt": 950,
            "max_tokens": 896,
            "reasoning_budget": 384,
            "system": "คุณเป็นผู้ช่วย AI ภาษาไทยที่สุภาพ ชัดเจน และรอบคอบ จงคิดวิเคราะห์อย่างเป็นขั้นตอนแล้วตอบคำถามเป็นภาษาไทยที่ถูกต้องและเป็นธรรมชาติ",
        },
    }

    cand_prompts = {}
    pre_drops = {}
    for cat, spec in cat_specs.items():
        pool = list(v2_by_src[cat])
        rng.shuffle(pool)
        out_c = []
        drops = collections.Counter()
        seen_p = set()
        for r in pool:
            if len(out_c) >= (4 if args.smoke else spec["max_attempt"]):
                break
            u = extract_first_user_text(r["text"])
            if not u:
                drops["no_user"] += 1
                continue
            if cat == "sc2_python_instruct":
                u = extract_sc2_instruction(u)
                if not u:
                    drops["no_ex2_inst"] += 1
                    continue
                if len(u) > 2000:
                    drops["too_long"] += 1
                    continue
            elif cat == "tulu3_ifeval_replay":
                if len(u) > 2500 or len(u) < 12:
                    drops["bad_len"] += 1
                    continue
            elif cat == "thai_qa_replay_clean":
                if len(u) < 15 or len(u) > 1500:
                    drops["bad_len"] += 1
                    continue
                if has_raw_json(u):
                    drops["raw_json"] += 1
                    continue
            if has_foreign_tag(u) or has_raw_json(u):
                drops["dirty_prompt"] += 1
                continue
            h = sha1_norm(u)
            if h in seen_p:
                drops["dup_prompt"] += 1
                continue
            ov, ovk = overlaps_exp72(u, e72_exact, e72_13g)
            if ov:
                drops[f"exp72_{ovk}"] += 1
                continue
            seen_p.add(h)
            out_c.append({"pid": f"{cat}_{len(out_c):04d}", "cat": cat, "user": u})
        cand_prompts[cat] = out_c
        pre_drops[cat] = dict(drops)
        print(f"Prepared {cat:22s}: {len(out_c):4d} clean prompts (drops={dict(drops)})", flush=True)

    # Resume existing Step 2B raw cache if present
    cached_by_pid = {}
    if not args.smoke and os.path.exists(STEP2B_RAW):
        with open(STEP2B_RAW, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cached_by_pid[rec["pid"]] = rec
        print(f"Resumed {len(cached_by_pid)} cached Step 2B records", flush=True)

    # Run Step 2B per category (stops early when target_keep accepted!)
    step2b_stats = {}
    accepted_step2b = []
    lock = threading.Lock()
    raw_mode = "w" if args.smoke else "a"
    raw_out_path = STEP2B_RAW + ".smoke" if args.smoke else STEP2B_RAW
    raw_fh = open(raw_out_path, raw_mode, encoding="utf-8")

    try:
        for cat, spec in cat_specs.items():
            t_cat = time.perf_counter()
            prompts = cand_prompts[cat]
            target_keep = 4 if args.smoke else spec["target_keep"]
            reasons = collections.Counter()
            cat_acc = []
            todo = []
            for p in prompts:
                if p["pid"] in cached_by_pid:
                    rec = cached_by_pid[p["pid"]]
                    reasons[rec["reason"]] += 1
                    if rec["accepted"] and len(cat_acc) < target_keep:
                        cat_acc.append(rec)
                else:
                    todo.append(p)

            print(f"\n=== STEP 2B [{cat}] target_keep={target_keep} cached_acc={len(cat_acc)} todo={len(todo)} ===", flush=True)
            done = 0
            tot_ctok = 0
            buf_lines = []

            def run_one(idx_p):
                idx, item = idx_p
                ep = endpoints[idx % len(endpoints)]
                msgs = [
                    {"role": "system", "content": spec["system"]},
                    {"role": "user", "content": item["user"]},
                ]
                payload = {
                    "messages": msgs,
                    "temperature": 0.0,
                    "max_tokens": spec["max_tokens"],
                    "reasoning_budget": spec["reasoning_budget"],
                    "stream": False,
                }
                resp = post_chat(ep, payload)
                ok, reason, rtxt, ctxt, tcs = gate_response(cat, resp)
                ctok = int((resp.get("usage") or {}).get("completion_tokens", 0))
                rendered = ""
                if ok:
                    full_msgs = msgs + [{"role": "assistant", "reasoning_content": rtxt, "content": ctxt}]
                    rendered = tok.apply_chat_template(full_msgs, tokenize=False, reasoning_effort=0.9)
                    if "<|content_thinking|>" not in rendered or "<|content_model_end_sampling|>" not in rendered:
                        ok = False
                        reason = "template_missing_tag"
                        rendered = ""
                    elif has_foreign_tag(rendered) or has_raw_json(rendered):
                        ok = False
                        reason = "rendered_dirty"
                        rendered = ""
                    else:
                        ov, ovk = overlaps_exp72(rendered, e72_exact, e72_13g)
                        if ov:
                            ok = False
                            reason = f"resp_exp72_{ovk}"
                            rendered = ""
                return {
                    "pid": item["pid"],
                    "cat": cat,
                    "accepted": ok,
                    "reason": reason,
                    "ctok": ctok,
                    "rlen": len(rtxt),
                    "clen": len(ctxt),
                    "text": rendered,
                    "r_preview": rtxt[:180] if args.smoke else "",
                    "c_preview": ctxt[:180] if args.smoke else "",
                }

            # Process in waves so we stop promptly once target_keep is reached
            wave_sz = max(args.concurrency * 2, 48) if not args.smoke else len(todo)
            for w0 in range(0, len(todo), wave_sz):
                if len(cat_acc) >= target_keep:
                    break
                wave = todo[w0 : w0 + wave_sz]
                with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                    futs = [ex.submit(run_one, (w0 + i, it)) for i, it in enumerate(wave)]
                    for fut in as_completed(futs):
                        rec = fut.result()
                        with lock:
                            done += 1
                            tot_ctok += rec["ctok"]
                            reasons[rec["reason"]] += 1
                            buf_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
                            if rec["accepted"] and len(cat_acc) < target_keep:
                                cat_acc.append(rec)
                            if len(buf_lines) >= 100:
                                raw_fh.writelines(buf_lines)
                                raw_fh.flush()
                                buf_lines.clear()
                            if done % 100 == 0 or (args.smoke and done == len(todo)):
                                dt = time.perf_counter() - t_cat
                                tps = tot_ctok / max(dt, 0.1)
                                print(f"  [{cat}] {done}/{len(todo)} acc={len(cat_acc)}/{target_keep} tok/s={tps:.1f} reasons={dict(reasons)}", flush=True)
            if buf_lines:
                raw_fh.writelines(buf_lines)
                raw_fh.flush()
                buf_lines.clear()

            dt = time.perf_counter() - t_cat
            n_try = sum(reasons.values())
            acc_rate = 100.0 * reasons["ok"] / max(n_try, 1)
            mean_rlen = round(sum(x["rlen"] for x in cat_acc) / max(len(cat_acc), 1), 1)
            step2b_stats[cat] = {
                "attempted": n_try,
                "accepted_total": reasons["ok"],
                "kept": len(cat_acc),
                "acc_rate_pct": round(acc_rate, 2),
                "mean_rlen": mean_rlen,
                "tok_s": round(tot_ctok / max(dt, 0.1), 1),
                "wall_s": round(dt, 1),
                "reasons": dict(reasons),
                "pre_drops": pre_drops[cat],
            }
            print(f"  DONE [{cat}]: kept={len(cat_acc)} acc_rate={acc_rate:.1f}% mean_rlen={mean_rlen} wall={dt:.1f}s reasons={dict(reasons)}", flush=True)
            if args.smoke:
                for x in cat_acc[:2]:
                    print(f"    SAMPLE {x['pid']} rlen={x['rlen']} clen={x['clen']} R={x['r_preview']!r} C={x['c_preview']!r}", flush=True)
            for rec in cat_acc:
                accepted_step2b.append({
                    "source": f"step2b_{cat}",
                    "bucket": cat,
                    "has_tool_call": False,
                    "has_tools": False,
                    "text": rec["text"],
                })
    finally:
        raw_fh.close()

    if args.smoke:
        print("\n=== SMOKE TEST COMPLETE ===", flush=True)
        print(json.dumps(step2b_stats, indent=2, ensure_ascii=False), flush=True)
        return

    # =========================================================================
    # STEP 2C: Combine Box B v2 Thinking Rows + Step 2B + Hard Assertions + Audit
    # =========================================================================
    print("\n=== STEP 2C: COMBINING & AUDITING BOX B v3 (100% THINKING-ONLY) ===", flush=True)
    combined = []
    v2_drops = collections.Counter()

    # 1. DeepSeek-V4.1-Flash-Agentic & Nemotron-SFT-SWE-v3 (ALL clean <|content_thinking|> rows)
    for src in ("DeepSeek-V4.1-Flash-Agentic", "Nemotron-SFT-SWE-v3"):
        for r in v2_by_src[src]:
            t = r["text"]
            if "<|content_thinking|>" not in t:
                v2_drops[f"{src}_no_think"] += 1
                continue
            if has_foreign_tag(t) or has_raw_json(t):
                v2_drops[f"{src}_dirty"] += 1
                continue
            ov, ovk = overlaps_exp72(t, e72_exact, e72_13g)
            if ov:
                v2_drops[f"{src}_exp72_{ovk}"] += 1
                continue
            combined.append({
                "source": src,
                "bucket": r.get("bucket", "agentic"),
                "has_tool_call": bool("<|content_invoke_tool_json|>" in t),
                "has_tools": bool("tool_declare" in t),
                "text": t,
            })

    # 2. UltraData-SFT-Agent-2609 (300 stratified raw rows: 100 per each of its 3 domains)
    ud_domains = collections.defaultdict(list)
    for r in v2_by_src["UltraData-SFT-Agent-2609"]:
        ud_domains[r["text"][:200]].append(r)
    for dom_k, dom_rows in sorted(ud_domains.items()):
        rng.shuffle(dom_rows)
        kept_dom = 0
        for r in dom_rows:
            if kept_dom >= 100:
                break
            t = r["text"]
            if "<|content_thinking|>" not in t:
                v2_drops["UltraData_no_think"] += 1
                continue
            if has_foreign_tag(t) or has_raw_json(t):
                v2_drops["UltraData_dirty"] += 1
                continue
            ov, ovk = overlaps_exp72(t, e72_exact, e72_13g)
            if ov:
                v2_drops[f"UltraData_exp72_{ovk}"] += 1
                continue
            combined.append({
                "source": "UltraData-SFT-Agent-2609",
                "bucket": "ultradata_raw_300",
                "has_tool_call": bool("<|content_invoke_tool_json|>" in t),
                "has_tools": True,
                "text": t,
            })
            kept_dom += 1

    # 3. Add all accepted Step 2B rows
    combined.extend(accepted_step2b)
    rng.shuffle(combined)

    # HARD ASSERTIONS 1..4
    n_total = len(combined)
    n_think = 0
    n_foreign = 0
    n_raw_json = 0
    n_ov_exact = 0
    n_ov_13g = 0
    for r in combined:
        t = r["text"]
        if "<|content_thinking|>" in t:
            n_think += 1
        if has_foreign_tag(t):
            n_foreign += 1
        if has_raw_json(t):
            n_raw_json += 1
        ov, ovk = overlaps_exp72(t, e72_exact, e72_13g)
        if ov:
            if ovk == "exact":
                n_ov_exact += 1
            else:
                n_ov_13g += 1

    print(
        f"HARD ASSERTIONS: total={n_total}, think={n_think}/{n_total} ({100.0*n_think/max(n_total,1):.2f}%), "
        f"foreign_tags={n_foreign}, raw_human_json={n_raw_json}, exp72_exact={n_ov_exact}, exp72_13gram={n_ov_13g}",
        flush=True,
    )
    print("v2_drops:", dict(v2_drops), flush=True)
    assert n_total > 0 and n_think == n_total, f"Think-only assertion failed: {n_think}/{n_total}"
    assert n_foreign == 0, f"Foreign tag leak: {n_foreign}"
    assert n_raw_json == 0, f"Raw human/assistant JSON leak: {n_raw_json}"
    assert n_ov_exact == 0 and n_ov_13g == 0, f"Exp 72 overlap leak: exact={n_ov_exact}, 13g={n_ov_13g}"

    # Write final Box B v3 JSONL
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Tokenize & compute per-source table + exact m5_stage2_lora.py mask stats
    src_stats = collections.defaultdict(lambda: {
        "n": 0, "has_think": 0, "has_tc": 0, "lens": [],
        "v2048": 0, "th2048": 0, "asst2048": 0, "pad2048": 0,
        "v3072": 0, "th3072": 0, "asst3072": 0, "pad3072": 0,
        "v4096": 0, "v6144": 0,
    })
    samples = {}
    for r in combined:
        src = r["source"]
        t = r["text"]
        ids = tok.encode(t, add_special_tokens=False)
        st = src_stats[src]
        st["n"] += 1
        st["has_think"] += 1
        if r["has_tool_call"]:
            st["has_tc"] += 1
        st["lens"].append(len(ids))

        # Check at max_S=2048 & max_S=3072 (exact m5_stage2_lora.py build_asst_labels logic!)
        for cap, vk, tk, ak, pk in (
            (2048, "v2048", "th2048", "asst2048", "pad2048"),
            (3072, "v3072", "th3072", "asst3072", "pad3072"),
        ):
            sub = ids[:cap]
            lbls = build_asst_labels(sub, id_model, id_end_msg, id_end_samp)
            n_asst = sum(1 for x in lbls if x != -100)
            if n_asst > 0:
                st[vk] += 1
                st[ak] += n_asst
                if id_think in sub:
                    st[tk] += 1
                bkt = 512 if len(sub) <= 512 else (1024 if len(sub) <= 1024 else (2048 if len(sub) <= 2048 else 3072))
                st[pk] += bkt

        # Also check higher context offsets for UltraData visibility
        if any(lbl != -100 for lbl in build_asst_labels(ids[:4096], id_model, id_end_msg, id_end_samp)):
            st["v4096"] += 1
        if any(lbl != -100 for lbl in build_asst_labels(ids[:6144], id_model, id_end_msg, id_end_samp)):
            st["v6144"] += 1

        # Collect 3 sanity samples (1 tool-call, 1 When2Call, 1 Thai)
        if "tool_call" not in samples and r["has_tool_call"] and id_think in ids[:3072]:
            sub = ids[:3072]
            lbls = build_asst_labels(sub, id_model, id_end_msg, id_end_samp)
            if any(x != -100 for x in lbls):
                samples["tool_call"] = {
                    "source": src,
                    "tok_len": len(ids),
                    "asst_toks_3072": sum(1 for x in lbls if x != -100),
                    "think_in_3072": id_think in sub,
                    "first_masked_tok_idx": next(i for i, x in enumerate(lbls) if x != -100),
                    "head_preview": t[:220],
                    "asst_preview": tok.decode([x for x in lbls if x != -100][:80]),
                }
        if "when2call" not in samples and src == "step2b_When2Call":
            sub = ids[:2048]
            lbls = build_asst_labels(sub, id_model, id_end_msg, id_end_samp)
            samples["when2call"] = {
                "source": src,
                "tok_len": len(ids),
                "asst_toks_2048": sum(1 for x in lbls if x != -100),
                "think_in_2048": id_think in sub,
                "first_masked_tok_idx": next(i for i, x in enumerate(lbls) if x != -100),
                "text_preview": t[:450],
            }
        if "thai" not in samples and src == "step2b_thai_qa_replay_clean":
            sub = ids[:2048]
            lbls = build_asst_labels(sub, id_model, id_end_msg, id_end_samp)
            samples["thai"] = {
                "source": src,
                "tok_len": len(ids),
                "asst_toks_2048": sum(1 for x in lbls if x != -100),
                "think_in_2048": id_think in sub,
                "first_masked_tok_idx": next(i for i, x in enumerate(lbls) if x != -100),
                "text_preview": t[:450],
            }

    table = {}
    tot_pad2048 = 0
    tot_pad3072 = 0
    tot_v2048 = 0
    tot_th2048 = 0
    tot_v3072 = 0
    tot_th3072 = 0
    print("\n--- BOX B v3 PER-SOURCE AUDIT TABLE ---")
    print(f"{'Source':30s} {'n':>5s} {'tc%':>5s} {'p50':>6s} {'p90':>6s} {'v2048(th,asst)':>20s} {'v3072(th,asst)':>20s} {'v4k':>4s} {'v6k':>4s}")
    for src in sorted(src_stats.keys()):
        st = src_stats[src]
        ls = sorted(st["lens"])
        p50 = ls[len(ls) // 2]
        p90 = ls[int(len(ls) * 0.9)]
        tc_pct = 100.0 * st["has_tc"] / max(st["n"], 1)
        tot_pad2048 += st["pad2048"]
        tot_pad3072 += st["pad3072"]
        tot_v2048 += st["v2048"]
        tot_th2048 += st["th2048"]
        tot_v3072 += st["v3072"]
        tot_th3072 += st["th3072"]
        table[src] = {
            "n": st["n"],
            "has_think_pct": 100.0,
            "has_tc_pct": round(tc_pct, 1),
            "tok_p50": p50,
            "tok_p90": p90,
            "valid_2048": st["v2048"],
            "think_in_2048": st["th2048"],
            "asst_toks_2048": st["asst2048"],
            "padded_toks_2048": st["pad2048"],
            "valid_3072": st["v3072"],
            "think_in_3072": st["th3072"],
            "asst_toks_3072": st["asst3072"],
            "padded_toks_3072": st["pad3072"],
            "valid_4096": st["v4096"],
            "valid_6144": st["v6144"],
        }
        print(
            f"{src:30s} {st['n']:5d} {tc_pct:5.1f} {p50:6d} {p90:6d} "
            f"{st['v2048']:4d}({st['th2048']:4d},{st['asst2048']:6d}) "
            f"{st['v3072']:4d}({st['th3072']:4d},{st['asst3072']:6d}) "
            f"{st['v4096']:4d} {st['v6144']:4d}",
            flush=True,
        )

    # Compute Budget-Fit (<= $2.30 including 7.5m overhead) padded-token cap
    max_budget_min = (BUDGET_FIT_USD / H200_RATE_HR) * 60.0
    max_train_min = max(0.0, max_budget_min - H200_OVERHEAD_MIN)
    budget_pad_toks = int(max_train_min * 60.0 * H200_PAD_TOK_S)
    frac_2048 = min(1.0, budget_pad_toks / max(tot_pad2048, 1))
    frac_3072 = min(1.0, budget_pad_toks / max(tot_pad3072, 1))
    budget_fit_2048 = {
        "fraction_of_valid_rows": round(frac_2048, 4),
        "approx_rows_by_source": {s: int(round(d["valid_2048"] * frac_2048)) for s, d in table.items()},
        "total_rows": sum(int(round(d["valid_2048"] * frac_2048)) for d in table.values()),
        **project_h200(min(tot_pad2048, budget_pad_toks)),
    }
    budget_fit_3072 = {
        "fraction_of_valid_rows": round(frac_3072, 4),
        "approx_rows_by_source": {s: int(round(d["valid_3072"] * frac_3072)) for s, d in table.items()},
        "total_rows": sum(int(round(d["valid_3072"] * frac_3072)) for d in table.values()),
        **project_h200(min(tot_pad3072, budget_pad_toks)),
    }

    audit = {
        "status": "completed",
        "out_jsonl": OUT_JSONL,
        "out_jsonl_bytes": os.path.getsize(OUT_JSONL),
        "total_rows": n_total,
        "assertions": {
            "think_tag_rows": n_think,
            "think_tag_pct": 100.0,
            "think_in_2048_pct": round(100.0 * tot_th2048 / max(tot_v2048, 1), 2),
            "think_in_3072_pct": round(100.0 * tot_th3072 / max(tot_v3072, 1), 2),
            "foreign_tags": n_foreign,
            "raw_human_json": n_raw_json,
            "exp72_items_checked": n_e72,
            "exp72_overlap_exact": n_ov_exact,
            "exp72_overlap_13gram": n_ov_13g,
        },
        "v2_drops": dict(v2_drops),
        "step2b_stats": step2b_stats,
        "per_source": table,
        "samples_3": samples,
        "h200_projections": {
            "anchors": {
                "padded_tok_s": H200_PAD_TOK_S,
                "rate_hr_usd": H200_RATE_HR,
                "overhead_min": H200_OVERHEAD_MIN,
                "budget_cap_usd": BUDGET_FIT_USD,
            },
            "full_max_2048": {"valid_rows": tot_v2048, "think_in_window": tot_th2048, **project_h200(tot_pad2048)},
            "full_max_3072": {"valid_rows": tot_v3072, "think_in_window": tot_th3072, **project_h200(tot_pad3072)},
            "budget_fit_2048": budget_fit_2048,
            "budget_fit_3072": budget_fit_3072,
        },
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_AUDIT, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"\n=== BOX B v3 AUDIT DONE in {audit['total_wall_s']:.1f}s -> {OUT_AUDIT} ===", flush=True)
    print("H200 PROJECTIONS:", json.dumps(audit["h200_projections"], indent=2), flush=True)


if __name__ == "__main__":
    main()
