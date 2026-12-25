"""
1-Command Auto-Tuned Local 128K Launcher (`submoe-serve`) for MoE GGUF Models.

Two-layer automatic tuning:
  1. Instant Auto-Profile (0s):
       - Prevents 256 MiB MTP draft KV OOM on 4 GB GPUs via `-ctkd q4_0 -ctvd q4_0`
       - Auto-enables `--moe-cache-mib` + `--moe-cache-cpu-share 0.90` on 4 GB VRAM
         (Exp 39/39b: 350 MiB @ 128K -> 42.4 tok/s Code / 38.8 tok/s Thai;
          900 MiB @ 32K -> 51.5 tok/s Code / 42.4 tok/s Thai lossless!)
       - Scales `MTP n_max` automatically with cache headroom (`1` when cache < 700 MiB,
         `2` when cache >= 700 MiB, `3` on 16+ GB full-GPU residency)
  2. Model-Agnostic Empirical `--auto-tune` (~45-90s once, cached in ~/.cache/submoe/autotune.json):
       - Probe 0 measures actual free VRAM after loading the model & KV cache (works for ANY MoE)
         and auto-falls back if the model does not support built-in MTP
       - Sweeps `--moe-cache-cpu-share` against `-cmoe` baseline (never forces cache if slower)
       - Sweeps `MTP n_max` (1 / 2 / 3) using workload-aware scoring (`balanced` geometric mean,
         `code`, or `prose`)
       - Never auto-tunes quality-affecting `--skip-tau` (kept explicitly user-controlled)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

from .bench_cli import detect_nvidia_smi

DEFAULT_AUTOTUNE_CACHE = os.path.expanduser("~/.cache/submoe/autotune.json")
AUTOTUNE_PROMPTS = {
    "code": "Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.",
    "prose": "อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร",
}

_VRAM_PROBE_SECTION = (
    "Section {i:02d}: Distributed inference engines balancing sparse Mixture-of-Experts weights across GPU high-bandwidth memory "
    "and host DDR5 channels face distinct bottlenecks between prefill and decode. During prefill, large micro-batches saturate "
    "attention and dense projection compute graphs, allocating peak temporary scratch buffers proportional to the configured batch size "
    "and context window. During autoregressive decode, single-token generation becomes strictly memory-bandwidth bound, where routing "
    "skew creates a long tail of cold experts alongside a compact working set of frequently activated hot experts. Effective caching "
    "policies must therefore avoid PCIe thrashing under constrained VRAM while warming steadily to reflect realistic multi-turn serving."
)


def vram_probe_prompt(ub_size: int) -> str:
    """Prose longer than one full ubatch, so Probe 0 samples free VRAM with the whole prefill buffer in use."""
    n_sections = int(ub_size) // len(_VRAM_PROBE_SECTION.split()) + 2
    return (
        "Read the following technical briefing carefully and summarize its core architectural tradeoffs in two short sentences.\n\n"
        + "\n".join(_VRAM_PROBE_SECTION.format(i=i) for i in range(1, n_sections + 1))
    )


def recommended_warmup_tokens(cache_mib: int, cpu_share: Optional[float] = None) -> Tuple[int, int]:
    """Scales cache warmup tokens with cache capacity and admission selectivity (cpu_share)."""
    if cache_mib <= 0:
        return (32, 0)
    base = min(192, max(96, int(round(cache_mib / 8.0))))
    if cpu_share is not None and cpu_share >= 0.90:
        code_warm = min(256, int(round(base * 1.35)))
    else:
        code_warm = base
    prose_warm = max(64, int(round(code_warm * 0.75)))
    return (code_warm, prose_warm)


def score_workload_tps(code_tps: float, prose_tps: float, workload: str = "balanced") -> float:
    """Computes workload-weighted decode throughput score (higher is better)."""
    c = max(0.0, float(code_tps))
    p = max(0.0, float(prose_tps))
    if workload == "code":
        return 0.85 * c + 0.15 * p
    if workload == "prose":
        return 0.15 * c + 0.85 * p
    return math.sqrt(c * p) if (c > 0.0 and p > 0.0) else 0.0


def make_autotune_key(
    gpu_name: Optional[str],
    model_or_hf: str,
    ctx: int,
    skip_tau: float,
    workload: str = "balanced",
    ub_size: int = 512,
) -> str:
    """Builds a stable cache key tying tuning results to GPU, model file (+size), ctx, tau, workload, and ubatch."""
    size_tag = ""
    if os.path.isfile(model_or_hf):
        try:
            size_tag = f":sz={os.path.getsize(model_or_hf)}"
        except OSError:
            size_tag = ""
    gpu_tag = (gpu_name or "unknown").strip().lower().replace(" ", "_")
    model_tag = os.path.basename(model_or_hf) if os.path.isfile(model_or_hf) else model_or_hf
    return f"gpu={gpu_tag}|model={model_tag}{size_tag}|ctx={int(ctx)}|tau={skip_tau:.2f}|wl={workload}|ub={int(ub_size)}"


def load_autotune_cache(cache_path: str = DEFAULT_AUTOTUNE_CACHE) -> Dict[str, Dict[str, object]]:
    if not os.path.isfile(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_autotune_cache(
    cache_path: str,
    key: str,
    entry: Dict[str, object],
) -> None:
    """Atomically merges and persists an auto-tune result into JSON cache."""
    data = load_autotune_cache(cache_path)
    data[key] = entry
    cache_dir = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(cache_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".autotune_", suffix=".json", dir=cache_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, cache_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def detect_system_ram_gib() -> Optional[float]:
    """Detects total host system RAM in GiB (Linux /proc/meminfo with POSIX sysconf fallback)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 1)
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024.0 ** 3), 1)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def recommend_shard2_for_ram(ram_gib: Optional[float]) -> Dict[str, object]:
    """Recommends the n-gram shard-2 quantization tier for Qwen4-35B-A3B based on host RAM."""
    if ram_gib is not None and ram_gib <= 40.0:
        return {
            "shard2_quant": "IQ4_NL",
            "total_gb": 26.64,
            "reason": (
                "Fits 32 GB RAM with zero SSD swap (Exp 38: -10.24 GB vs Q8_0, "
                "lm-eval 74.39% vs 74.28%, p=0.822)"
            ),
        }
    return {
        "shard2_quant": "Q8_0 (or IQ4_NL)",
        "total_gb": 36.88,
        "reason": "Sufficient host RAM for default Q8_0 shard-2 (or use IQ4_NL 26.64 GB to save 10.24 GB RAM)",
    }


def detect_gpu_free_vram_mib() -> Optional[int]:
    """Queries current free VRAM in MiB from nvidia-smi, returning None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if not out:
            return None
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def batch_sizes_for_vram(vram_mib: float) -> Tuple[str, str]:
    """Returns (`-b`, `-ub`) for a card of this size.

    With experts in RAM every ubatch streams them to the GPU once, so a larger ubatch reads prompts faster but its
    buffers take VRAM from the expert cache. Measured on 6 GB (Exp 48); 4 GB has no room for more than 256 plus a
    cache; 8 GB and up are not measured yet.
    """
    if vram_mib <= 4608:
        return "512", "256"
    if vram_mib <= 6656:
        return "1024", "1024"
    return "1024", "512"


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _post_chat_tps(url: str, prompt: str, max_tokens: int) -> float:
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        payload,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return float(body.get("timings", {}).get("predicted_per_second", 0.0))


def _run_probe(
    bin_path: str,
    model: Optional[str],
    hf_repo: Optional[str],
    dev: Optional[str],
    ctx: int,
    threads: int,
    kv_type: str,
    b_size: str,
    ub_size: str,
    skip_tau: float,
    cache_mib: int,
    cpu_share: Optional[float],
    enable_mtp: bool,
    mtp_n_max: int,
    warmup_code_tokens: int,
    warmup_prose_tokens: int = 0,
    eval_tokens: int = 160,
    measure_free_vram: bool = False,
    ncmoe: Optional[int] = None,
) -> Dict[str, object]:
    port = _pick_free_port()
    url = f"http://127.0.0.1:{port}"
    cmd: List[str] = [bin_path]
    if hf_repo:
        cmd.extend(["-hf", hf_repo])
    else:
        cmd.extend(["-m", str(model)])
    if dev:
        cmd.extend(["-dev", dev])
    if cache_mib == 0 and ncmoe is not None:
        moe_mode_flags = ["-ncmoe", str(ncmoe)]
    else:
        moe_mode_flags = ["-cmoe"]
    cmd.extend([
        "-ngl", "99",
        *moe_mode_flags,
        "-lzm", "auto",
        "-fa", "on",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "-c", str(ctx),
        "-b", b_size,
        "-ub", ub_size,
        "-t", str(threads),
        "-np", "1",
        "--host", "127.0.0.1",
        "--port", str(port),
    ])
    if cache_mib > 0:
        cmd.extend(["--moe-cache-mib", str(cache_mib)])
        if cpu_share is not None:
            cmd.extend(["--moe-cache-cpu-share", f"{cpu_share:.2f}"])
    if enable_mtp and mtp_n_max > 0:
        cmd.extend([
            "--spec-type", "draft-mtp",
            "-ctkd", kv_type,
            "-ctvd", kv_type,
            "--spec-draft-n-max", str(mtp_n_max),
            "--spec-draft-p-min", "0.0",
        ])

    env = dict(os.environ)
    bin_dir = os.path.dirname(os.path.abspath(bin_path))
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    if skip_tau > 0:
        env["SUBMOE_SKIP_TAU"] = str(skip_tau)
    else:
        env.pop("SUBMOE_SKIP_TAU", None)

    proc = None
    with tempfile.NamedTemporaryFile(prefix="submoe_probe_", suffix=".log", delete=False) as lf:
        log_path = lf.name
        try:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=lf)
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited rc={proc.returncode}")
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=1):
                        break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError("llama-server health check timed out")

            if measure_free_vram:
                _post_chat_tps(url, vram_probe_prompt(int(ub_size)), 16)
                free_mib = detect_gpu_free_vram_mib()
            else:
                free_mib = None
            if warmup_code_tokens > 0:
                _post_chat_tps(url, AUTOTUNE_PROMPTS["code"], warmup_code_tokens)
            if warmup_prose_tokens > 0:
                _post_chat_tps(url, AUTOTUNE_PROMPTS["prose"], warmup_prose_tokens)
            code_tps = _post_chat_tps(url, AUTOTUNE_PROMPTS["code"], eval_tokens)
            prose_tps = _post_chat_tps(url, AUTOTUNE_PROMPTS["prose"], eval_tokens)
            return {
                "ok": True,
                "cache_mib": cache_mib,
                "cpu_share": cpu_share,
                "ncmoe": ncmoe if cache_mib == 0 else None,
                "mtp_n_max": mtp_n_max if enable_mtp else 0,
                "free_mib": free_mib,
                "warmup_code_tokens": warmup_code_tokens,
                "warmup_prose_tokens": warmup_prose_tokens,
                "eval_tokens": eval_tokens,
                "code_tps": round(code_tps, 2),
                "prose_tps": round(prose_tps, 2),
            }
        except Exception as e:
            return {
                "ok": False,
                "cache_mib": cache_mib,
                "cpu_share": cpu_share,
                "ncmoe": ncmoe if cache_mib == 0 else None,
                "mtp_n_max": mtp_n_max if enable_mtp else 0,
                "error": str(e),
                "log_path": log_path,
            }
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
            time.sleep(1.0)
            if os.path.exists(log_path):
                try:
                    os.unlink(log_path)
                except OSError:
                    pass


def autotune_llama_server(
    bin_path: str,
    vram_mib: float,
    model: Optional[str] = None,
    hf_repo: Optional[str] = None,
    dev: Optional[str] = None,
    ctx: int = 131072,
    threads: Optional[int] = None,
    skip_tau: float = 0.0,
    enable_mtp: bool = True,
    workload: str = "balanced",
    gpu_name: Optional[str] = None,
    cache_path: str = DEFAULT_AUTOTUNE_CACHE,
) -> Dict[str, object]:
    """
    Model-agnostic empirical auto-tuner for hybrid CPU/GPU MoE serving:
      0. Measures actual free VRAM after loading the model & KV cache (`-cmoe`) + checks MTP support.
      1. Sweeps `--moe-cache-cpu-share` candidates vs `-cmoe` baseline (keeps `-cmoe` if faster).
      2. Sweeps `MTP n_max` (1 / 2 / 3) with the winning cache configuration.
      3. Persists winning entry atomically to `cache_path`.
    """
    n_threads = threads if threads is not None else max(4, min(8, (os.cpu_count() or 6) // 2))
    kv_q4 = vram_mib < 10000 or ctx >= 65536
    kv_type = "q4_0" if kv_q4 else "q8_0"
    b_size, ub_size = batch_sizes_for_vram(vram_mib)

    # Probe 0: baseline -cmoe + full-batch prefill scratch + live free VRAM + MTP support detection
    print("[auto-tune] Probe 0: measuring baseline -cmoe & full-batch live VRAM headroom ...", flush=True)
    mtp_supported = enable_mtp
    p0 = _run_probe(
        bin_path, model, hf_repo, dev, ctx, n_threads, kv_type, b_size, ub_size,
        skip_tau, cache_mib=0, cpu_share=None, enable_mtp=enable_mtp, mtp_n_max=1,
        warmup_code_tokens=32, warmup_prose_tokens=0, eval_tokens=160, measure_free_vram=True,
    )
    if not p0["ok"] and enable_mtp:
        print("[auto-tune]   MTP startup failed; retrying baseline without MTP ...", flush=True)
        mtp_supported = False
        p0 = _run_probe(
            bin_path, model, hf_repo, dev, ctx, n_threads, kv_type, b_size, ub_size,
            skip_tau, cache_mib=0, cpu_share=None, enable_mtp=False, mtp_n_max=0,
            warmup_code_tokens=32, warmup_prose_tokens=0, eval_tokens=160, measure_free_vram=True,
        )
    if not p0["ok"]:
        raise RuntimeError(f"auto-tune baseline probe failed: {p0.get('error')}")

    free_mib = p0.get("free_mib")
    if isinstance(free_mib, int):
        auto_cache_mib = max(0, ((free_mib - 250) // 50) * 50)
        if auto_cache_mib < 150:
            auto_cache_mib = 0
    else:
        auto_cache_mib = 0

    best = {
        "cache_mib": 0,
        "cpu_share": None,
        "ncmoe": None,
        "mtp_n_max": 1 if mtp_supported else 0,
        "code_tps": p0["code_tps"],
        "prose_tps": p0["prose_tps"],
        "score": round(score_workload_tps(float(p0["code_tps"]), float(p0["prose_tps"]), workload), 2),
    }
    probes: List[Dict[str, object]] = [p0]
    print(
        f"[auto-tune]   baseline -cmoe: free_vram={free_mib} MiB -> auto_cache_mib={auto_cache_mib} MiB | "
        f"code={p0['code_tps']} prose={p0['prose_tps']} score={best['score']}",
        flush=True,
    )

    # Step 1a: On 6-12 GB GPUs, also benchmark static layer-split `-ncmoe` vs `-cmoe` & dynamic cache
    if 4608 < vram_mib <= 13312:
        cand_ncmoe = 34 if vram_mib <= 6656 else (24 if vram_mib <= 9216 else 12)
        print(f"[auto-tune] Step 1a: static layer-split -ncmoe {cand_ncmoe} ...", flush=True)
        pn = _run_probe(
            bin_path, model, hf_repo, dev, ctx, n_threads, kv_type, b_size, ub_size,
            skip_tau, cache_mib=0, cpu_share=None,
            enable_mtp=mtp_supported, mtp_n_max=1 if mtp_supported else 0,
            warmup_code_tokens=32, warmup_prose_tokens=0, eval_tokens=160,
            ncmoe=cand_ncmoe,
        )
        probes.append(pn)
        if pn["ok"]:
            sc = round(score_workload_tps(float(pn["code_tps"]), float(pn["prose_tps"]), workload), 2)
            print(
                f"[auto-tune]   code={pn['code_tps']} prose={pn['prose_tps']} score={sc}",
                flush=True,
            )
            if sc > float(best["score"]):
                best = {
                    "cache_mib": 0,
                    "cpu_share": None,
                    "ncmoe": cand_ncmoe,
                    "mtp_n_max": 1 if mtp_supported else 0,
                    "code_tps": pn["code_tps"],
                    "prose_tps": pn["prose_tps"],
                    "score": sc,
                }

    # Step 1b: cpu-share sweep (keep -cmoe or -ncmoe if it beats every cache config)
    if auto_cache_mib >= 150:
        share_candidates = [0.80, 0.90, 0.95]
        if auto_cache_mib >= 800:
            share_candidates.insert(0, 0.0)
        for sh in share_candidates:
            w_code, w_prose = recommended_warmup_tokens(auto_cache_mib, sh)
            print(
                f"[auto-tune] Step 1b: cache={auto_cache_mib} MiB, cpu-share={sh:.2f} "
                f"(warmup={w_code}/{w_prose}, eval=160) ...",
                flush=True,
            )
            pr = _run_probe(
                bin_path, model, hf_repo, dev, ctx, n_threads, kv_type, b_size, ub_size,
                skip_tau, cache_mib=auto_cache_mib, cpu_share=sh,
                enable_mtp=mtp_supported, mtp_n_max=1 if mtp_supported else 0,
                warmup_code_tokens=w_code, warmup_prose_tokens=w_prose, eval_tokens=160,
            )
            probes.append(pr)
            if pr["ok"]:
                sc = round(score_workload_tps(float(pr["code_tps"]), float(pr["prose_tps"]), workload), 2)
                print(
                    f"[auto-tune]   code={pr['code_tps']} prose={pr['prose_tps']} score={sc}",
                    flush=True,
                )
                if sc > float(best["score"]):
                    best = {
                        "cache_mib": auto_cache_mib,
                        "cpu_share": sh,
                        "ncmoe": None,
                        "mtp_n_max": 1 if mtp_supported else 0,
                        "code_tps": pr["code_tps"],
                        "prose_tps": pr["prose_tps"],
                        "score": sc,
                    }

    # Step 2: MTP n_max sweep with winning (cache_mib, cpu_share, ncmoe)
    if mtp_supported:
        nmax_candidates = [2]
        if workload == "code" or int(best["cache_mib"]) >= 700:
            nmax_candidates.append(3)
        for n_max in nmax_candidates:
            w_code, w_prose = recommended_warmup_tokens(int(best["cache_mib"]), best["cpu_share"])
            print(
                f"[auto-tune] Step 2: MTP n_max={n_max} (cache={best['cache_mib']} MiB, share={best['cpu_share']}, "
                f"ncmoe={best.get('ncmoe')}, warmup={w_code}/{w_prose}, eval=160) ...",
                flush=True,
            )
            pr = _run_probe(
                bin_path, model, hf_repo, dev, ctx, n_threads, kv_type, b_size, ub_size,
                skip_tau, cache_mib=int(best["cache_mib"]), cpu_share=best["cpu_share"],
                enable_mtp=True, mtp_n_max=n_max,
                warmup_code_tokens=w_code, warmup_prose_tokens=w_prose, eval_tokens=160,
                ncmoe=best.get("ncmoe"),
            )
            probes.append(pr)
            if pr["ok"]:
                sc = round(score_workload_tps(float(pr["code_tps"]), float(pr["prose_tps"]), workload), 2)
                print(
                    f"[auto-tune]   code={pr['code_tps']} prose={pr['prose_tps']} score={sc}",
                    flush=True,
                )
                if sc > float(best["score"]):
                    best = {
                        "cache_mib": best["cache_mib"],
                        "cpu_share": best["cpu_share"],
                        "ncmoe": best.get("ncmoe"),
                        "mtp_n_max": n_max,
                        "code_tps": pr["code_tps"],
                        "prose_tps": pr["prose_tps"],
                        "score": sc,
                    }

    key = make_autotune_key(gpu_name, str(hf_repo or model), ctx, skip_tau, workload, ub_size=int(ub_size))
    entry: Dict[str, object] = {
        "probe_protocol": "full_batch_vram+adaptive_steady_state_v2",
        "moe_cache_mib": int(best["cache_mib"]),
        "moe_cache_cpu_share": best["cpu_share"],
        "ncmoe": best.get("ncmoe"),
        "mtp_n_max": int(best["mtp_n_max"]),
        "mtp_supported": mtp_supported,
        "free_vram_mib_baseline": free_mib,
        "code_tps": best["code_tps"],
        "prose_tps": best["prose_tps"],
        "score": best["score"],
        "workload": workload,
        "tuned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "probes": probes,
    }
    save_autotune_cache(cache_path, key, entry)
    print(
        f"[auto-tune] Winner saved to {cache_path}: cache={entry['moe_cache_mib']} MiB, "
        f"cpu-share={entry['moe_cache_cpu_share']}, ncmoe={entry['ncmoe']}, mtp_n_max={entry['mtp_n_max']} "
        f"(code={entry['code_tps']}, prose={entry['prose_tps']}, score={entry['score']})",
        flush=True,
    )
    return entry


def select_llama_profile(
    vram_mib: float,
    ctx: int = 131072,
    enable_mtp: bool = True,
    moe_cache_mib: Optional[int] = None,
    moe_cache_cpu_share: Optional[float] = None,
    mtp_n_max_override: Optional[int] = None,
    ncmoe_override: Optional[int] = None,
) -> Dict[str, object]:
    """Selects empirically optimal llama.cpp offload, MoE cache & MTP flags."""
    kv_q4 = vram_mib < 10000 or ctx >= 65536
    kv_type = "q4_0" if kv_q4 else "q8_0"
    eff_cache_mib: int = 0
    eff_cpu_share: Optional[float] = None
    eff_ncmoe: Optional[int] = None

    if vram_mib <= 4608:
        tier_label = "4 GB VRAM Tier"
        moe_flags = ["-cmoe"]
        if moe_cache_mib is None:
            if ctx >= 98304:
                eff_cache_mib = 350
            elif ctx >= 49152:
                eff_cache_mib = 600
            else:
                eff_cache_mib = 900
        else:
            eff_cache_mib = max(0, int(moe_cache_mib))
        eff_cpu_share = (moe_cache_cpu_share if moe_cache_cpu_share is not None else 0.90) if eff_cache_mib > 0 else None
        mtp_n_max = 2 if eff_cache_mib >= 700 else 1
    elif vram_mib <= 6656:
        tier_label = "6 GB VRAM Tier"
        if ncmoe_override is not None:
            eff_ncmoe = int(ncmoe_override)
            moe_flags = ["-ncmoe", str(eff_ncmoe)]
            mtp_n_max = 1
        elif moe_cache_mib is None:
            moe_flags = ["-cmoe"]
            eff_cache_mib = 1400 if ctx >= 98304 else (2100 if ctx >= 49152 else 2200)
            eff_cpu_share = moe_cache_cpu_share if moe_cache_cpu_share is not None else 0.90
            mtp_n_max = 1 if ctx >= 49152 else 2
        elif int(moe_cache_mib) == 0:
            eff_ncmoe = 34
            moe_flags = ["-ncmoe", "34"]
            mtp_n_max = 1
        else:
            moe_flags = ["-cmoe"]
            eff_cache_mib = max(0, int(moe_cache_mib))
            eff_cpu_share = moe_cache_cpu_share if moe_cache_cpu_share is not None else 0.90
            mtp_n_max = 1 if ctx >= 49152 else (2 if eff_cache_mib >= 700 else 1)
    elif vram_mib <= 9216:
        tier_label = "8 GB VRAM Tier"
        if ncmoe_override is not None:
            eff_ncmoe = int(ncmoe_override)
            moe_flags = ["-ncmoe", str(eff_ncmoe)]
            mtp_n_max = 1
        elif moe_cache_mib is None:
            moe_flags = ["-cmoe"]
            eff_cache_mib = 3800 if ctx >= 98304 else (4200 if ctx >= 49152 else 4600)
            eff_cpu_share = moe_cache_cpu_share if moe_cache_cpu_share is not None else 0.90
            mtp_n_max = 2
        elif int(moe_cache_mib) == 0:
            eff_ncmoe = 24
            moe_flags = ["-ncmoe", "24"]
            mtp_n_max = 1
        else:
            moe_flags = ["-cmoe"]
            eff_cache_mib = max(0, int(moe_cache_mib))
            eff_cpu_share = moe_cache_cpu_share if moe_cache_cpu_share is not None else 0.90
            mtp_n_max = 2 if eff_cache_mib >= 700 else 1
    elif vram_mib <= 13312:
        tier_label = "12 GB VRAM Tier"
        if ncmoe_override is not None:
            eff_ncmoe = int(ncmoe_override)
            moe_flags = ["-ncmoe", str(eff_ncmoe)]
            mtp_n_max = 2
        elif moe_cache_mib and int(moe_cache_mib) > 0:
            moe_flags = ["-cmoe"]
            eff_cache_mib = int(moe_cache_mib)
            eff_cpu_share = moe_cache_cpu_share if moe_cache_cpu_share is not None else 0.90
            mtp_n_max = 2
        else:
            eff_ncmoe = 12
            moe_flags = ["-ncmoe", "12"]
            mtp_n_max = 2
    else:
        tier_label = "16+ GB VRAM Tier"
        moe_flags = []
        eff_cache_mib = max(0, int(moe_cache_mib)) if moe_cache_mib else 0
        eff_cpu_share = (moe_cache_cpu_share if moe_cache_cpu_share is not None else 0.90) if eff_cache_mib > 0 else None
        mtp_n_max = 3

    if mtp_n_max_override is not None:
        mtp_n_max = max(0, int(mtp_n_max_override))
    if eff_cache_mib > 0 and moe_flags and moe_flags[0] == "-ncmoe":
        # `--moe-cache-mib` pairs with `-cmoe` in llama.cpp hybrid caching
        moe_flags = ["-cmoe"]
        eff_ncmoe = None

    eff_mtp = mtp_n_max if enable_mtp else 0
    if eff_cache_mib > 0:
        tier = (
            f"{tier_label} (CPU-MoE + {eff_cache_mib} MiB Cache @ share={eff_cpu_share:.2f} "
            f"+ {kv_type.upper()} KV + MTP n_max={eff_mtp})"
        )
    elif eff_ncmoe is not None:
        tier = f"{tier_label} (Static -ncmoe {eff_ncmoe} + {kv_type.upper()} KV + MTP n_max={eff_mtp})"
    elif moe_flags == ["-cmoe"]:
        tier = f"{tier_label} (Full CPU-MoE + {ctx // 1024}K {kv_type.upper()} KV + Lossless MTP n_max={eff_mtp})"
    else:
        tier = f"{tier_label} (Full GPU MoE + {kv_type.upper()} KV + MTP n_max={eff_mtp})"

    b_size, ub_size = batch_sizes_for_vram(vram_mib)
    flags = [
        "-ngl", "99",
        *moe_flags,
        "-lzm", "auto",
        "-fa", "on",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "-c", str(ctx),
        "-b", b_size,
        "-ub", ub_size,
    ]
    if eff_cache_mib > 0:
        flags.extend(["--moe-cache-mib", str(eff_cache_mib)])
        if eff_cpu_share is not None:
            flags.extend(["--moe-cache-cpu-share", f"{eff_cpu_share:.2f}"])
    if enable_mtp and mtp_n_max > 0:
        flags.extend([
            "--spec-type", "draft-mtp",
            "-ctkd", kv_type,
            "-ctvd", kv_type,
            "--spec-draft-n-max", str(mtp_n_max),
        ])

    return {
        "tier": tier,
        "kv_type": kv_type,
        "moe_cache_mib": eff_cache_mib,
        "moe_cache_cpu_share": eff_cpu_share,
        "ncmoe": eff_ncmoe,
        "mtp_n_max": eff_mtp,
        "flags": flags,
    }


def find_llama_server(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and os.path.isfile(explicit):
        return explicit
    found = shutil.which("llama-server")
    if found:
        return found
    env_bin = os.environ.get("SUBMOE_LLAMA_SERVER")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for cand in (
        "./llama-server",
        "./build/bin/llama-server",
        os.path.expanduser("~/llama.cpp/build/bin/llama-server"),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def build_llama_command(
    vram_mib: float,
    model: Optional[str] = None,
    hf_repo: Optional[str] = None,
    llama_server: Optional[str] = None,
    ctx: int = 131072,
    threads: Optional[int] = None,
    dev: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    enable_mtp: bool = True,
    moe_cache_mib: Optional[int] = None,
    moe_cache_cpu_share: Optional[float] = None,
    mtp_n_max_override: Optional[int] = None,
    ncmoe_override: Optional[int] = None,
) -> Tuple[List[str], Dict[str, object], str]:
    """Builds the auto-tuned llama-server command for either a local GGUF path or a HF repo."""
    if bool(model) == bool(hf_repo):
        raise ValueError("Provide exactly one of `model` or `hf_repo`.")
    prof = select_llama_profile(
        vram_mib,
        ctx=ctx,
        enable_mtp=enable_mtp,
        moe_cache_mib=moe_cache_mib,
        moe_cache_cpu_share=moe_cache_cpu_share,
        mtp_n_max_override=mtp_n_max_override,
        ncmoe_override=ncmoe_override,
    )
    bin_path = find_llama_server(llama_server) or "llama-server"
    n_threads = threads if threads is not None else max(4, min(8, (os.cpu_count() or 6) // 2))
    cmd: List[str] = [bin_path]
    if hf_repo:
        cmd.extend(["-hf", hf_repo])
    else:
        cmd.extend(["-m", str(model)])
    if dev:
        cmd.extend(["-dev", dev])
    cmd.extend(prof["flags"])
    cmd.extend(["-t", str(n_threads), "--host", host, "--port", str(port), "--alias", "qwen4-35b-a3b"])
    return cmd, prof, bin_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-tuned 128K llama-server launcher for MoE GGUF models")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", "-m", default=None, help="Path to MoE GGUF (shard 1 if split)")
    src.add_argument("--hf", default=None, help="Hugging Face repo (e.g. kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF)")
    parser.add_argument("--llama-server", default=None, help="Path to llama-server binary (auto-detected)")
    parser.add_argument("--vram-gb", type=float, default=None, help="Override GPU VRAM in GB")
    parser.add_argument("--ram-gb", type=float, default=None, help="Override host system RAM in GB (for shard-2 tip)")
    parser.add_argument("--ctx", type=int, default=131072, help="Context length (default: 131072 = 128K)")
    parser.add_argument("--threads", "-t", type=int, default=max(4, min(8, (os.cpu_count() or 6) // 2)), help="Physical CPU threads (default: physical cores, capped 4-8)")
    parser.add_argument("--dev", default=None, help="Optional llama.cpp device flag (e.g. Vulkan1, CUDA0)")
    parser.add_argument("--skip-tau", type=float, default=0.0, help="Optional SUBMOE_SKIP_TAU for patched libggml-cpu.so (recommended: 0.10)")
    parser.add_argument("--moe-cache-mib", type=int, default=None, help="Override --moe-cache-mib (0 disables cache)")
    parser.add_argument("--moe-cache-cpu-share", type=float, default=None, help="Override --moe-cache-cpu-share (default 0.90 when cache enabled)")
    parser.add_argument("--mtp-n-max", type=int, default=None, help="Override --spec-draft-n-max")
    parser.add_argument("--auto-tune", action="store_true", help="Empirically tune cache size, cpu-share & MTP n_max (~45-90s once, cached)")
    parser.add_argument("--retune", action="store_true", help="Force re-running --auto-tune even if a cached entry exists")
    parser.add_argument("--workload", choices=["balanced", "code", "prose"], default="balanced", help="Scoring target for --auto-tune (default: balanced)")
    parser.add_argument("--autotune-cache", default=DEFAULT_AUTOTUNE_CACHE, help="Path to persistent auto-tune JSON cache")
    parser.add_argument("--port", type=int, default=8080, help="HTTP server port")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--no-mtp", action="store_true", help="Disable built-in MTP speculative decoding")
    parser.add_argument("--dry-run", action="store_true", help="Print tuned command without launching")
    args = parser.parse_args()

    smi_name, smi_mib = detect_nvidia_smi()
    vram_mib = (args.vram_gb * 1024.0) if args.vram_gb is not None else (smi_mib or 4096.0)
    ram_gib = args.ram_gb if args.ram_gb is not None else detect_system_ram_gib()
    shard2_rec = recommend_shard2_for_ram(ram_gib)
    bin_path = find_llama_server(args.llama_server) or "llama-server"

    cache_mib = args.moe_cache_mib
    cpu_share = args.moe_cache_cpu_share
    mtp_override = args.mtp_n_max
    ncmoe_override: Optional[int] = None
    enable_mtp = not args.no_mtp
    tune_source = "instant-profile"

    if args.auto_tune:
        key = make_autotune_key(smi_name, str(args.hf or args.model), args.ctx, args.skip_tau, args.workload, ub_size=int(batch_sizes_for_vram(vram_mib)[1]))
        cached = {} if args.retune else load_autotune_cache(args.autotune_cache)
        if key in cached and not args.retune:
            entry = cached[key]
            tune_source = f"autotune-cache ({args.autotune_cache})"
            print(f"Auto-Tune    : Loaded cached result for {key}")
        else:
            if not os.path.isfile(bin_path) and shutil.which(bin_path) is None:
                raise SystemExit(f"Error: llama-server binary not found ({bin_path}). Pass --llama-server /path/to/llama-server.")
            entry = autotune_llama_server(
                bin_path=bin_path,
                vram_mib=vram_mib,
                model=args.model,
                hf_repo=args.hf,
                dev=args.dev,
                ctx=args.ctx,
                threads=args.threads,
                skip_tau=args.skip_tau,
                enable_mtp=enable_mtp,
                workload=args.workload,
                gpu_name=smi_name,
                cache_path=args.autotune_cache,
            )
            tune_source = f"autotune-fresh ({args.autotune_cache})"
        if cache_mib is None:
            cache_mib = int(entry.get("moe_cache_mib", 0))
        if cpu_share is None and entry.get("moe_cache_cpu_share") is not None:
            cpu_share = float(entry["moe_cache_cpu_share"])
        if entry.get("ncmoe") is not None and cache_mib == 0:
            ncmoe_override = int(entry["ncmoe"])
        if mtp_override is None:
            mtp_override = int(entry.get("mtp_n_max", 0))
        if not entry.get("mtp_supported", True):
            enable_mtp = False

    cmd, prof, bin_path = build_llama_command(
        vram_mib=vram_mib,
        model=args.model,
        hf_repo=args.hf,
        llama_server=args.llama_server,
        ctx=args.ctx,
        threads=args.threads,
        dev=args.dev,
        host=args.host,
        port=args.port,
        enable_mtp=enable_mtp,
        moe_cache_mib=cache_mib,
        moe_cache_cpu_share=cpu_share,
        mtp_n_max_override=mtp_override,
        ncmoe_override=ncmoe_override,
    )

    print(f"GPU Detected : {smi_name or 'Unknown'} ({vram_mib/1024.0:.1f} GB VRAM)")
    print(f"RAM Detected : {f'{ram_gib:.1f} GB' if ram_gib is not None else 'Unknown'}")
    print(f"Shard-2 Tip  : {shard2_rec['shard2_quant']} (~{shard2_rec['total_gb']} GB total) — {shard2_rec['reason']}")
    print(f"Tuning Mode  : {tune_source}")
    print(f"Profile      : {prof['tier']}")
    if smi_name and ("nvidia" in smi_name.lower() or "rtx" in smi_name.lower() or "gtx" in smi_name.lower()):
        print("Tip (NVIDIA) : Use a CUDA-enabled llama-server build (NOT Vulkan) — +42%-51% faster 128K decode on 4 GB laptops!")
    if args.skip_tau > 0:
        print(f"Skip Env     : SUBMOE_SKIP_TAU={args.skip_tau:.2f} (requires patched libggml-cpu.so)")
    print(f"Command      : {' '.join(cmd)}")
    if args.dry_run:
        return

    if not os.path.isfile(bin_path) and shutil.which(bin_path) is None:
        raise SystemExit(f"Error: llama-server binary not found ({bin_path}). Pass --llama-server /path/to/llama-server.")

    env = dict(os.environ)
    bin_dir = os.path.dirname(os.path.abspath(bin_path))
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    if args.skip_tau > 0:
        env["SUBMOE_SKIP_TAU"] = str(args.skip_tau)
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
