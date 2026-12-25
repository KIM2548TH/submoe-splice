"""
1-Command Auto-Tuned Local 128K Launcher (`submoe-serve`) for MoE GGUF Models.

Two-layer automatic tuning:
  1. Instant Auto-Profile (0s):
       - Prevents 256 MiB MTP draft KV OOM on 4 GB GPUs via `-ctkd q4_0 -ctvd q4_0`
       - 4 GB VRAM: `--moe-cache-mib` + `--moe-cache-cpu-share 0.90` up to 64K context. At 124K there is no room for a
         cache, so the free VRAM goes to `-ub 1024`, which reads prompts twice as fast (Exp 56, RTX 3050 Ti laptop:
         a real 120K-token prompt at 480 tok/s, then 37-38 tok/s)
       - Scales `MTP n_max` automatically with cache headroom (`1` when cache < 700 MiB,
         `2` when cache >= 700 MiB, `3` on 16+ GB full-GPU residency)
  2. Model-Agnostic Empirical `--auto-tune` (a few minutes once, cached in ~/.cache/submoe/autotune.json):
       - Probe 0 measures actual free VRAM after loading the model & KV cache (works for ANY MoE)
         and auto-falls back if the model does not support built-in MTP
       - Sweeps `--moe-cache-cpu-share` against `-cmoe` baseline (never forces cache if slower)
       - On CUDA builds with enough RAM, also tries `-lm none` with a CPU share of 0: the card then looks up its own
         expert cache instead of asking the CPU in every layer (Exp 50: +10 % on a GTX 1660 SUPER)
       - AMD and Intel cards: size and free memory come from `llama-server --list-devices`
       - 16+ GB cards are tuned with the whole model on the card, the way they are launched
       - Sweeps `MTP n_max` (1 / 2 / 3) using workload-aware scoring (`balanced` geometric mean,
         `code`, or `prose`)
       - Never auto-tunes quality-affecting `--skip-tau` (kept explicitly user-controlled)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import socket
import struct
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
    backend: Optional[str] = None,
) -> str:
    """Builds a stable cache key tying tuning results to GPU, backend, model file (+size), ctx, tau, workload, and ubatch.

    `p=3` is the version of the tuner: results of versions that did not try the in-graph mode are not reused.
    """
    size_tag = ""
    if os.path.isfile(model_or_hf):
        try:
            size_tag = f":sz={os.path.getsize(model_or_hf)}"
        except OSError:
            size_tag = ""
    gpu_tag = (gpu_name or "unknown").strip().lower().replace(" ", "_")
    model_tag = os.path.basename(model_or_hf) if os.path.isfile(model_or_hf) else model_or_hf
    return f"gpu={gpu_tag}|model={model_tag}{size_tag}|ctx={int(ctx)}|tau={skip_tau:.2f}|wl={workload}|ub={int(ub_size)}|be={(backend or 'unknown').lower()}|p=3"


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


def _windows_memory_mib() -> Optional[Tuple[int, int]]:
    """(total, available) RAM in MiB from the Windows API."""
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "total_page", "avail_page", "total_virt", "avail_virt", "avail_ext")
            ]

        st = Status(length=ctypes.sizeof(Status))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        return int(st.total >> 20), int(st.avail >> 20)
    except (AttributeError, OSError):
        return None


def available_ram_mib() -> Optional[int]:
    """RAM that programs can still use, in MiB (Linux and Windows); None if unknown."""
    if os.name == "nt":
        mem = _windows_memory_mib()
        return mem[1] if mem else None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def moe_expert_mib(model_path: Optional[str]) -> Optional[int]:
    """Size of all expert tensors of a GGUF, over all its parts, in MiB; None if the file cannot be read."""
    if not model_path or not os.path.isfile(model_path):
        return None
    from .gguf_tensor_splicer import parse_gguf_header_raw

    m = re.match(r"(.*-)\d{5}(-of-(\d{5})\.gguf)$", model_path)
    parts = [f"{m[1]}{i:05d}{m[2]}" for i in range(1, int(m[3]) + 1)] if m else [model_path]
    total = 0
    try:
        for part in parts:
            total += sum(t.nbytes for name, t in parse_gguf_header_raw(part).tensors.items() if "_exps" in name)
    except (OSError, ValueError, KeyError, struct.error):
        return None
    return total >> 20


def can_pin_experts(expert_mib: Optional[int], ram_mib: Optional[int]) -> bool:
    """Same rule as llama.cpp's `--moe-cache-fit`: the experts and 4 GiB more must fit in the available RAM."""
    return bool(expert_mib) and ram_mib is not None and expert_mib + 4096 <= ram_mib


def detect_system_ram_gib() -> Optional[float]:
    """Detects total host system RAM in GiB (Linux /proc/meminfo, the Windows API, or POSIX sysconf)."""
    if os.name == "nt":
        mem = _windows_memory_mib()
        return round(mem[0] / 1024.0, 1) if mem else None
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


def parse_llama_devices(text: str) -> List[Dict[str, object]]:
    """Reads `llama-server --list-devices`: id, name, total_mib, free_mib. Works for every vendor."""
    rows = re.findall(r"^\s+(\w+): (.+) \((\d+) MiB, (\d+) MiB free\)\s*$", text, re.M)
    return [{"id": i, "name": n, "total_mib": int(t), "free_mib": int(f)} for i, n, t, f in rows]


def list_llama_devices(bin_path: str) -> List[Dict[str, object]]:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{os.path.dirname(os.path.abspath(bin_path))}:{env.get('LD_LIBRARY_PATH', '')}"
    try:
        r = subprocess.run([bin_path, "--list-devices"], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_llama_devices(r.stdout.decode("utf-8", errors="replace"))


def is_integrated_gpu(name: str) -> bool:
    """Graphics inside the CPU. They report shared system RAM as their own, often more than a real card has."""
    return bool(re.search(r"Processor|llvmpipe|UHD|HD Graphics|Iris|Radeon(\(TM\))?( Vega( \d+)?)? Graphics|Radeon(\(TM\))? \d{3}M\b", name))


def pick_gpu(devices: List[Dict[str, object]], dev: Optional[str] = None) -> Optional[Dict[str, object]]:
    """The device the user named with `--dev`, else the first real card, else the first device."""
    if dev:
        first = dev.split(",")[0].strip().lower()
        return next((d for d in devices if str(d["id"]).lower() == first), None)
    return next((d for d in devices if not is_integrated_gpu(str(d["name"]))), devices[0] if devices else None)


def detect_gpu(bin_path: str, dev: Optional[str] = None) -> Dict[str, object]:
    """Card to use: name, total_mib, backend (CUDA, Vulkan, ROCm, ...) and which tool reports its memory.

    nvidia-smi stays first on NVIDIA: on Windows, CUDA and Vulkan report free memory without what other programs use.
    """
    smi_name, smi_mib = detect_nvidia_smi()
    d = pick_gpu(list_llama_devices(bin_path), dev)
    backend = re.sub(r"\d+$", "", str(d["id"]) if d else (dev or "").split(",")[0].strip()) or None
    smi_fits = smi_mib is not None and (d is None or ("nvidia" in str(d["name"]).lower() and str(d["id"]).endswith("0")))
    if smi_fits:
        return {"name": smi_name, "total_mib": smi_mib, "backend": backend, "source": "nvidia-smi"}
    if d:
        return {"name": d["name"], "total_mib": d["total_mib"], "backend": backend, "source": "llama-server"}
    return {"name": None, "total_mib": None, "backend": backend, "source": None}


def gpu_free_mib(bin_path: str, dev: Optional[str], gpu: Optional[Dict[str, object]]) -> Optional[int]:
    if gpu is None or gpu.get("source") != "llama-server":
        return detect_gpu_free_vram_mib()
    d = pick_gpu(list_llama_devices(bin_path), dev)
    return int(d["free_mib"]) if d else None


def autotune_cache_mib(
    free_mib: Optional[int], total_mib: Optional[float], vram_mib: float, table_mib: int, trusted: bool = True,
) -> int:
    """Expert cache that fits next to the loaded model, keeping 250 MiB free.

    `vram_mib` below `total_mib` (`--vram-gb`) counts the difference as used. If the free memory is unknown, use the size
    of the instant profile; if it may miss what other programs use (not `trusted`), never go above that size.
    """
    if free_mib is None:
        return table_mib
    cache = ((int(free_mib) - max(0, int((total_mib or vram_mib) - vram_mib)) - 250) // 50) * 50
    if not trusted:
        cache = min(cache, table_mib)
    return cache if cache >= 150 else 0


def batch_sizes_for_vram(vram_mib: float, ctx: int = 0, cache_mib: int = 0) -> Tuple[str, str]:
    """Returns (`-b`, `-ub`) for a card of this size.

    With experts in RAM every ubatch streams them to the GPU once, so a larger ubatch reads prompts faster but its
    buffers take VRAM from the expert cache. Measured on 6 GB (Exp 48) and on 4 GB at 64K and 124K (Exp 56); 8 GB and
    up are not measured yet.
    """
    if vram_mib <= 4608:
        if ctx >= 98304:
            return ("512", "256") if cache_mib > 0 else ("1024", "1024")
        return ("512", "512") if ctx >= 49152 else ("512", "256")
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
    load_mode: Optional[str] = None,
    gpu: Optional[Dict[str, object]] = None,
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
        moe_mode_flags = ["-ncmoe", str(ncmoe)] if ncmoe > 0 else []
    else:
        moe_mode_flags = ["-cmoe"]
    if load_mode:
        moe_mode_flags += ["-lm", load_mode]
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
                    with open(log_path, "r", encoding="utf-8", errors="replace") as log:
                        why = [ln.strip() for ln in log if re.search(r"error|failed", ln, re.I)][:2]
                    raise RuntimeError(f"llama-server exited rc={proc.returncode}" + "".join(f"\n  {ln}" for ln in why))
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=1):
                        break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError("llama-server health check timed out")

            if measure_free_vram:
                _post_chat_tps(url, vram_probe_prompt(int(ub_size)), 16)
                free_mib = gpu_free_mib(bin_path, dev, gpu)
            else:
                free_mib = None
            if warmup_code_tokens > 0:
                _post_chat_tps(url, AUTOTUNE_PROMPTS["code"], warmup_code_tokens)
            if warmup_prose_tokens > 0:
                _post_chat_tps(url, AUTOTUNE_PROMPTS["prose"], warmup_prose_tokens)
            code_tps = _post_chat_tps(url, AUTOTUNE_PROMPTS["code"], eval_tokens)
            prose_tps = _post_chat_tps(url, AUTOTUNE_PROMPTS["prose"], eval_tokens)
            with open(log_path, "r", encoding="utf-8", errors="replace") as log:
                loaded = re.search(r"loading model '([^']+)'", log.read())
            return {
                "ok": True,
                "model_path": loaded[1] if loaded else None,
                "load_mode": load_mode,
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
                "load_mode": load_mode,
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
    gpu: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Model-agnostic empirical auto-tuner for hybrid CPU/GPU MoE serving:
      0. Loads the model the plain way (all on the card for 16+ GB, else `-cmoe`), measures free VRAM + checks MTP support.
      1. Sweeps the expert cache: `--moe-cache-cpu-share`, and on CUDA the in-graph mode (`-lm none`, share 0).
      2. Sweeps `MTP n_max` (1 / 2 / 3) with the winning configuration.
      3. Persists winning entry atomically to `cache_path`.
    `gpu` is the result of `detect_gpu`.
    """
    n_threads = threads if threads is not None else max(4, min(8, (os.cpu_count() or 6) // 2))
    kv_q4 = vram_mib < 10000 or ctx >= 65536
    kv_type = "q4_0" if kv_q4 else "q8_0"
    b_size, ub_size = batch_sizes_for_vram(vram_mib, ctx)
    gpu = gpu or {}
    probes: List[Dict[str, object]] = []

    def probe(label: str, cache_mib: int = 0, cpu_share: Optional[float] = None, ncmoe: Optional[int] = None,
              load_mode: Optional[str] = None, n_max: int = 1, free: bool = False) -> Dict[str, object]:
        w_code, w_prose = recommended_warmup_tokens(cache_mib, cpu_share)
        print(f"[auto-tune] {label} ...", flush=True)
        r = _run_probe(
            bin_path, model, hf_repo, dev, ctx, n_threads, kv_type, b_size, ub_size,
            skip_tau, cache_mib=cache_mib, cpu_share=cpu_share, enable_mtp=n_max > 0, mtp_n_max=n_max,
            warmup_code_tokens=w_code, warmup_prose_tokens=w_prose, eval_tokens=160,
            measure_free_vram=free, ncmoe=ncmoe, load_mode=load_mode, gpu=gpu,
        )
        r = {**r, "cache_mib": cache_mib, "cpu_share": cpu_share, "ncmoe": ncmoe, "load_mode": load_mode, "mtp_n_max": n_max}
        if r["ok"]:
            r["score"] = round(score_workload_tps(float(r["code_tps"]), float(r["prose_tps"]), workload), 2)
            print(f"[auto-tune]   code={r['code_tps']} prose={r['prose_tps']} score={r['score']}", flush=True)
        else:
            print(f"[auto-tune]   failed: {r.get('error')}", flush=True)
        probes.append(r)
        return r

    # Probe 0: baseline + full-batch prefill scratch + live free VRAM + MTP support detection
    n1 = 1 if enable_mtp else 0
    placements = [(0, "whole model on the card")] if vram_mib > 13312 else []
    placements.append((None, "experts in RAM (-cmoe)"))
    best: Dict[str, object] = {"ok": False}
    for ncmoe, what in placements:
        for n in dict.fromkeys((n1, 0)):
            best = probe(f"Probe 0: {what}, {'MTP' if n else 'no MTP'}, measuring free VRAM", ncmoe=ncmoe, n_max=n, free=True)
            if best["ok"]:
                break
        if best["ok"]:
            break
    if not best["ok"]:
        raise RuntimeError(f"auto-tune baseline probe failed: {best.get('error')}")
    mtp_supported = int(best["mtp_n_max"]) > 0
    n1 = 1 if mtp_supported else 0
    free_mib = best.get("free_mib")
    all_on_card = best["ncmoe"] == 0

    def keep_faster(r: Dict[str, object]) -> None:
        nonlocal best
        if r["ok"] and float(r["score"]) > float(best["score"]):
            best = r

    if not all_on_card:
        table_mib = int(select_llama_profile(vram_mib, ctx=ctx)["moe_cache_mib"])
        # Windows gives each program its own memory budget, which leaves out what other programs use.
        trusted = gpu.get("source") != "llama-server" or os.name != "nt"
        auto_cache_mib = autotune_cache_mib(
            free_mib if isinstance(free_mib, int) else None, gpu.get("total_mib"), vram_mib, table_mib, trusted,
        )
        if vram_mib <= 4608 and table_mib == 0:
            auto_cache_mib = 0  # Room that looks free here is needed later, see select_llama_profile
        print(f"[auto-tune]   free VRAM {free_mib} MiB -> expert cache {auto_cache_mib} MiB", flush=True)

        # Step 1a: static layer split. On 6 GB the cache won every time it was measured, so only try it without a cache there.
        if 6656 < vram_mib <= 13312 or (4608 < vram_mib and auto_cache_mib == 0):
            cand_ncmoe = 34 if vram_mib <= 6656 else (24 if vram_mib <= 9216 else 12)
            keep_faster(probe(f"Step 1a: static layer-split -ncmoe {cand_ncmoe}", ncmoe=cand_ncmoe, n_max=n1))

        # Step 1b: expert cache (keep -cmoe or -ncmoe if it beats every cache config)
        if auto_cache_mib > 0:
            def cache_probe(share: float, lm: Optional[str] = None) -> Dict[str, object]:
                r = probe(f"Step 1b: cache={auto_cache_mib} MiB, cpu-share={share:.2f}{', -lm ' + lm if lm else ''}",
                          cache_mib=auto_cache_mib, cpu_share=share, load_mode=lm, n_max=n1)
                keep_faster(r)
                return r

            in_graph: Dict[str, object] = {"ok": False}
            if gpu.get("backend") == "CUDA":
                if can_pin_experts(moe_expert_mib(model or best.get("model_path")), available_ram_mib()):
                    in_graph = cache_probe(0.0, "none")
                else:
                    print("[auto-tune]   skipping -lm none: needs free RAM for all experts plus 4 GiB", flush=True)
            r90 = cache_probe(0.90)
            clear = in_graph["ok"] and (not r90["ok"] or float(in_graph["score"]) > 1.05 * float(r90["score"]))
            if not clear:
                cache_probe(0.95)
                cache_probe(0.80)

    # Step 2: MTP n_max sweep with the winning placement
    if mtp_supported:
        base = dict(best)
        for n_max in (2, 3):
            r = probe(
                f"Step 2: MTP n_max={n_max}", cache_mib=int(base["cache_mib"]), cpu_share=base["cpu_share"],
                ncmoe=base["ncmoe"], load_mode=base["load_mode"], n_max=n_max,
            )
            keep_faster(r)
            if best is not r:  # two words did not help, so three will not either
                break

    key = make_autotune_key(gpu_name, str(hf_repo or model), ctx, skip_tau, workload, ub_size=int(ub_size), backend=gpu.get("backend"))
    entry: Dict[str, object] = {
        "probe_protocol": "full_batch_vram+adaptive_steady_state_v3",
        "moe_cache_mib": int(best["cache_mib"]),
        "moe_cache_cpu_share": best["cpu_share"],
        "load_mode": best["load_mode"],
        "ncmoe": best["ncmoe"],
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
        f"cpu-share={entry['moe_cache_cpu_share']}, load-mode={entry['load_mode'] or 'default'}, ncmoe={entry['ncmoe']}, "
        f"mtp_n_max={entry['mtp_n_max']} (code={entry['code_tps']}, prose={entry['prose_tps']}, score={entry['score']})",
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
    load_mode: Optional[str] = None,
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
                eff_cache_mib = 0  # Exp 56: a 300 or 350 MiB cache ran out of VRAM every time; -ub 1024 uses the room better
            elif ctx >= 49152:
                eff_cache_mib = 700
            else:
                eff_cache_mib = 900
        else:
            eff_cache_mib = max(0, int(moe_cache_mib))
        eff_cpu_share = (moe_cache_cpu_share if moe_cache_cpu_share is not None else 0.90) if eff_cache_mib > 0 else None
        mtp_n_max = 2 if eff_cache_mib >= 700 and ctx < 49152 else 1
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
            mtp_n_max = 1  # not measured on 8 GB; two words crash on some CUDA PCs (llama.cpp issue 33673)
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
        moe_flags = ["-cmoe"] if moe_cache_mib else []  # a cache only makes sense for experts in RAM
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

    b_size, ub_size = batch_sizes_for_vram(vram_mib, ctx, eff_cache_mib)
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
    if load_mode:
        flags.extend(["-lm", load_mode])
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
        "load_mode": load_mode,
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
    load_mode: Optional[str] = None,
    parallel: int = 1,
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
        load_mode=load_mode,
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
    # One user, like the auto-tune probes. Left out, llama-server reserves room for several (+220 MiB at 64K, Exp 56).
    cmd.extend(["-np", str(max(1, int(parallel)))])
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
    parser.add_argument("--load-mode", default=None, help="Override -lm. 'none' keeps the experts in RAM; on CUDA use it with --moe-cache-cpu-share 0")
    parser.add_argument("--mtp-n-max", type=int, default=None, help="Override --spec-draft-n-max")
    parser.add_argument("--auto-tune", action="store_true", help="Empirically tune cache size, cpu-share & MTP n_max (a few minutes once, cached)")
    parser.add_argument("--retune", action="store_true", help="Force re-running --auto-tune even if a cached entry exists")
    parser.add_argument("--workload", choices=["balanced", "code", "prose"], default="balanced", help="Scoring target for --auto-tune (default: balanced)")
    parser.add_argument("--autotune-cache", default=DEFAULT_AUTOTUNE_CACHE, help="Path to persistent auto-tune JSON cache")
    parser.add_argument("--parallel", type=int, default=1, help="Requests served at the same time (-np). Each one needs more VRAM; tuning assumes 1")
    parser.add_argument("--port", type=int, default=8080, help="HTTP server port")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--no-mtp", action="store_true", help="Disable built-in MTP speculative decoding")
    parser.add_argument("--dry-run", action="store_true", help="Print tuned command without launching")
    args = parser.parse_args()

    bin_path = find_llama_server(args.llama_server) or "llama-server"
    gpu = detect_gpu(bin_path, args.dev)
    gpu_name, backend = gpu["name"], gpu["backend"]
    is_nvidia = bool(gpu_name) and any(x in str(gpu_name).lower() for x in ("nvidia", "rtx", "gtx"))
    vram_mib = (args.vram_gb * 1024.0) if args.vram_gb is not None else float(gpu["total_mib"] or 4096.0)
    ram_gib = args.ram_gb if args.ram_gb is not None else detect_system_ram_gib()
    shard2_rec = recommend_shard2_for_ram(ram_gib)

    cache_mib = args.moe_cache_mib
    cpu_share = args.moe_cache_cpu_share
    mtp_override = args.mtp_n_max
    load_mode = args.load_mode
    ncmoe_override: Optional[int] = None
    enable_mtp = not args.no_mtp
    tune_source = "instant-profile"

    if args.auto_tune:
        key = make_autotune_key(gpu_name, str(args.hf or args.model), args.ctx, args.skip_tau, args.workload, ub_size=int(batch_sizes_for_vram(vram_mib, args.ctx)[1]), backend=backend)
        cached = {} if args.retune else load_autotune_cache(args.autotune_cache)
        if key in cached and not args.retune:
            entry = cached[key]
            tune_source = f"autotune-cache ({args.autotune_cache})"
            print(f"Auto-Tune    : Loaded cached result for {key}")
        else:
            if not os.path.isfile(bin_path) and shutil.which(bin_path) is None:
                raise SystemExit(f"Error: llama-server binary not found ({bin_path}). Pass --llama-server /path/to/llama-server.")
            try:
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
                    gpu_name=gpu_name,
                    cache_path=args.autotune_cache,
                    gpu=gpu,
                )
            except RuntimeError as e:
                raise SystemExit(f"Error: {e}")
            tune_source = f"autotune-fresh ({args.autotune_cache})"
        if cache_mib is None:
            cache_mib = int(entry.get("moe_cache_mib", 0))
        if cpu_share is None and entry.get("moe_cache_cpu_share") is not None:
            cpu_share = float(entry["moe_cache_cpu_share"])
        if load_mode is None and args.moe_cache_mib is None and args.moe_cache_cpu_share is None:
            load_mode = entry.get("load_mode")  # tuned together with the cache size and the CPU share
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
        parallel=args.parallel,
        host=args.host,
        port=args.port,
        enable_mtp=enable_mtp,
        moe_cache_mib=cache_mib,
        moe_cache_cpu_share=cpu_share,
        mtp_n_max_override=mtp_override,
        ncmoe_override=ncmoe_override,
        load_mode=load_mode,
    )

    print(f"GPU Detected : {gpu_name or 'Unknown'} ({vram_mib/1024.0:.1f} GB VRAM)")
    if gpu["total_mib"] is None and args.vram_gb is None:
        print("               No card found, so this assumes 4 GB. Pass --vram-gb with the size of your card.")
    print(f"RAM Detected : {f'{ram_gib:.1f} GB' if ram_gib is not None else 'Unknown'}")
    print(f"Shard-2 Tip  : {shard2_rec['shard2_quant']} (~{shard2_rec['total_gb']} GB total) — {shard2_rec['reason']}")
    print(f"Tuning Mode  : {tune_source}")
    print(f"Profile      : {prof['tier']}")
    if is_nvidia and backend != "CUDA":
        print("Tip (NVIDIA) : Use a CUDA-enabled llama-server build (NOT Vulkan) — +42%-51% faster 128K decode on 4 GB laptops!")
    if is_nvidia and backend == "CUDA" and prof["moe_cache_mib"] and not args.auto_tune:
        print("Tip (NVIDIA) : --auto-tune also tries -lm none, which was 10 % faster on a GTX 1660 SUPER")
    if is_nvidia and backend != "Vulkan" and int(prof["mtp_n_max"]) >= 2:
        print("Note         : some NVIDIA PCs crash when MTP guesses 2 or more words (llama.cpp issue 33673). If yours does, add --mtp-n-max 1")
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
