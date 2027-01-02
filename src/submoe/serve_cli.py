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

# Inkling-2-Mini (24 physical -> 48 effective via 3x Loop Core L6..L17):
# Spill single-pass outer layers FIRST (0..5, 18..23); only touch loop-core edges on <8 GB cards.
INKLING_OFFLOAD_ORDER: Tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23,
    17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6,
)
_GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _gguf_skip_val(f, vtype: int) -> Optional[str]:
    """Reads a GGUF string (vtype=8) or skips any other metadata value."""
    if vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[elem_type] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _gguf_skip_val(f, elem_type)
        return None
    sz = _GGUF_SCALAR_SIZES.get(vtype)
    if sz is None:
        raise ValueError(f"Unknown GGUF metadata type {vtype}")
    f.seek(sz, os.SEEK_CUR)
    return None


def detect_gguf_architecture(model_path: Optional[str]) -> Optional[str]:
    """Reads `general.architecture` from a local GGUF header (fast O(1) prefix read)."""
    if not model_path or not os.path.isfile(model_path):
        return None
    try:
        with open(model_path, "rb") as f:
            hdr = f.read(24)
            if len(hdr) < 24 or hdr[:4] != b"GGUF":
                return None
            _ver, _n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:24])
            for _ in range(min(n_kv, 256)):
                klen = struct.unpack("<Q", f.read(8))[0]
                key = f.read(klen).decode("utf-8", errors="replace")
                vtype = struct.unpack("<I", f.read(4))[0]
                val = _gguf_skip_val(f, vtype)
                if key == "general.architecture" and isinstance(val, str):
                    return val.strip().lower()
    except (OSError, ValueError, struct.error):
        return None
    return None


def hf_model_args(ref: str) -> List[str]:
    """llama-server flags for `user/repo`, `user/repo:tag` or `user/repo:file.gguf`. llama-server itself rejects a file name after the colon."""
    repo, _, tail = ref.partition(":")
    if tail.lower().endswith(".gguf"):
        return ["-hf", repo, "--hf-file", tail]
    return ["-hf", ref]


def is_inkling_loop_model(model: Optional[str] = None, hf_repo: Optional[str] = None) -> bool:
    """Returns True for Inkling-2-Mini / SubMoE-Loop (`inkling2loop`) models."""
    arch = detect_gguf_architecture(model)
    if arch:
        return "inkling" in arch
    ref = f"{model or ''} {hf_repo or ''}".lower()
    return ("inkling" in ref) or ("submoe-loop" in ref)


INKLING_OUTER_EXPERT_MIB = 3200  # experts of the 12 layers outside the loop, half of the file's expert data
INKLING_V1_MODEL_MIB = 7977625024 / (1024.0 * 1024.0)  # SubMoE-Inkling-v1.gguf (~7608.1 MiB)
_INKLING_NON_EXPERT_MIB = 1220.0  # embd + output + 24x attn/norms/shared experts/routers


def estimate_inkling_model_mib(
    model_path: Optional[str] = None,
    hf_repo: Optional[str] = None,
    model_size_bytes: Optional[int] = None,
) -> float:
    """Returns exact local GGUF size in MiB, or infers from model/HF name when not yet downloaded."""
    if model_size_bytes is not None and model_size_bytes > 0:
        return float(model_size_bytes) / (1024.0 * 1024.0)
    if model_path and os.path.isfile(model_path):
        try:
            sz = os.path.getsize(model_path)
            if sz > 0:
                return float(sz) / (1024.0 * 1024.0)
        except OSError:
            pass
    ref = f"{model_path or ''} {hf_repo or ''}".lower()
    if "k96" in ref or "ultralite" in ref:
        return 7159600000.0 / (1024.0 * 1024.0)  # ~6827.9 MiB (7.16 GB)
    if "k104" in ref or "lite" in ref:
        return 7654300000.0 / (1024.0 * 1024.0)  # ~7299.7 MiB (7.65 GB)
    if "k108" in ref:
        return 7901700000.0 / (1024.0 * 1024.0)  # ~7535.6 MiB (7.90 GB)
    if "q2_k_xl" in ref and not any(t in ref for t in ("k96", "k104", "k108")):
        return 9140000000.0 / (1024.0 * 1024.0)  # ~8716.6 MiB (9.14 GB)
    return INKLING_V1_MODEL_MIB


def estimate_inkling_outer_expert_mib(model_mib: float) -> Tuple[float, float]:
    """Returns (outer12_total_mib, conservative_per_outer_layer_mib) from GGUF size."""
    expert_total = max(2400.0, float(model_mib) - _INKLING_NON_EXPERT_MIB)
    outer12_mib = 0.50 * expert_total
    per_outer_layer = 0.94 * (expert_total / 24.0)
    return outer12_mib, per_outer_layer


def inkling_kv_mib(ctx: int, kv_type: str = "q4_0") -> float:
    """KV cache footprint for Inkling-2-Mini (8 global + 40 SWA-1024 layers, 8 KV heads x 128 dim)."""
    bpe = {"q4_0": 0.5625, "q8_0": 1.0625, "f16": 2.0}.get(kv_type.lower(), 0.5625)
    return (120.0 + 16.0 * (float(ctx) / 1024.0)) * bpe


def inkling_runtime_overhead_mib(
    ctx: int, ub_size: int, is_cuda: bool, engram: bool = False, has_cache: bool = False,
) -> float:
    """Empirical compute/driver/cache-staging VRAM overhead in MiB for Inkling-2-Mini."""
    ctx_k = float(ctx) / 1024.0
    eng_mib = 15.0 if engram else 0.0
    if is_cuda:
        if has_cache:
            return 420.0 + 0.25 * float(ub_size) + (1.4 + 0.0044 * float(ub_size)) * ctx_k + eng_mib
        return 60.0 + 0.35 * float(ub_size) + 3.0 * ctx_k + eng_mib
    return 20.0 + (3.6 + 0.0125 * float(ub_size)) * ctx_k + (220.0 if has_cache else 0.0) + eng_mib


def usable_vram_mib(vram_mib: float, is_windows: bool) -> float:
    """Usable GPU VRAM after OS compositor / WDDM desktop reserve (Windows reserves ~8.2%, Linux ~160 MiB)."""
    if is_windows:
        return max(0.0, float(vram_mib) - max(450.0, 0.082 * float(vram_mib)))
    return max(0.0, float(vram_mib) - 160.0)


def vulkan_long_prompt_growth_mib(ctx: int, is_cuda: bool) -> int:
    """Extra transient Vulkan compute scratch allocated when a full-length >=64K prompt arrives vs a short probe."""
    if is_cuda or ctx < 65536:
        return 0
    ctx_k = float(ctx) / 1024.0
    return int(round(max(0.0, (ctx_k - 31.0) * 8.4) + 60.0))


def make_inkling_ot_pattern(offload_count: int) -> Optional[str]:
    """Builds a loop-aware `-ot` regex offloading `offload_count` outer layers first, preserving L6-L17 Loop Core."""
    k = max(0, min(len(INKLING_OFFLOAD_ORDER), int(offload_count)))
    if k == 0:
        return None
    layers = sorted(INKLING_OFFLOAD_ORDER[:k])
    if len(layers) == 1:
        return rf"blk\.{layers[0]}\.ffn_.*_exps=CPU"
    joined = "|".join(str(x) for x in layers)
    return rf"blk\.({joined})\.ffn_.*_exps=CPU"


def default_inkling_ctx(vram_mib: float) -> int:
    """Default context length for Inkling-2-Mini when `--ctx` is omitted: 16K on <=8 GB, 124K on >=12 GB."""
    if vram_mib >= 11264:
        return 126976
    return 16384


def inkling_placement_flags(
    use_cmoe: bool, ot_pattern: Optional[str], cache_mib: int, cpu_share: Optional[float], load_mode: Optional[str],
) -> List[str]:
    """llama-server flags for where the experts live: all in RAM (-cmoe) or some layers (-ot), with an optional cache on the card."""
    if not use_cmoe and not ot_pattern:
        return []
    out = ["-cmoe"] if use_cmoe else ["-ot", str(ot_pattern)]
    if load_mode:
        out.extend(["-lm", str(load_mode)])
    if cache_mib > 0:
        out.extend(["--moe-cache-mib", str(cache_mib)])
        if cpu_share is not None:
            out.extend(["--moe-cache-cpu-share", f"{cpu_share:.2f}"])
    return out


def llama_supports_engram(bin_path: str) -> bool:
    """Checks whether `llama-server` includes our `--engram-file` patch."""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{os.path.dirname(os.path.abspath(bin_path))}:{env.get('LD_LIBRARY_PATH', '')}"
    try:
        r = subprocess.run([bin_path, "--help"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
        return b"--engram-file" in r.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def llama_supports_engram_threshold(bin_path: str) -> bool:
    """Checks whether `llama-server` includes the v2 `--engram-gate-threshold` soft-threshold gate."""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{os.path.dirname(os.path.abspath(bin_path))}:{env.get('LD_LIBRARY_PATH', '')}"
    try:
        r = subprocess.run([bin_path, "--help"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
        return b"--engram-gate-threshold" in r.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def resolve_engram_gate_threshold(engram_file: Optional[str], gate_threshold: Optional[float]) -> Optional[float]:
    """Defaults to tau=0.15 for v3 Engram sidecars and tau=0.25 for v2 Engram sidecars unless explicitly overridden."""
    if not engram_file:
        return None
    if gate_threshold is not None:
        return float(gate_threshold)
    base = os.path.basename(str(engram_file)).lower()
    if "v3" in base:
        return 0.15
    if "v2" in base or "kl-sparse" in base or "kl_sparse" in base:
        return 0.25
    return None


def select_inkling_profile(
    vram_mib: float,
    ctx: int = 16384,
    backend: Optional[str] = None,
    engram_file: Optional[str] = None,
    engram_layer_scales: Optional[str] = None,
    engram_gate_threshold: Optional[float] = None,
    reasoning_budget: Optional[int] = None,
    os_name: Optional[str] = None,
    offload_count_override: Optional[int] = None,
    ub_override: Optional[int] = None,
    moe_cache_mib: Optional[int] = None,
    moe_cache_cpu_share: Optional[float] = None,
    load_mode: Optional[str] = None,
    use_cmoe_override: Optional[bool] = None,
    model_path: Optional[str] = None,
    hf_repo: Optional[str] = None,
    model_size_bytes: Optional[int] = None,
) -> Dict[str, object]:
    """Selects formula-driven, empirically calibrated llama.cpp flags for SubMoE-Inkling v1/v2 (4 GB–16+ GB).

    On >= 8 GB GPUs, computes GPU residency, outer-layer offload count, and outer-12 MoE cache MiB dynamically
    from actual GGUF file size + Q4_0 KV cache + compute overhead vs usable VRAM (including Windows WDDM overhead),
    handling v1 (7.98 GB), v2-K108 (7.90 GB), v2-Lite-K104 (7.65 GB), and v2-UltraLite-K96 (7.16 GB) uniformly.
    """
    is_cuda = (backend or "").strip().upper() == "CUDA"
    is_windows = (os_name or os.name) == "nt"
    kv_type = "q4_0"
    use_cmoe = False
    eff_cache_mib = 0
    eff_cpu_share: Optional[float] = None
    eff_load_mode: Optional[str] = None
    offload_count = 0
    model_mib = estimate_inkling_model_mib(model_path, hf_repo, model_size_bytes)
    outer12_mib, per_outer_layer = estimate_inkling_outer_expert_mib(model_mib)
    kv_mib = inkling_kv_mib(ctx, kv_type)
    u_vram = usable_vram_mib(vram_mib, is_windows)
    has_eng = bool(engram_file)
    # Looped layers on the card plus an expert cache for the outer ones, unless the user picks the layers or turns the cache off
    hybrid = offload_count_override is None and use_cmoe_override is not True and moe_cache_mib != 0

    if vram_mib >= 11264:
        tier_label = "12+ GB VRAM Tier (Inkling SubMoE-Loop)"
        b_size = 2048
        # Prefer -ub 1024 (+11.3% prefill) when full-GPU residency fits comfortably, else fall back cleanly
        ub_size = 1024
        for cand_ub in (1024, 512, 256):
            need = model_mib + kv_mib + inkling_runtime_overhead_mib(ctx, cand_ub, is_cuda, has_eng, has_cache=False)
            if need <= u_vram:
                offload_count, ub_size = 0, cand_ub
                break
        else:
            ub_size = 512
            need = model_mib + kv_mib + inkling_runtime_overhead_mib(ctx, ub_size, is_cuda, has_eng, has_cache=False)
            offload_count = min(len(INKLING_OFFLOAD_ORDER), max(1, math.ceil((need - u_vram) / per_outer_layer)))
    elif vram_mib >= 7680:
        tier_label = f"8 GB VRAM Tier (Inkling SubMoE-Loop, {'CUDA' if is_cuda else 'Vulkan'})"
        b_size = 2048
        # 1. Check whether 100% Full-GPU fits inside usable VRAM (e.g. UltraLite-K96 @ 16K-64K, Lite-K104 @ 16K-32K Linux, v1 @ 16K Linux)
        full_gpu_ub: Optional[int] = None
        pref_ubs = (512, 256) if (not is_windows or ctx <= 16384) else (256,)
        for cand_ub in pref_ubs:
            need_full = model_mib + kv_mib + inkling_runtime_overhead_mib(ctx, cand_ub, is_cuda, has_eng, has_cache=False)
            if need_full <= u_vram:
                full_gpu_ub = cand_ub
                break

        if full_gpu_ub is not None:
            offload_count = 0
            ub_size = full_gpu_ub
        else:
            # 2. Compute exact static outer-layer offload needed (preserving L6-L17 Loop Core)
            stat_ub = 512 if (not is_windows and is_cuda) or (is_windows and not is_cuda and ctx <= 65536) else 256
            if not is_cuda and not is_windows and ctx >= 126976:
                stat_ub = 512
            need_stat = model_mib + kv_mib + inkling_runtime_overhead_mib(ctx, stat_ub, is_cuda, has_eng, has_cache=False)
            offload_count = min(len(INKLING_OFFLOAD_ORDER), max(1, math.ceil((need_stat - u_vram) / per_outer_layer)))
            ub_size = stat_ub

            # 3. Prefer looped-core-on-GPU + outer-12 dynamic expert cache when budget allows >= 600 MiB cache
            if hybrid:
                base_loop_mib = model_mib - outer12_mib
                safety_mib = 200.0 if is_windows else 150.0
                cand_hyb_ubs = (1024, 512) if (is_cuda and ctx >= 65536) else ((512, 256) if not is_cuda else (512,))
                for hyb_ub in cand_hyb_ubs:
                    rt_cache = inkling_runtime_overhead_mib(ctx, hyb_ub, is_cuda, has_eng, has_cache=True)
                    avail_cache = u_vram - base_loop_mib - kv_mib - rt_cache - safety_mib
                    # Cap cache at outer12 size minus small slack, rounded down to 100 MiB steps
                    cm = int(min(outer12_mib - 200.0, max(0.0, avail_cache)) // 100) * 100
                    if cm >= 600:
                        offload_count, eff_cache_mib, eff_load_mode, ub_size = 12, cm, "none", hyb_ub
                        break
    elif vram_mib >= 5632:
        saved_mib = max(0.0, INKLING_V1_MODEL_MIB - model_mib)
        if is_cuda:
            tier_label = "6 GB VRAM Tier (Inkling CUDA Dynamic MoE Cache)"
            use_cmoe = True
            b_size, ub_size = 2048, 512
            if ctx <= 16384:
                base_c = 3800  # 5,580 MiB peak WDDM-safe (+35.6% vs ot10 with -lm none)
            elif ctx <= 65536:
                base_c = 3400  # 5,766 MiB peak WDDM-safe (30.6 mmap / 39.3 -lm none vs 26.7 ot12)
            else:
                base_c = 2800  # 5,878 MiB peak WDDM-safe (30.1 -lm none vs 19.5 ot15)
            eff_cache_mib = base_c + int((saved_mib * 0.5) // 100) * 100
            eff_cpu_share = 0.90
        else:
            tier_label = "6 GB VRAM Tier (Inkling Vulkan Loop-Core Pin)"
            b_size = 2048
            layer_bonus = int(saved_mib // max(180.0, per_outer_layer))
            if ctx <= 16384:
                offload_count, ub_size = max(0, 10 - layer_bonus), 512
            elif ctx <= 65536:
                base_o = 13 if is_windows else 12
                offload_count, ub_size = max(0, base_o - layer_bonus), (512 if is_windows else 256)
            else:
                base_o = 16 if is_windows else 15
                offload_count, ub_size = max(0, base_o - layer_bonus), 256
    else:
        saved_mib = max(0.0, INKLING_V1_MODEL_MIB - model_mib)
        if is_cuda:
            tier_label = "4 GB VRAM Tier (Inkling CUDA Dynamic MoE Cache)"
            use_cmoe = True
            b_size, ub_size = 1024, 512
            if ctx <= 16384:
                ub_size = 1024  # Real 3050 Ti: reads 26 % faster than 512, writes the same, 3,706 MiB
                base_c = 1650 if is_windows else 1750
            elif ctx <= 65536:
                ub_size = 1024  # Real 3050 Ti, 60K prompt: 258 read / 21.7 write at 3,774 MiB
                base_c = 1000 if is_windows else 1100
            else:
                base_c = 700 if is_windows else 800
            eff_cache_mib = base_c + int((saved_mib * 0.35) // 50) * 50
            eff_cpu_share = 0.90
        else:
            b_size = 1024
            layer_bonus = int(saved_mib // max(180.0, per_outer_layer))
            if ctx <= 16384:
                tier_label = "4 GB VRAM Tier (Inkling Vulkan Loop-Core Pin)"
                offload_count, ub_size = max(0, 16 - layer_bonus), 256
            elif ctx <= 65536:
                tier_label = "4 GB VRAM Tier (Inkling Vulkan Dynamic MoE Cache)"
                use_cmoe = True
                eff_cache_mib, eff_cpu_share, ub_size = 1200 + int((saved_mib * 0.35) // 50) * 50, 0.90, 512
            else:
                tier_label = "4 GB VRAM Tier (Inkling Vulkan CPU-MoE)"
                use_cmoe = True
                eff_cache_mib, eff_cpu_share, ub_size = 0, None, 512

    # Explicit overrides (user CLI flags or empirical --auto-tune winner)
    if offload_count_override is not None and use_cmoe_override is not True:
        use_cmoe = False
        offload_count = max(0, min(len(INKLING_OFFLOAD_ORDER), int(offload_count_override)))
        eff_cache_mib = 0
        eff_cpu_share = None
        eff_load_mode = None
    if use_cmoe_override is not None:
        use_cmoe = bool(use_cmoe_override)
    if moe_cache_mib is not None:
        if int(moe_cache_mib) > 0:
            pinned = offload_count > 0 and use_cmoe_override is not True and (offload_count_override is not None or eff_cache_mib > 0)
            use_cmoe = not pinned
            eff_cache_mib = int(moe_cache_mib)
        elif use_cmoe:
            eff_cache_mib = 0
            eff_cpu_share = None
    if load_mode is not None and (use_cmoe or eff_cache_mib > 0):
        eff_load_mode = load_mode
    if ub_override is not None:
        ub_size = max(128, int(ub_override))
        b_size = max(b_size, ub_size)

    if use_cmoe:
        offload_count = 0
    elif offload_count == 0:
        eff_cache_mib = 0
    if eff_cache_mib > 0:
        if moe_cache_cpu_share is not None:
            eff_cpu_share = float(moe_cache_cpu_share)
        elif eff_load_mode == "none":
            eff_cpu_share = 0.0
        elif eff_cpu_share is None:
            eff_cpu_share = 0.90
    else:
        eff_cpu_share = None
        if not use_cmoe:
            eff_load_mode = None
    lm_s = f", -lm {eff_load_mode}" if eff_load_mode else ""
    cache_desc = f"{eff_cache_mib} MiB Cache @ share={eff_cpu_share:.2f}{lm_s}" if eff_cache_mib > 0 else ""

    if use_cmoe:
        ot_pattern = None
        place_desc = f"CPU-MoE + {cache_desc}" if cache_desc else "Full CPU-MoE (-cmoe)"
    else:
        ot_pattern = make_inkling_ot_pattern(offload_count)
        if offload_count == 0:
            place_desc = "100% Full GPU (-ngl 99)"
        elif offload_count <= 12:
            place_desc = f"100% Loop Core L6-L17 on GPU, {offload_count} outer layer(s) in RAM"
        else:
            place_desc = f"Loop-Core Pin ({24 - offload_count} hot core layers on GPU, {offload_count} layers in RAM)"
        if cache_desc:
            place_desc += f" + {cache_desc}"

    eff_tau = resolve_engram_gate_threshold(engram_file, engram_gate_threshold)
    tau_desc = f" tau={eff_tau:.2f}" if (eff_tau is not None and eff_tau > 0.0) else ""
    eng_desc = f" + RAM Engram ({os.path.basename(engram_file)}{tau_desc})" if engram_file else ""
    tier = f"{tier_label}: {place_desc} + {ctx // 1024}K {kv_type.upper()} KV -ub {ub_size}{eng_desc}"

    flags: List[str] = [
        "-ngl", "99",
        "-fit", "off",
        "-fa", "on",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "-c", str(ctx),
        "-b", str(b_size),
        "-ub", str(ub_size),
        "--jinja",
        "--reasoning-format", "deepseek",
    ]
    if reasoning_budget is not None:
        flags.extend(["--reasoning-budget", str(int(reasoning_budget))])
    flags.extend(inkling_placement_flags(use_cmoe, ot_pattern, eff_cache_mib, eff_cpu_share, eff_load_mode))
    if engram_file:
        flags.extend(["--engram-file", str(engram_file)])
        if engram_layer_scales:
            flags.extend(["--engram-layer-scales", str(engram_layer_scales)])
        if eff_tau is not None and eff_tau > 0.0:
            flags.extend(["--engram-gate-threshold", f"{eff_tau:.4g}"])

    return {
        "model_family": "inkling2loop",
        "tier": tier,
        "kv_type": kv_type,
        "use_cmoe": use_cmoe,
        "moe_cache_mib": eff_cache_mib,
        "moe_cache_cpu_share": eff_cpu_share,
        "ncmoe": None,
        "mtp_n_max": 0,
        "load_mode": eff_load_mode,
        "offload_count": offload_count,
        "ot_pattern": ot_pattern,
        "b_size": b_size,
        "ub_size": ub_size,
        "engram_file": engram_file,
        "engram_layer_scales": engram_layer_scales,
        "engram_gate_threshold": eff_tau,
        "flags": flags,
    }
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

    `p=4` is the version of the tuner: results of older tuner versions are not reused.
    """
    size_tag = ""
    if os.path.isfile(model_or_hf):
        try:
            size_tag = f":sz={os.path.getsize(model_or_hf)}"
        except OSError:
            size_tag = ""
    gpu_tag = (gpu_name or "unknown").strip().lower().replace(" ", "_")
    model_tag = os.path.basename(model_or_hf) if os.path.isfile(model_or_hf) else model_or_hf
    return f"gpu={gpu_tag}|model={model_tag}{size_tag}|ctx={int(ctx)}|tau={skip_tau:.2f}|wl={workload}|ub={int(ub_size)}|be={(backend or 'unknown').lower()}|p=4"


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
                "10.24 GB lower RAM footprint vs Q8_0 (Exp 38: 26.64 GB vs 36.88 GB, "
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
    devices = list_llama_devices(bin_path)
    d = pick_gpu(devices, dev)
    backend = re.sub(r"\d+$", "", str(d["id"]) if d else (dev or "").split(",")[0].strip()) or None
    dev_id = str(d["id"]) if d else None
    multi_or_igpu = len(devices) > 1
    smi_fits = smi_mib is not None and (d is None or ("nvidia" in str(d["name"]).lower() and str(d["id"]).endswith("0")))
    if smi_fits:
        return {"name": smi_name, "total_mib": smi_mib, "backend": backend, "source": "nvidia-smi", "device_id": dev_id, "multi_or_igpu": multi_or_igpu}
    if d:
        return {"name": d["name"], "total_mib": d["total_mib"], "backend": backend, "source": "llama-server", "device_id": dev_id, "multi_or_igpu": multi_or_igpu}
    return {"name": None, "total_mib": None, "backend": backend, "source": None, "device_id": None, "multi_or_igpu": False}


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


# Half-second health checks before a probe gives up. With --hf the first start also downloads the model, which can take an hour.
LOAD_POLLS = 240
DOWNLOAD_POLLS = 14400


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _post_chat_metrics(url: str, prompt: str, max_tokens: int) -> Tuple[float, float]:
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
    t = body.get("timings", {})
    return float(t.get("prompt_per_second", 0.0)), float(t.get("predicted_per_second", 0.0))


def _post_chat_tps(url: str, prompt: str, max_tokens: int) -> float:
    return _post_chat_metrics(url, prompt, max_tokens)[1]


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
        cmd.extend(hf_model_args(hf_repo))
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
            for _ in range(DOWNLOAD_POLLS if hf_repo else LOAD_POLLS):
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


def _run_inkling_probe(
    bin_path: str,
    model: Optional[str],
    hf_repo: Optional[str],
    dev: Optional[str],
    ctx: int,
    threads: int,
    offload_count: int,
    b_size: int,
    ub_size: int,
    engram_file: Optional[str] = None,
    engram_layer_scales: Optional[str] = None,
    engram_gate_threshold: Optional[float] = None,
    reasoning_budget: Optional[int] = None,
    eval_tokens: int = 160,
    measure_free_vram: bool = True,
    gpu: Optional[Dict[str, object]] = None,
    use_cmoe: bool = False,
    cache_mib: int = 0,
    cpu_share: Optional[float] = None,
    load_mode: Optional[str] = None,
    warmup_code_tokens: int = 0,
    warmup_prose_tokens: int = 0,
) -> Dict[str, object]:
    port = _pick_free_port()
    url = f"http://127.0.0.1:{port}"
    cmd: List[str] = [bin_path]
    if hf_repo:
        cmd.extend(hf_model_args(hf_repo))
    else:
        cmd.extend(["-m", str(model)])
    if dev:
        cmd.extend(["-dev", dev])
    ot_pattern = None if use_cmoe else make_inkling_ot_pattern(offload_count)
    cmd.extend([
        "-ngl", "99",
        "-fit", "off",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-c", str(ctx),
        "-b", str(b_size),
        "-ub", str(ub_size),
        "-t", str(threads),
        "-np", "1",
        "--jinja",
        "--reasoning-format", "deepseek",
        "--host", "127.0.0.1",
        "--port", str(port),
    ])
    if reasoning_budget is not None:
        cmd.extend(["--reasoning-budget", str(int(reasoning_budget))])
    cmd.extend(inkling_placement_flags(use_cmoe, ot_pattern, cache_mib, cpu_share, load_mode))
    eff_tau = resolve_engram_gate_threshold(engram_file, engram_gate_threshold)
    if engram_file:
        cmd.extend(["--engram-file", str(engram_file)])
        if engram_layer_scales:
            cmd.extend(["--engram-layer-scales", str(engram_layer_scales)])
        if eff_tau is not None and eff_tau > 0.0:
            cmd.extend(["--engram-gate-threshold", f"{eff_tau:.4g}"])

    env = dict(os.environ)
    bin_dir = os.path.dirname(os.path.abspath(bin_path))
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    proc = None
    with tempfile.NamedTemporaryFile(prefix="submoe_ink_probe_", suffix=".log", delete=False) as lf:
        log_path = lf.name
        try:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=lf)
            for _ in range(DOWNLOAD_POLLS if hf_repo else LOAD_POLLS):
                if proc.poll() is not None:
                    with open(log_path, "r", encoding="utf-8", errors="replace") as log:
                        why = [ln.strip() for ln in log if re.search(r"error|failed|out of memory", ln, re.I)][:2]
                    raise RuntimeError(f"llama-server exited rc={proc.returncode}" + "".join(f"\n  {ln}" for ln in why))
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=1):
                        break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError("llama-server health check timed out")

            pp_tps = 0.0
            if measure_free_vram:
                pp_tps, _ = _post_chat_metrics(url, vram_probe_prompt(max(int(ub_size), 512)), 16)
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
                "use_cmoe": use_cmoe,
                "cache_mib": cache_mib,
                "cpu_share": cpu_share if cache_mib > 0 else None,
                "load_mode": load_mode,
                "offload_count": 0 if use_cmoe else offload_count,
                "ot_pattern": ot_pattern,
                "b_size": b_size,
                "ub_size": ub_size,
                "free_mib": free_mib,
                "pp_tps": round(pp_tps, 2),
                "code_tps": round(code_tps, 2),
                "prose_tps": round(prose_tps, 2),
            }
        except Exception as e:
            return {
                "ok": False,
                "use_cmoe": use_cmoe,
                "cache_mib": cache_mib,
                "cpu_share": cpu_share if cache_mib > 0 else None,
                "load_mode": load_mode,
                "offload_count": 0 if use_cmoe else offload_count,
                "ot_pattern": ot_pattern,
                "b_size": b_size,
                "ub_size": ub_size,
                "error": str(e),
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


def make_inkling_autotune_key(
    gpu_name: Optional[str],
    model_or_hf: str,
    ctx: int,
    workload: str = "balanced",
    backend: Optional[str] = None,
    engram_file: Optional[str] = None,
    engram_layer_scales: Optional[str] = None,
    engram_gate_threshold: Optional[float] = None,
    vram_mib: Optional[float] = None,
) -> str:
    size_tag = ""
    if os.path.isfile(model_or_hf):
        try:
            size_tag = f":sz={os.path.getsize(model_or_hf)}"
        except OSError:
            size_tag = ""
    gpu_tag = (gpu_name or "unknown").strip().lower().replace(" ", "_")
    model_tag = os.path.basename(model_or_hf) if os.path.isfile(model_or_hf) else model_or_hf
    eng_tag = os.path.basename(engram_file) if engram_file else "off"
    sc_tag = engram_layer_scales or "default"
    eff_tau = resolve_engram_gate_threshold(engram_file, engram_gate_threshold)
    tau_tag = f":t={eff_tau:.4g}" if (eff_tau is not None and eff_tau > 0.0) else ""
    v_tag = int(round(vram_mib)) if vram_mib is not None else 0
    return f"gpu={gpu_tag}|os={os.name}|v={v_tag}|model={model_tag}{size_tag}|ctx={int(ctx)}|wl={workload}|be={(backend or 'unknown').lower()}|eng={eng_tag}:{sc_tag}{tau_tag}|p=7_ink"


def autotune_inkling_server(
    bin_path: str,
    vram_mib: float,
    model: Optional[str] = None,
    hf_repo: Optional[str] = None,
    dev: Optional[str] = None,
    ctx: int = 16384,
    threads: Optional[int] = None,
    engram_file: Optional[str] = None,
    engram_layer_scales: Optional[str] = None,
    engram_gate_threshold: Optional[float] = None,
    reasoning_budget: Optional[int] = None,
    workload: str = "balanced",
    gpu_name: Optional[str] = None,
    cache_path: str = DEFAULT_AUTOTUNE_CACHE,
    gpu: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Empirical throughput hill-climbing & hybrid-cache auto-tuner for SubMoE-Inkling v1/v2 (4 GB–16+ GB).

    On >= 8 GB GPUs:
      0. Starts at the formula-driven static outer-offload placement, stepping up on OOM/load failure.
      1. Empirical hill-climbing (no brittle fixed free-VRAM cutoff!): keeps stepping outer offload UP (+1 layer)
         while measured throughput improves, automatically climbing past Windows WDDM Shared GPU Memory spill cliffs
         (e.g. 8.4 -> 56.5 -> 50.9 tok/s stops at 2 layers!). When already past the cliff, tries pulling 1–2 outer
         layers back onto GPU as long as throughput improves without spill/OOM.
      2. Tests alternate ubatch (`256 <-> 512` or `1024`) on the winning static placement.
      3. Whenever full-GPU residency did not win (`offload_count > 0`) or the formula selects a hybrid cache,
         tests looped-core-on-GPU + outer-12 dynamic expert cache (at 16K, 32K, 64K, AND 124K!), retrying a smaller
         cache step if OOM or WDDM spill degrades speed.

    On < 8 GB GPUs (4 GB & 6 GB):
      0. Loads `-cmoe` baseline (no cache) to measure real free VRAM after full-ubatch prefill and compute safe `auto_cache_mib`.
      1. Sweeps dynamic `-cmoe --moe-cache-mib` (`cpu-share=0.90`, plus `-lm none --moe-cache-cpu-share 0` on CUDA when
         available RAM can pin experts + 4 GiB).
      2. Compares against tight Loop-Core Pinning (`-ot`, which dominates on 6 GB Vulkan and 4 GB Vulkan 16K).
      3. Persists the fastest stable placement atomically to `cache_path`.
    """
    n_threads = threads if threads is not None else max(4, min(10, (os.cpu_count() or 8) // 2))
    gpu = gpu or {}
    backend = gpu.get("backend")
    is_cuda = str(backend or "").strip().upper() == "CUDA"
    base_prof = select_inkling_profile(
        vram_mib, ctx=ctx, backend=str(backend) if backend else None,
        engram_file=engram_file, engram_layer_scales=engram_layer_scales,
        engram_gate_threshold=engram_gate_threshold,
        reasoning_budget=reasoning_budget,
        model_path=model, hf_repo=hf_repo,
    )
    static_prof = base_prof
    if not base_prof["use_cmoe"] and int(base_prof["moe_cache_mib"]) > 0:  # tried after static placements
        static_prof = select_inkling_profile(
            vram_mib, ctx=ctx, backend=str(backend) if backend else None,
            engram_file=engram_file, engram_layer_scales=engram_layer_scales,
            engram_gate_threshold=engram_gate_threshold,
            reasoning_budget=reasoning_budget,
            moe_cache_mib=0, model_path=model, hf_repo=hf_repo,
        )
    start_off = int(static_prof["offload_count"])
    start_ub = int(static_prof["ub_size"])
    start_b = int(base_prof["b_size"])
    total_hw = float(gpu["total_mib"]) if gpu.get("total_mib") else vram_mib
    vram_cap_slack = max(0.0, total_hw - vram_mib)
    probes: List[Dict[str, object]] = []

    def eff_free(free_mib: Optional[int]) -> Optional[int]:
        if free_mib is None:
            return None
        return int(round(float(free_mib) - vram_cap_slack))

    # No magic 100 MiB floor on CUDA/Windows! Only enforce:
    #   (a) ef >= 0 (respect explicit --vram-gb virtual cap), and
    #   (b) Vulkan >=64K long-prompt compute-scratch growth (formula-derived from ctx, since probes use short prompts).
    min_free_mib = vulkan_long_prompt_growth_mib(ctx, is_cuda) if vram_mib >= 7680 else 0

    def probe(
        label: str,
        off: int,
        ub: int,
        use_cmoe: bool = False,
        cache_mib: int = 0,
        cpu_share: Optional[float] = None,
        load_mode: Optional[str] = None,
    ) -> Dict[str, object]:
        b = max(start_b, ub)
        w_code, w_prose = recommended_warmup_tokens(cache_mib, cpu_share) if cache_mib > 0 else (0, 0)
        if use_cmoe:
            c_s = f"cache={cache_mib} MiB, share={cpu_share:.2f}" if cache_mib > 0 and cpu_share is not None else "no cache"
            lm_s = f", -lm {load_mode}" if load_mode else ""
            print(f"[auto-tune inkling] {label} (-cmoe, {c_s}{lm_s}, -ub {ub}) ...", flush=True)
            r = _run_inkling_probe(
                bin_path, model, hf_repo, dev, ctx, n_threads,
                offload_count=0, b_size=b, ub_size=ub,
                engram_file=engram_file, engram_layer_scales=engram_layer_scales,
                engram_gate_threshold=engram_gate_threshold,
                reasoning_budget=reasoning_budget, eval_tokens=160, measure_free_vram=True, gpu=gpu,
                use_cmoe=True, cache_mib=cache_mib, cpu_share=cpu_share, load_mode=load_mode,
                warmup_code_tokens=w_code, warmup_prose_tokens=w_prose,
            )
        else:
            cached: Dict[str, object] = {}
            c_s = ""
            if cache_mib > 0:
                cached = {"cache_mib": cache_mib, "cpu_share": cpu_share, "load_mode": load_mode,
                          "warmup_code_tokens": w_code, "warmup_prose_tokens": w_prose}
                c_s = f", cache={cache_mib} MiB, share={cpu_share}, -lm {load_mode or 'default'}"
            print(f"[auto-tune inkling] {label} (offload={off}{c_s}, -ub {ub}) ...", flush=True)
            r = _run_inkling_probe(
                bin_path, model, hf_repo, dev, ctx, n_threads,
                offload_count=off, b_size=b, ub_size=ub,
                engram_file=engram_file, engram_layer_scales=engram_layer_scales,
                engram_gate_threshold=engram_gate_threshold,
                reasoning_budget=reasoning_budget, eval_tokens=160, measure_free_vram=True, gpu=gpu, **cached,
            )
        r.setdefault("use_cmoe", use_cmoe)
        r.setdefault("cache_mib", cache_mib)
        r.setdefault("cpu_share", cpu_share if cache_mib > 0 else None)
        r.setdefault("load_mode", load_mode)
        ef = eff_free(r.get("free_mib") if isinstance(r.get("free_mib"), int) else None)
        r["effective_free_mib"] = ef
        if r["ok"] and ef is not None and ef < min_free_mib:
            r["ok"] = False
            why = "exceeded --vram-gb cap" if min_free_mib == 0 else f"insufficient Vulkan long-prompt scratch ({ef} MiB < {min_free_mib} MiB)"
            r["error"] = f"{why} (effective_free={ef} MiB)"
        if r["ok"]:
            r["score"] = round(score_workload_tps(float(r["code_tps"]), float(r["prose_tps"]), workload), 2)
            pp_s = f" pp={r['pp_tps']}" if r.get("pp_tps") else ""
            print(f"[auto-tune inkling]   code={r['code_tps']} prose={r['prose_tps']} score={r['score']}{pp_s} free={ef} MiB", flush=True)
        else:
            print(f"[auto-tune inkling]   skipped/failed: {r.get('error')}", flush=True)
        probes.append(r)
        return r

    def keep_faster(r: Dict[str, object], allow_pp_win: bool = False, write_floor: float = 0.98) -> None:
        nonlocal best
        if not r["ok"]:
            return
        if not best.get("ok") or float(r["score"]) > float(best["score"]):
            best = r
            return
        if allow_pp_win:
            cur_pp = float(best.get("pp_tps") or 0.0)
            new_pp = float(r.get("pp_tps") or 0.0)
            if cur_pp > 0 and new_pp >= cur_pp * 1.05 and float(r["score"]) >= float(best["score"]) * write_floor:
                best = r

    best: Dict[str, object] = {"ok": False}

    if vram_mib < 7680:
        # < 8 GB (4 GB / 6 GB): empirically compare dynamic `-cmoe --moe-cache-mib` (mmap vs CUDA -lm none) vs `-ot` Loop-Core Pin
        base_ub = int(base_prof["ub_size"]) if base_prof["use_cmoe"] else 512
        base_cmoe = probe("Probe 0: -cmoe baseline, measuring free VRAM", 0, base_ub, use_cmoe=True, cache_mib=0)
        if base_cmoe["ok"]:
            best = base_cmoe
            free_mib = base_cmoe.get("free_mib")
            if int(base_prof["moe_cache_mib"]) > 0:
                table_mib = int(base_prof["moe_cache_mib"])
            elif vram_mib >= 5632:
                table_mib = 3800 if ctx <= 16384 else (3400 if ctx <= 65536 else 2800)
            else:
                table_mib = 1900 if ctx <= 16384 else (1400 if ctx <= 65536 else 750)
            trusted = gpu.get("source") != "llama-server" or os.name != "nt"
            auto_cache_mib = autotune_cache_mib(
                free_mib if isinstance(free_mib, int) else None, gpu.get("total_mib"), vram_mib, table_mib, trusted,
            )
            print(f"[auto-tune inkling]   free VRAM {free_mib} MiB -> dynamic expert cache {auto_cache_mib} MiB", flush=True)

            if auto_cache_mib > 0:
                r90 = probe("Step 1a: dynamic expert cache (mmap)", 0, base_ub, use_cmoe=True, cache_mib=auto_cache_mib, cpu_share=0.90)
                if (not r90["ok"] or float(r90["score"]) < float(best["score"]) * 0.90) and auto_cache_mib >= 400:
                    auto_cache_mib = max(200, auto_cache_mib - 200)
                    r90 = probe("Step 1a (retry smaller cache)", 0, base_ub, use_cmoe=True, cache_mib=auto_cache_mib, cpu_share=0.90)
                keep_faster(r90)

                if is_cuda:
                    m_path = model or (base_cmoe.get("model_path") if isinstance(base_cmoe.get("model_path"), str) else None)
                    if can_pin_experts(moe_expert_mib(m_path), available_ram_mib()):
                        rlm = probe(
                            "Step 1b: CUDA in-graph expert cache (-lm none)",
                            0, base_ub, use_cmoe=True, cache_mib=auto_cache_mib, cpu_share=0.0, load_mode="none",
                        )
                        keep_faster(rlm)
                    else:
                        print("[auto-tune inkling]   skipping -lm none: needs free RAM for all experts plus 4 GiB", flush=True)

        # Step 2: Compare static Loop-Core Pinning (-ot) when applicable (wins 6 GB Vulkan & 4 GB Vulkan 16K!)
        ot_cand: Optional[int] = None
        ot_ub = 256
        if vram_mib >= 5632:
            if ctx <= 16384:
                ot_cand, ot_ub = 10, 512
            elif ctx <= 65536:
                ot_cand, ot_ub = (13, 512) if (os.name == "nt" and not is_cuda) else (12, 512 if is_cuda else 256)
            else:
                ot_cand, ot_ub = (15, 512 if is_cuda else 256)
        elif ctx <= 16384:
            ot_cand, ot_ub = 16, 256
        elif ctx <= 65536 and is_cuda:
            ot_cand, ot_ub = 21, 512

        if ot_cand is not None:
            r_ot = probe("Step 2: static Loop-Core Pin (-ot)", ot_cand, ot_ub, use_cmoe=False)
            if not r_ot["ok"] and ot_cand + 2 <= len(INKLING_OFFLOAD_ORDER):
                r_ot = probe("Step 2 (safe fallback -ot)", ot_cand + 2, 256, use_cmoe=False)
            prev_best = best
            keep_faster(r_ot)
            if best is not prev_best and not best.get("use_cmoe") and int(best["offload_count"]) > 0:
                r_pull = probe("Step 2b: pull 1 layer back to GPU", int(best["offload_count"]) - 1, int(best["ub_size"]), use_cmoe=False)
                keep_faster(r_pull)

        if not best.get("ok"):
            raise RuntimeError(f"inkling auto-tune failed to find a fitting placement: {base_cmoe.get('error')}")
    else:
        # >= 8 GB: Empirical throughput hill-climbing on outer-only offload (-ot), ubatch, and outer-12 + cache
        probed_offs: Dict[int, Dict[str, object]] = {}
        for delta in (0, 1, 2, 4, 6):
            cand = min(len(INKLING_OFFLOAD_ORDER), start_off + delta)
            if cand in probed_offs:
                continue
            r = probe(f"Probe 0{' (safe fallback)' if delta else ''}", cand, start_ub)
            probed_offs[cand] = r
            if r["ok"]:
                best = r
                break
        if not best["ok"]:
            raise RuntimeError(f"inkling auto-tune failed to find a fitting placement: {best.get('error')}")

        # Step 1a (Hill-Climb UP): keep adding +1 outer layer while measured throughput improves!
        # Automatically climbs past Windows WDDM Shared GPU Memory spill cliffs (e.g. 8.4 -> 56.5 -> 50.9 tok/s stops at 2L)
        # without any brittle free-VRAM MiB cutoff.
        climbed = False
        max_climb_off = min(len(INKLING_OFFLOAD_ORDER), int(best["offload_count"]) + 8)
        while int(best["offload_count"]) < max_climb_off:
            cand = int(best["offload_count"]) + 1
            if cand in probed_offs:
                break
            r = probe(f"Step 1a: hill-climb offload={cand} (check WDDM/spill cliff)", cand, int(best["ub_size"]))
            probed_offs[cand] = r
            if r["ok"] and float(r["score"]) > float(best["score"]):
                best = r
                climbed = True
            else:
                break

        # Step 1b (Hill-Climb DOWN): if we did NOT just climb up out of a spill, try pulling 1-2 outer layers back onto GPU
        if not climbed and int(best["offload_count"]) > 0:
            for step_down in (1, 2):
                cand = int(best["offload_count"]) - 1
                if cand < 0 or cand in probed_offs:
                    break
                r = probe(f"Step 1b.{step_down}: pull 1 outer layer back to GPU", cand, int(best["ub_size"]))
                probed_offs[cand] = r
                prev = best
                keep_faster(r)
                if best is prev:
                    break

        # Step 2: test alternate ubatch (256 <-> 512, or 512 -> 1024) driven by actual throughput + stability
        cur_ub = int(best["ub_size"])
        cand_ubs: List[int] = []
        if cur_ub == 256:
            cand_ubs = [512]
        elif cur_ub == 512:
            if vram_mib >= 11264 or (is_cuda and (best["effective_free_mib"] is None or int(best["effective_free_mib"]) >= 350)):
                cand_ubs = [1024]
        elif cur_ub == 1024 and best["effective_free_mib"] is not None and int(best["effective_free_mib"]) < 250:
            cand_ubs = [512]
        for alt_ub in cand_ubs:
            r = probe(f"Step 2: test -ub {alt_ub}", int(best["offload_count"]), alt_ub)
            keep_faster(r, allow_pp_win=(alt_ub > cur_ub))

        # Step 3: looped layers on the card + expert cache for the outer 12 (at 16K, 32K, 64K, AND 124K whenever
        # full-GPU residency did not win OR the instant profile selected a hybrid cache!)
        try_hybrid = (int(base_prof["moe_cache_mib"]) > 0) or (vram_mib < 11264 and int(best["offload_count"]) > 0)
        if try_hybrid:
            m_path = model or (best.get("model_path") if isinstance(best.get("model_path"), str) else None)
            model_mib = estimate_inkling_model_mib(m_path, hf_repo)
            outer12_est, _ = estimate_inkling_outer_expert_mib(model_mib)
            if int(base_prof["moe_cache_mib"]) > 0:
                off = int(base_prof["offload_count"])
                ub = int(base_prof["ub_size"])
                cm_start = int(base_prof["moe_cache_mib"])
            else:
                off = 12
                ub = 1024 if (is_cuda and ctx >= 65536) else 512
                u_vram = usable_vram_mib(vram_mib, os.name == "nt")
                kv_m = inkling_kv_mib(ctx, "q4_0")
                rt_m = inkling_runtime_overhead_mib(ctx, ub, is_cuda, bool(engram_file), has_cache=True)
                avail_c = u_vram - (model_mib - outer12_est) - kv_m - rt_m - 150.0
                cm_start = int(min(outer12_est - 200.0, max(600.0, avail_c)) // 100) * 100

            outer_mib = (moe_expert_mib(m_path) or int(round(outer12_est * 2))) // 2
            modes: List[Tuple[Optional[str], float]] = [(None, 0.90)] if is_cuda else []
            if can_pin_experts(outer_mib, available_ram_mib()):
                modes.insert(0, ("none", 0.0))
            else:
                print("[auto-tune inkling]   skipping -lm none: needs free RAM for the outer experts plus 4 GiB", flush=True)
            for lm, share in modes:
                cm = cm_start
                r = probe("Step 3: looped layers on the card + expert cache", off, ub, cache_mib=cm, cpu_share=share, load_mode=lm)
                # Retry smaller cache if OOM/failed OR if a WDDM spill makes it much slower than static best
                if (not r["ok"] or (best.get("ok") and float(r["score"]) < float(best["score"]) * 0.75)) and cm > 700:
                    cm = max(400, cm - 400)
                    r2 = probe("Step 3 (retry smaller cache)", off, ub, cache_mib=cm, cpu_share=share, load_mode=lm)
                    if r2["ok"] and (not r["ok"] or float(r2["score"]) > float(r["score"])):
                        r = r2
                # Reading speed counts here: with a prompt that fills the context this split was ahead in both on every card.
                keep_faster(r, allow_pp_win=True, write_floor=0.95)

    key = make_inkling_autotune_key(
        gpu_name, str(hf_repo or model), ctx, workload=workload,
        backend=str(backend) if backend else None,
        engram_file=engram_file, engram_layer_scales=engram_layer_scales,
        engram_gate_threshold=engram_gate_threshold, vram_mib=vram_mib,
    )
    entry: Dict[str, object] = {
        "model_family": "inkling2loop",
        "probe_protocol": "inkling_hybrid_loop_v7",
        "use_cmoe": bool(best.get("use_cmoe", False)),
        "moe_cache_mib": int(best.get("cache_mib") or 0),
        "moe_cache_cpu_share": best.get("cpu_share"),
        "load_mode": best.get("load_mode"),
        "offload_count": int(best.get("offload_count") or 0),
        "ot_pattern": best.get("ot_pattern"),
        "b_size": int(best["b_size"]),
        "ub_size": int(best["ub_size"]),
        "effective_free_mib": best["effective_free_mib"],
        "code_tps": best["code_tps"],
        "prose_tps": best["prose_tps"],
        "score": best["score"],
        "workload": workload,
        "engram_file": engram_file,
        "engram_layer_scales": engram_layer_scales,
        "tuned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "probes": probes,
    }
    save_autotune_cache(cache_path, key, entry)
    if entry["use_cmoe"]:
        win_desc = (
            f"-cmoe cache={entry['moe_cache_mib']} MiB, cpu-share={entry['moe_cache_cpu_share']}, "
            f"load-mode={entry['load_mode'] or 'default'}, -ub {entry['ub_size']}"
        )
    else:
        c_s = f", cache={entry['moe_cache_mib']} MiB, load-mode={entry['load_mode'] or 'default'}" if entry["moe_cache_mib"] else ""
        win_desc = f"offload={entry['offload_count']} (-ot {entry['ot_pattern'] or 'NONE'}){c_s}, -ub {entry['ub_size']}"
    print(
        f"[auto-tune inkling] Winner saved to {cache_path}: {win_desc} "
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
    backend: Optional[str] = None,
    engram_file: Optional[str] = None,
    engram_layer_scales: Optional[str] = None,
    engram_gate_threshold: Optional[float] = None,
    reasoning_budget: Optional[int] = None,
    offload_count_override: Optional[int] = None,
    ub_override: Optional[int] = None,
    use_cmoe_override: Optional[bool] = None,
) -> Tuple[List[str], Dict[str, object], str]:
    """Builds the auto-tuned llama-server command for either a local GGUF path or a HF repo."""
    if bool(model) == bool(hf_repo):
        raise ValueError("Provide exactly one of `model` or `hf_repo`.")
    inkling = is_inkling_loop_model(model, hf_repo)
    if inkling:
        ram_mib = available_ram_mib()
        model_mib = estimate_inkling_model_mib(model, hf_repo)
        outer_expert_mib = int(round(estimate_inkling_outer_expert_mib(model_mib)[0]))
        if (moe_cache_mib, load_mode, offload_count_override, use_cmoe_override) == (None,) * 4 and vram_mib >= 7680 \
                and ram_mib is not None and not can_pin_experts(outer_expert_mib, ram_mib):
            moe_cache_mib = 0  # `-lm none` holds the outer experts in RAM for good, so with little free RAM use the plain split
        prof = select_inkling_profile(
            vram_mib,
            ctx=ctx,
            backend=backend,
            engram_file=engram_file,
            engram_layer_scales=engram_layer_scales,
            engram_gate_threshold=engram_gate_threshold,
            reasoning_budget=reasoning_budget,
            offload_count_override=offload_count_override,
            ub_override=ub_override,
            moe_cache_mib=moe_cache_mib,
            moe_cache_cpu_share=moe_cache_cpu_share,
            load_mode=load_mode,
            use_cmoe_override=use_cmoe_override,
            model_path=model,
            hf_repo=hf_repo,
        )
    else:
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
        cmd.extend(hf_model_args(hf_repo))
    else:
        cmd.extend(["-m", str(model)])
    if dev:
        cmd.extend(["-dev", dev])
    cmd.extend(prof["flags"])
    # One user, like the auto-tune probes. Left out, llama-server reserves room for several (+220 MiB at 64K, Exp 56).
    cmd.extend(["-np", str(max(1, int(parallel)))])
    alias = "submoe-inkling-v1" if inkling else "qwen4-35b-a3b"
    cmd.extend(["-t", str(n_threads), "--host", host, "--port", str(port), "--alias", alias])
    return cmd, prof, bin_path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="submoe-serve",
        description="Auto-tuned local llama-server launcher for SubMoE (Qwen4/Qwen3 & Inkling-2-Mini <8 GB)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Inkling-2-Mini (<8 GB) — instant 8 GB GPU auto-profile + --auto-tune:\n"
            "  submoe-serve --hf kim2548TH/SubMoE-Inkling-GGUF --ctx 65536 --auto-tune\n\n"
            "  # With the experimental memory file (needs a patched llama.cpp):\n"
            "  submoe-serve -m SubMoE-Inkling-v1.gguf --engram-file SubMoE-Inkling-v1-memory.engram --ctx 16384\n\n"
            "  # SubMoE-Qwen4 v2 (4–16 GB GPU):\n"
            "  submoe-serve --hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF:v2 --ctx 65536 --auto-tune"
        ),
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", "-m", default=None, help="Path to MoE GGUF (shard 1 if split)")
    src.add_argument("--hf", default=None, help="Hugging Face repo, with an optional :tag or :file.gguf (e.g. kim2548TH/SubMoE-Inkling-GGUF or kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF:v2)")
    parser.add_argument("--llama-server", default=None, help="Path to llama-server binary (auto-detected)")
    parser.add_argument("--vram-gb", type=float, default=None, help="Override GPU VRAM in GB")
    parser.add_argument("--ram-gb", type=float, default=None, help="Override host system RAM in GB (for shard-2 tip)")
    parser.add_argument("--ctx", type=int, default=None, help="Context length (default: 131072 for Qwen4/Qwen3; 16384 on <=8 GB or 126976 on >=12 GB for Inkling-2-Mini)")
    parser.add_argument("--threads", "-t", type=int, default=max(4, min(8, (os.cpu_count() or 6) // 2)), help="Physical CPU threads (default: physical cores, capped 4-8)")
    parser.add_argument("--dev", default=None, help="Optional llama.cpp device flag (e.g. Vulkan1, CUDA0)")
    parser.add_argument("--skip-tau", type=float, default=0.0, help="Optional SUBMOE_SKIP_TAU for patched libggml-cpu.so (Qwen4, recommended: 0.10)")
    parser.add_argument("--moe-cache-mib", type=int, default=None, help="Override --moe-cache-mib (0 disables cache; works for Qwen4/Qwen3 and Inkling <8 GB)")
    parser.add_argument("--moe-cache-cpu-share", type=float, default=None, help="Override --moe-cache-cpu-share (default 0.90; 0 with -lm none)")
    parser.add_argument("--load-mode", default=None, help="Override -lm ('none' keeps experts in RAM on CUDA)")
    parser.add_argument("--mtp-n-max", type=int, default=None, help="Override --spec-draft-n-max (Qwen4)")
    parser.add_argument("--engram-file", default=None, help="Optional RAM-resident Engram sidecar for Inkling-2-Mini (e.g. SubMoE-Inkling-v3-memory.engram; requires patched llama.cpp)")
    parser.add_argument("--engram-layer-scales", default=None, help="Optional Engram layer scale spec (e.g. '*:0.7' for a weaker effect)")
    parser.add_argument("--engram-gate-threshold", type=float, default=None, help="Optional Donoho soft-threshold tau for Engram Q-gate ReLU((g-tau)/(1-tau)) (auto-defaults to 0.15 for v3 and 0.25 for v2 Engram sidecars; pass 0 to disable)")
    parser.add_argument("--reasoning-budget", type=int, default=None, help="Optional thinking token budget for Inkling-2-Mini (e.g. 768 or -1 for unlimited)")
    parser.add_argument("--offload-layers", type=int, default=None, help="Override number of outer MoE layers offloaded to CPU RAM for Inkling-2-Mini")
    parser.add_argument("--ngram", action="store_true", help="Inkling-2-Mini: guess ahead from text already in the chat. Much faster when it repeats long code or text, a little slower at times otherwise")
    parser.add_argument("--ub", type=int, default=None, help="Override micro-batch size (-ub) for Inkling-2-Mini")
    parser.add_argument("--auto-tune", action="store_true", help="Empirically tune offload/cache & batch settings (a few minutes once, cached)")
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
    inkling = is_inkling_loop_model(args.model, args.hf)
    ctx = args.ctx if args.ctx is not None else (default_inkling_ctx(vram_mib) if inkling else 131072)
    eff_dev = args.dev
    if inkling and eff_dev is None and gpu.get("multi_or_igpu") and gpu.get("device_id"):
        # Pin the selected discrete GPU so llama-server never splits across a slow iGPU or 2nd GPU (6.5x Vulkan trap!)
        eff_dev = str(gpu["device_id"])

    cache_mib = args.moe_cache_mib
    cpu_share = args.moe_cache_cpu_share
    mtp_override = args.mtp_n_max
    load_mode = args.load_mode
    ncmoe_override: Optional[int] = None
    offload_override = args.offload_layers
    ub_override = args.ub
    use_cmoe_override: Optional[bool] = None
    enable_mtp = (not args.no_mtp) and (not inkling)
    tune_source = "instant-profile"

    eff_engram_tau = resolve_engram_gate_threshold(args.engram_file, args.engram_gate_threshold)
    if args.engram_file and not args.dry_run:
        if not os.path.isfile(args.engram_file):
            raise SystemExit(f"Error: Engram sidecar not found: {args.engram_file}")
        if (os.path.isfile(bin_path) or shutil.which(bin_path)) and not llama_supports_engram(bin_path):
            raise SystemExit(
                f"Error: {bin_path} does not support --engram-file.\n"
                "Apply the patch in models/inkling-2-mini/llama_cpp_engram/ or omit --engram-file to run Standalone on stock llama.cpp."
            )
        if eff_engram_tau is not None and eff_engram_tau > 0.0 and (os.path.isfile(bin_path) or shutil.which(bin_path)) and not llama_supports_engram_threshold(bin_path):
            raise SystemExit(
                f"Error: {bin_path} does not support --engram-gate-threshold (needed for tau={eff_engram_tau}).\n"
                "Rebuild with the updated v2 patch in models/inkling-2-mini/llama_cpp_engram/ or pass --engram-gate-threshold 0."
            )

    if args.auto_tune:
        if inkling:
            key = make_inkling_autotune_key(
                gpu_name, str(args.hf or args.model), ctx, workload=args.workload,
                backend=str(backend) if backend else None,
                engram_file=args.engram_file, engram_layer_scales=args.engram_layer_scales,
                engram_gate_threshold=eff_engram_tau, vram_mib=vram_mib,
            )
            cached = {} if args.retune else load_autotune_cache(args.autotune_cache)
            if key in cached and not args.retune:
                entry = cached[key]
                tune_source = f"autotune-cache ({args.autotune_cache})"
                print(f"Auto-Tune    : Loaded cached result for {key}")
            else:
                if not os.path.isfile(bin_path) and shutil.which(bin_path) is None:
                    raise SystemExit(f"Error: llama-server binary not found ({bin_path}). Pass --llama-server /path/to/llama-server.")
                try:
                    entry = autotune_inkling_server(
                        bin_path=bin_path,
                        vram_mib=vram_mib,
                        model=args.model,
                        hf_repo=args.hf,
                        dev=eff_dev,
                        ctx=ctx,
                        threads=args.threads,
                        engram_file=args.engram_file,
                        engram_layer_scales=args.engram_layer_scales,
                        engram_gate_threshold=eff_engram_tau,
                        reasoning_budget=args.reasoning_budget,
                        workload=args.workload,
                        gpu_name=gpu_name,
                        cache_path=args.autotune_cache,
                        gpu=gpu,
                    )
                except RuntimeError as e:
                    raise SystemExit(f"Error: {e}")
                tune_source = f"autotune-fresh ({args.autotune_cache})"
            if offload_override is None and cache_mib is None:
                use_cmoe_override = bool(entry.get("use_cmoe"))
                if not use_cmoe_override and entry.get("offload_count") is not None:
                    offload_override = int(entry["offload_count"])
                if use_cmoe_override or entry.get("moe_cache_mib"):
                    cache_mib = int(entry.get("moe_cache_mib") or 0)
                    if cpu_share is None and entry.get("moe_cache_cpu_share") is not None:
                        cpu_share = float(entry["moe_cache_cpu_share"])
                    if load_mode is None and args.moe_cache_cpu_share is None:
                        load_mode = entry.get("load_mode")
            if ub_override is None and entry.get("ub_size") is not None:
                ub_override = int(entry["ub_size"])
        else:
            key = make_autotune_key(gpu_name, str(args.hf or args.model), ctx, args.skip_tau, args.workload, ub_size=int(batch_sizes_for_vram(vram_mib, ctx)[1]), backend=backend)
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
                        dev=eff_dev,
                        ctx=ctx,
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
        ctx=ctx,
        threads=args.threads,
        dev=eff_dev,
        parallel=args.parallel,
        host=args.host,
        port=args.port,
        enable_mtp=enable_mtp,
        moe_cache_mib=cache_mib,
        moe_cache_cpu_share=cpu_share,
        mtp_n_max_override=mtp_override,
        ncmoe_override=ncmoe_override,
        load_mode=load_mode,
        backend=str(backend) if backend else None,
        engram_file=args.engram_file,
        engram_layer_scales=args.engram_layer_scales,
        engram_gate_threshold=eff_engram_tau,
        reasoning_budget=args.reasoning_budget,
        offload_count_override=offload_override,
        ub_override=ub_override,
        use_cmoe_override=use_cmoe_override,
    )

    if inkling and args.ngram:
        cmd.extend(["--spec-type", "ngram-mod"])

    print(f"Model Family : {'Inkling-2-Mini (SubMoE-Loop)' if inkling else 'Qwen4/Qwen3 (SubMoE-Splice)'}")
    print(f"GPU Detected : {gpu_name or 'Unknown'} ({vram_mib/1024.0:.1f} GB VRAM)")
    if gpu["total_mib"] is None and args.vram_gb is None:
        print("               No card found, so this assumes 4 GB. Pass --vram-gb with the size of your card.")
    print(f"RAM Detected : {f'{ram_gib:.1f} GB' if ram_gib is not None else 'Unknown'}")
    if inkling:
        if args.engram_file:
            tau_s = f", tau={eff_engram_tau:.4g}" if (eff_engram_tau is not None and eff_engram_tau > 0.0) else ""
            print(f"Engram Mode  : {args.engram_file} (scales={args.engram_layer_scales or '1.0 default'}{tau_s}, +13 MiB GPU VRAM)")
        else:
            print("Engram Mode  : OFF (stock llama.cpp is enough; --engram-file adds the experimental memory file)")
    else:
        shard2_rec = recommend_shard2_for_ram(ram_gib)
        print(f"Shard-2 Tip  : {shard2_rec['shard2_quant']} (~{shard2_rec['total_gb']} GB total) — {shard2_rec['reason']}")
    print(f"Tuning Mode  : {tune_source}")
    print(f"Profile      : {prof['tier']}")
    if is_nvidia and backend != "CUDA":
        if inkling:
            print("Tip (NVIDIA) : Use a CUDA-enabled llama-server build (NOT Vulkan) — uses much less compute VRAM at 64K–124K!")
        else:
            print("Tip (NVIDIA) : Use a CUDA-enabled llama-server build (NOT Vulkan) — +42%-51% faster 128K decode on 4 GB laptops!")
    if (not inkling) and is_nvidia and backend == "CUDA" and prof["moe_cache_mib"] and not args.auto_tune:
        print("Tip (NVIDIA) : --auto-tune also tries -lm none, which was 10 % faster on a GTX 1660 SUPER")
    if (not inkling) and is_nvidia and backend != "Vulkan" and int(prof["mtp_n_max"]) >= 2:
        print("Note         : some NVIDIA PCs crash when MTP guesses 2 or more words (llama.cpp issue 33673). If yours does, add --mtp-n-max 1")
    if (not inkling) and args.skip_tau > 0:
        print(f"Skip Env     : SUBMOE_SKIP_TAU={args.skip_tau:.2f} (requires patched libggml-cpu.so)")
    print(f"Command      : {' '.join(cmd)}", flush=True)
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
