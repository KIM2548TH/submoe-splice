"""
1-Command Auto-Tuned Local 128K Launcher (`submoe-serve`) for Qwen4-35B-A3B GGUF.

Automatically detects GPU VRAM and builds the empirically optimal `llama-server` command:
  - Prevents 256 MiB MTP draft KV OOM on 4 GB GPUs via `-ctkd q4_0 -ctvd q4_0`
  - Uses `--spec-draft-n-max 1` on CPU-offloaded MoE (empirically proven +34.8% Code / +6.6% Thai
    lossless speedup vs default n_max=3 which slows down by -24.5% to -36.5%!)
  - Scales `-cmoe / -ncmoe` and KV precision cleanly from 4 GB -> 24 GB+ GPUs.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

from .bench_cli import detect_nvidia_smi


def select_llama_profile(vram_mib: float, ctx: int = 131072, enable_mtp: bool = True) -> Dict[str, object]:
    """Selects empirically optimal llama.cpp offload & MTP flags for Qwen4-35B-A3B."""
    kv_q4 = vram_mib < 10000 or ctx >= 65536
    kv_type = "q4_0" if kv_q4 else "q8_0"

    if vram_mib <= 4608:
        moe_flags = ["-cmoe"]
        mtp_n_max = 1
        tier = "4 GB VRAM Tier (Full CPU-MoE + 128K Q4_0 KV + Lossless MTP n_max=1)"
    elif vram_mib <= 6656:
        moe_flags = ["-ncmoe", "32"]
        mtp_n_max = 1
        tier = "6 GB VRAM Tier (8 GPU MoE layers + 128K Q4_0 KV + MTP n_max=1)"
    elif vram_mib <= 9216:
        moe_flags = ["-ncmoe", "24"]
        mtp_n_max = 1
        tier = "8 GB VRAM Tier (16 GPU MoE layers + Q4_0 KV + MTP n_max=1)"
    elif vram_mib <= 13312:
        moe_flags = ["-ncmoe", "12"]
        mtp_n_max = 2
        tier = "12 GB VRAM Tier (28 GPU MoE layers + MTP n_max=2)"
    else:
        moe_flags = []
        mtp_n_max = 3
        tier = "16+ GB VRAM Tier (Full GPU MoE + MTP n_max=3)"

    b_size, ub_size = ("512", "256") if vram_mib <= 4608 else ("1024", "512")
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
    if enable_mtp:
        flags.extend([
            "--spec-type", "draft-mtp",
            "-ctkd", kv_type,
            "-ctvd", kv_type,
            "--spec-draft-n-max", str(mtp_n_max),
        ])

    return {"tier": tier, "kv_type": kv_type, "mtp_n_max": mtp_n_max if enable_mtp else 0, "flags": flags}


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
) -> Tuple[List[str], Dict[str, object], str]:
    """Builds the auto-tuned llama-server command for either a local GGUF path or a HF repo."""
    if bool(model) == bool(hf_repo):
        raise ValueError("Provide exactly one of `model` or `hf_repo`.")
    prof = select_llama_profile(vram_mib, ctx=ctx, enable_mtp=enable_mtp)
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
    parser = argparse.ArgumentParser(description="Auto-tuned 128K llama-server launcher for Qwen4-35B-A3B")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", "-m", default=None, help="Path to Qwen4-35B-A3B GGUF (shard 1 of 2)")
    src.add_argument("--hf", default=None, help="Hugging Face repo (e.g. kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF)")
    parser.add_argument("--llama-server", default=None, help="Path to llama-server binary (auto-detected)")
    parser.add_argument("--vram-gb", type=float, default=None, help="Override GPU VRAM in GB")
    parser.add_argument("--ctx", type=int, default=131072, help="Context length (default: 131072 = 128K)")
    parser.add_argument("--threads", "-t", type=int, default=max(4, min(8, (os.cpu_count() or 6) // 2)), help="Physical CPU threads (default: physical cores, capped 4-8)")
    parser.add_argument("--dev", default=None, help="Optional llama.cpp device flag (e.g. Vulkan1, CUDA0)")
    parser.add_argument("--skip-tau", type=float, default=0.0, help="Optional SUBMOE_SKIP_TAU for patched libggml-cpu.so (recommended: 0.10)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP server port")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--no-mtp", action="store_true", help="Disable built-in MTP speculative decoding")
    parser.add_argument("--dry-run", action="store_true", help="Print tuned command without launching")
    args = parser.parse_args()

    smi_name, smi_mib = detect_nvidia_smi()
    vram_mib = (args.vram_gb * 1024.0) if args.vram_gb is not None else (smi_mib or 4096.0)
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
        enable_mtp=not args.no_mtp,
    )

    print(f"GPU Detected : {smi_name or 'Unknown'} ({vram_mib/1024.0:.1f} GB VRAM)")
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
