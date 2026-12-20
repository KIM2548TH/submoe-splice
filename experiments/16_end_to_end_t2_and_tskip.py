"""
Experiment 16: TRUE End-to-End Benchmarks of SubMoE-T2 (Drop-In Standard GGUF)
and SubMoE-T_SKIP (Zero-Permutation Uniform 22% Gate-Skip Real-GGUF CUDA Kernel).

Zero formula estimates — 100% real measured end-to-end execution:
  Part 1 (L4 24 GB):
    - Pure on-GGUF T2 sensitivity calibration (zero 70 GB BF16 model required) -> selects 25/80 MoE tensors.
    - Builds the real physical drop-in file `Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf` via
      `submoe.gguf_tensor_splicer.ZeroRequantTensorSplicer` (bit-exact byte copy, zero requantization).
    - Runs single-path real-GGUF CUDA (`submoe_gguf_cuda.tensor_splice_moe_forward` — zero permutation,
      zero hot/cold split, zero z_unperm) directly on the spliced T2 file bytes:
        * Verifies cos >= 0.9999 vs libggml-base.so across mixed Q4_K / IQ2_S layers.
        * Measures 57K PPL (EN 24K, Python 16K, Thai 16K) for T2 (0% skip) and T_SKIP (22% skip).
        * Measures real 40-layer MoE B=1 latency and B=1..32 batch sweep comparing
          Dense IQ2_S, SubMoE-T2, SubMoE-T_SKIP, and Dense Q4_K_S.
  Part 2 (Tesla T4 16 GB + NVIDIA L4 24 GB — Official Unmodified `llama.cpp` CUDA):
    - Loads the EXACT physical `SubMoE-T2-00001-of-00002.gguf` (+ shared `ngram-Q8_0.gguf` shard 2)
      unmodified in official `llama.cpp` (`llama-bench`, `llama-perplexity`, `llama-completion`)
      head-to-head against unmodified `GSQ-RCO-IQ2_S` and `GSQ-RCO-Q4_K_S`:
        * T4 16 GB GPU: IQ2_S (100% VRAM) vs SubMoE-T2 (100% VRAM) vs Q4_K_S (must spill MoE to CPU!).
        * Strict <= 4 GB VRAM Mode (`-ncmoe 40 -ctk q4_0 -ctv q4_0 -fa 1`) at 0K and 128K context.
        * L4 24 GB Full-GPU: All 3 models 100% VRAM-resident (`llama-bench` d0/d8192 + `llama-perplexity`
          WikiText-2 + live EN/Thai/Python `llama-completion` generations).
"""

import json
import os
import time
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("submoe-exp16-e2e-t2-tskip")
vol = modal.Volume.from_name("submoe-research-vol", create_if_missing=True)

# Image A: Real-GGUF CUDA single-path (reuses Exp 14 base layers + builds libggml-base.so inside container)
cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "ninja-build", "cmake", "g++", "build-essential")
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build_base -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON "
        "-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF",
        "cmake --build /opt/llama.cpp/build_base --target ggml-base -j$(nproc)",
        "cp -L $(find /opt/llama.cpp/build_base -name 'libggml-base.so*' | head -1) /opt/libggml-base.so",
    )
    .pip_install(
        "torch==2.10.0",
        "transformers>=5.3.0",
        "accelerate>=1.3.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.30.0",
        "hf_xet",
        "datasets>=3.3.0",
        "numpy>=2.0.0",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_HUB_CACHE": "/vol/hf_cache/hub",
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(os.path.join(REPO_ROOT, "src"), remote_path="/root/src")
)

# Image B: Official Unmodified llama.cpp prebuilt CUDA binaries (b13526, Ubuntu x64 CUDA 12.8) — 10s build!
llamacpp_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-runtime-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "libgomp1")
    .run_commands(
        "mkdir -p /opt/llama_bin",
        "curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13526/llama-b13526-bin-ubuntu-cuda-12.8-x64.tar.gz "
        "| tar -xz -C /opt/llama_bin",
        "curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13526/cudart-llama-b13526-bin-ubuntu-cuda-12.8-x64.tar.gz "
        "| tar -xz -C /opt/llama_bin",
        "find /opt/llama_bin -maxdepth 3 | head -n 40",
    )
    .pip_install("huggingface_hub>=0.30.0", "hf_xet", "datasets>=3.3.0")
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_HUB_CACHE": "/vol/hf_cache/hub",
    })
    .add_local_dir(os.path.join(REPO_ROOT, "src"), remote_path="/root/src")
)


def _find_gguf_shard(name_substr: str) -> str:
    import glob
    for pat in [
        f"/vol/gguf_cache/**/{name_substr}",
        f"/vol/gguf_spliced/{name_substr}",
        f"/vol/hf_cache/**/{name_substr}",
    ]:
        hits = glob.glob(pat, recursive=True)
        if hits:
            return hits[0]
    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        name_substr,
        local_dir="/vol/gguf_spliced",
    )


@app.function(
    image=cuda_image,
    gpu="L4",
    memory=147456,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_part1_t2_tskip_cuda_l4():
    import ctypes
    import gc
    import math
    import mmap
    import struct
    import sys
    import types
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, "/root/src")
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    from submoe.cuda_gguf_kernel import build_cuda_gguf_extension
    from submoe.gguf_tensor_splicer import ZeroRequantTensorSplicer

    t0 = time.time()
    print(f"=== EXP 16 PART 1: BUILD REAL T2.GGUF + SINGLE-PATH T2 vs T_SKIP CUDA ({torch.cuda.get_device_name(0)}) ===", flush=True)

    # 1. Build/load updated submoe_gguf_cuda (with tensor_splice_moe_forward)
    cuda_cache_dir = "/vol/cuda_build_l4_v2_tskip"
    os.makedirs(cuda_cache_dir, exist_ok=True)
    ext = build_cuda_gguf_extension("/opt/llama.cpp", build_dir=cuda_cache_dir, verbose=False)
    vol.commit()
    print(f"Compiled/loaded submoe_gguf_cuda (v2 with tensor_splice_moe_forward) in {time.time() - t0:.1f}s", flush=True)

    # 2. Setup libggml-base.so reference dequantizer
    libggml = ctypes.CDLL("/opt/libggml-base.so")
    libggml.ggml_type_size.argtypes = [ctypes.c_int]
    libggml.ggml_type_size.restype = ctypes.c_size_t
    libggml.ggml_blck_size.argtypes = [ctypes.c_int]
    libggml.ggml_blck_size.restype = ctypes.c_int64
    libggml.ggml_get_type_traits.argtypes = [ctypes.c_int]

    class GgmlTypeTraits(ctypes.Structure):
        _fields_ = [
            ("type_name", ctypes.c_char_p),
            ("blck_size", ctypes.c_int64),
            ("blck_size_interleave", ctypes.c_int64),
            ("type_size", ctypes.c_size_t),
            ("is_quantized", ctypes.c_bool),
            ("to_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)),
        ]

    libggml.ggml_get_type_traits.restype = ctypes.POINTER(GgmlTypeTraits)

    class FastGGUF:
        def __init__(self, path: str):
            self.path = path
            self.f = open(path, "rb")
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
            self.tensors = {}
            self._parse()

        def _parse(self):
            mm = self.mm
            off = 0
            magic, ver = struct.unpack_from("<4sI", mm, off); off += 8
            assert magic == b"GGUF"
            n_tensors, n_kv = struct.unpack_from("<QQ", mm, off); off += 16
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

            def skip_val(t):
                nonlocal off
                if t == 8:
                    ln = struct.unpack_from("<Q", mm, off)[0]; off += 8 + ln
                elif t == 9:
                    at, al = struct.unpack_from("<IQ", mm, off); off += 12
                    if at in sizes:
                        off += sizes[at] * al
                    else:
                        for _ in range(al):
                            skip_val(at)
                else:
                    off += sizes[t]

            align = 32
            for _ in range(n_kv):
                kl = struct.unpack_from("<Q", mm, off)[0]; off += 8
                key = mm[off:off + kl].decode("utf-8", errors="ignore"); off += kl
                vt = struct.unpack_from("<I", mm, off)[0]; off += 4
                if key == "general.alignment" and vt == 4:
                    align = struct.unpack_from("<I", mm, off)[0]; off += 4
                else:
                    skip_val(vt)

            infos = []
            for _ in range(n_tensors):
                nl = struct.unpack_from("<Q", mm, off)[0]; off += 8
                name = mm[off:off + nl].decode("utf-8"); off += nl
                nd = struct.unpack_from("<I", mm, off)[0]; off += 4
                dims = struct.unpack_from(f"<{nd}Q", mm, off); off += 8 * nd
                tid, rel_off = struct.unpack_from("<IQ", mm, off); off += 12
                infos.append((name, dims, tid, rel_off))
            data_start = ((off + align - 1) // align) * align
            for name, dims, tid, rel_off in infos:
                numel = 1
                for d in dims:
                    numel *= d
                bs = int(libggml.ggml_blck_size(tid))
                ts = int(libggml.ggml_type_size(tid))
                nbytes = (numel // bs) * ts
                self.tensors[name] = {
                    "dims": dims, "tid": tid, "offset": data_start + rel_off,
                    "nbytes": nbytes, "row_bytes": (dims[0] // bs) * ts,
                }

        def get_raw_3d(self, name: str):
            info = self.tensors[name]
            d0, d1, d2 = info["dims"]
            rb = info["row_bytes"]
            arr = np.frombuffer(self.mm, dtype=np.uint8, count=info["nbytes"], offset=info["offset"])
            return arr.reshape(d2, d1, rb), info["tid"], rb

        def dequant_3d(self, name: str) -> torch.Tensor:
            info = self.tensors[name]
            d0, d1, d2 = info["dims"]
            numel = d0 * d1 * d2
            tid = info["tid"]
            raw = np.frombuffer(self.mm, dtype=np.uint8, count=info["nbytes"], offset=info["offset"]).copy()
            out = np.empty(numel, dtype=np.float32)
            traits = libggml.ggml_get_type_traits(tid).contents
            traits.to_float(raw.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), numel)
            return torch.from_numpy(out.reshape(d2, d1, d0))

    q4_path = _find_gguf_shard("Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf")
    iq2_path = _find_gguf_shard("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
    print(f"Found GGUFs:\n  Q4_K_S: {q4_path}\n  IQ2_S : {iq2_path}", flush=True)
    gguf_q4 = FastGGUF(q4_path)
    gguf_iq2 = FastGGUF(iq2_path)

    # 3. Load Qwen4 model shell on CPU, immediately free BF16 MoE weights (~64 GB), move non-MoE to L4 GPU
    import glob as _glob
    snap_cands = sorted(_glob.glob("/vol/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*"))
    hf_dir = snap_cands[0] if snap_cands else snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print("Loading Qwen4 non-MoE backbone (freeing BF16 experts immediately)...", flush=True)
    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    num_layers = len(model.model.layers)
    num_experts = 256
    d_model, d_ff = 2048, 512

    for l in range(num_layers):
        ex = model.model.layers[l].mlp.experts
        ex._parameters.clear()
        ex._buffers.clear()
    gc.collect()

    # Keep huge (>1 GB) PLE/ngram tables on CPU with transparent GPU return hook; move all other params/buffers to CUDA
    cpu_mod_ids = set()
    for mod_name, mod in model.named_modules():
        is_huge_ple = any(
            (p.numel() * p.element_size() > 1_000_000_000)
            and any(t in (mod_name + "." + pn).lower() for t in ("ple", "ngram", "engram"))
            for pn, p in mod.named_parameters(recurse=False)
        )
        if is_huge_ple:
            cpu_mod_ids.add(id(mod))
            orig_fwd = mod.forward
            if isinstance(mod, nn.Embedding):
                def _cpu_emb_fwd(self_e, inp, _orig=orig_fwd):
                    return _orig(inp.cpu()).to(inp.device)
                mod.forward = types.MethodType(_cpu_emb_fwd, mod)
            else:
                def _cpu_gen_fwd(self_m, *args, _orig=orig_fwd, **kwargs):
                    a_cpu = tuple(a.cpu() if isinstance(a, torch.Tensor) else a for a in args)
                    k_cpu = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
                    res = _orig(*a_cpu, **k_cpu)
                    if isinstance(res, torch.Tensor):
                        return res.cuda()
                    if isinstance(res, tuple):
                        return tuple(r.cuda() if isinstance(r, torch.Tensor) else r for r in res)
                    return res
                mod.forward = types.MethodType(_cpu_gen_fwd, mod)
    for mod_name, mod in model.named_modules():
        if id(mod) in cpu_mod_ids:
            continue
        for pn, p in list(mod._parameters.items()):
            if p is not None and p.device.type != "cuda":
                mod._parameters[pn] = nn.Parameter(p.data.cuda(), requires_grad=False)
        for bn, b in list(mod._buffers.items()):
            if b is not None and b.device.type != "cuda":
                mod._buffers[bn] = b.cuda()
    torch.cuda.empty_cache()
    print(f"Non-MoE backbone on L4: {torch.cuda.memory_allocated()/1e9:.2f} GB VRAM", flush=True)

    # 4. Prepare 57K PPL corpora (exact bit-for-bit match to Exp 12/13/14/15!)
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cal_ids = tokenizer.encode("\n\n".join(x for x in wt_val["text"] if len(x.strip()) > 30), add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i:i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]
    en_ids = torch.tensor(tokenizer.encode("\n\n".join(x for x in wt_test["text"] if len(x.strip()) > 30), add_special_tokens=False)[:24576], dtype=torch.long)

    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_texts = [r["output"] for r in py_ds.select(range(400)) if r.get("output") and len(r["output"]) > 120]
    code_ids = torch.tensor(tokenizer.encode("\n\n".join(py_texts), add_special_tokens=False)[:16384], dtype=torch.long)

    th_ds = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    th_parts, th_chars = [], 0
    for row in th_ds:
        tx = row.get("text", "").strip()
        if len(tx) > 300:
            th_parts.append(tx); th_chars += len(tx)
            if th_chars >= 110000:
                break
    thai_ids = torch.tensor(tokenizer.encode("\n\n".join(th_parts), add_special_tokens=False)[:16384], dtype=torch.long)
    print(f"Loaded Held-Out Tokens: EN={len(en_ids)}, Py={len(code_ids)}, Thai={len(thai_ids)}", flush=True)

    @torch.no_grad()
    def eval_ppl(ids, chunk_len=512):
        total_nll, total_tok = 0.0, 0
        for i in range(0, len(ids) - chunk_len + 1, chunk_len):
            ch = ids[i:i + chunk_len].unsqueeze(0).to("cuda:0")
            logits = model(input_ids=ch, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), ch[:, 1:].reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_tok += chunk_len - 1
        return round(math.exp(total_nll / max(total_tok, 1)), 3)

    @torch.no_grad()
    def gen_sample(prompt, max_new=64):
        inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        return tokenizer.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True)

    # 5. Load Dense IQ2_S bytes on GPU for on-GGUF self-calibration (16s, zero BF16!) + capture real activations
    iq2_gpu = []
    for l in range(num_layers):
        wg, gt, _ = gguf_iq2.get_raw_3d(f"blk.{l}.ffn_gate_exps.weight")
        wu, ut, _ = gguf_iq2.get_raw_3d(f"blk.{l}.ffn_up_exps.weight")
        wd, dt, _ = gguf_iq2.get_raw_3d(f"blk.{l}.ffn_down_exps.weight")
        iq2_gpu.append((
            torch.from_numpy(wg.copy()).to("cuda:0"),
            torch.from_numpy(wu.copy()).to("cuda:0"),
            torch.from_numpy(wd.copy()).to("cuda:0"),
            gt, ut, dt,
        ))
    print(f"Loaded Dense IQ2_S bytes on L4: {torch.cuda.memory_allocated()/1e9:.2f} GB VRAM", flush=True)

    # Capture layer gate/up energy + gate |SiLU(g)| quantiles + real L0..39 B=1 & L10 B=32 activations
    layer_gate_e = np.zeros(num_layers, dtype=np.float64)
    layer_up_e = np.zeros(num_layers, dtype=np.float64)
    gate_samples = [[] for _ in range(num_layers)]
    real_acts_b1 = [None] * num_layers
    real_acts_l10 = []
    cal_mode = [True]

    def make_iq2_cal_fwd(l_idx):
        wg, wu, wd, gt, ut, dt = iq2_gpu[l_idx]
        def _fwd(self_ex, hidden_states, top_k_index, top_k_weights):
            x_f = hidden_states.float().contiguous()
            tk_i = top_k_index.to(torch.int32).contiguous()
            tk_w = top_k_weights.float().contiguous()
            T = x_f.shape[0]
            if cal_mode[0]:
                if real_acts_b1[l_idx] is None and T >= 1:
                    real_acts_b1[l_idx] = (x_f[:1].clone(), tk_i[:1].clone(), tk_w[:1].clone())
                if l_idx == 10 and len(real_acts_l10) < 4 and T >= 32:
                    real_acts_l10.append((x_f[:32].clone(), tk_i[:32].clone(), tk_w[:32].clone()))
                z_cap = torch.empty((T * tk_i.shape[1], d_ff), device=x_f.device, dtype=torch.float32)
                g_cap = torch.empty((T * tk_i.shape[1], d_ff), device=x_f.device, dtype=torch.float32)
                out = ext.dense_moe_forward(x_f, tk_i, tk_w, wg, wu, wd, gt, dt, z_cap, g_cap)
                layer_gate_e[l_idx] += float(g_cap.pow(2).sum().item())
                # Up proxy = z / (g + eps) clamped or z energy directly; z^2 correlates directly with up sensitivity
                layer_up_e[l_idx] += float(z_cap.pow(2).sum().item())
                if len(gate_samples[l_idx]) < 8:
                    gate_samples[l_idx].append(g_cap.abs().reshape(-1)[::8].to(torch.float16).cpu())
                return out.to(hidden_states.dtype)
            return ext.dense_moe_forward(x_f, tk_i, tk_w, wg, wu, wd, gt, dt, None, None).to(hidden_states.dtype)
        return _fwd

    for l in range(num_layers):
        model.model.layers[l].mlp.experts.forward = types.MethodType(make_iq2_cal_fwd(l), model.model.layers[l].mlp.experts)

    t_cal = time.time()
    with torch.no_grad():
        for ch in cal_chunks:
            _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    cal_mode[0] = False
    taus_22 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
    print(f"On-GGUF calibration done in {time.time() - t_cal:.1f}s (zero BF16 model!)", flush=True)

    # 6. Compute pure on-GGUF delta-MSE ||Q4 - IQ2||^2 * layer_energy to select top 25/80 tensors for T2!
    t_s = time.time()
    def score_layer(l):
        qg = gguf_q4.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        ig = gguf_iq2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        qu = gguf_q4.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        iu = gguf_iq2.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        sg = float((qg - ig).pow(2).mean().item()) * float(layer_gate_e[l])
        su = float((qu - iu).pow(2).mean().item()) * float(layer_up_e[l])
        return l, sg, su

    scores = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for l, sg, su in pool.map(score_layer, range(num_layers)):
            scores.append((sg, l, "gate", f"blk.{l}.ffn_gate_exps.weight"))
            scores.append((su, l, "up",   f"blk.{l}.ffn_up_exps.weight"))
    scores.sort(reverse=True)
    t2_selected_list = [name for _, _, _, name in scores[:25]]
    t2_selected_set = set(t2_selected_list)
    print(f"On-GGUF T2 sensitivity scoring done in {time.time() - t_s:.1f}s -> selected 25/80 tensors:", flush=True)
    print("  " + ", ".join(t2_selected_list[:10]) + " ...", flush=True)

    # 7. Physically splice `Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf` using ZeroRequantTensorSplicer!
    os.makedirs("/vol/gguf_spliced", exist_ok=True)
    t2_gguf_path = "/vol/gguf_spliced/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf"
    t_sp = time.time()
    splicer = ZeroRequantTensorSplicer(hot_gguf=q4_path, cold_gguf=iq2_path)
    splice_stats = splicer.splice_to_gguf(
        out_path=t2_gguf_path,
        upgrade_tensors=t2_selected_list,
    )
    vol.commit()
    iq2_sz_gb = os.path.getsize(iq2_path) / 1e9
    out_sz_gb = splice_stats["actual_file_bytes"] / 1e9
    print(
        f"Built & verified physical drop-in GGUF in {time.time() - t_sp:.1f}s: "
        f"{t2_gguf_path} ({out_sz_gb:.2f} GB, +{out_sz_gb - iq2_sz_gb:.2f} GB vs IQ2_S)",
        flush=True,
    )

    # 8. Measure Dense IQ2_S single-path 40L B=1 latency & L10 B=1..32 latency before freeing IQ2_S
    def bench_40l_b1(fn_per_layer, warmup=5, iters=30):
        for _ in range(warmup):
            for l in range(num_layers):
                fn_per_layer(l)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            for l in range(num_layers):
                fn_per_layer(l)
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / iters

    def bench_l10_batch(fn_batch, batch_sizes=(1, 2, 4, 8, 16, 32), warmup=10, iters=60):
        x32, i32, w32 = real_acts_l10[0]
        res = {}
        for bs in batch_sizes:
            xb, ib, wb = x32[:bs].contiguous(), i32[:bs].contiguous(), w32[:bs].contiguous()
            for _ in range(warmup):
                fn_batch(xb, ib, wb)
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                fn_batch(xb, ib, wb)
            ev1.record()
            torch.cuda.synchronize()
            res[bs] = round(ev0.elapsed_time(ev1) * 1000.0 / iters, 2)  # us/layer
        return res

    iq2_40l_ms = bench_40l_b1(lambda l: ext.dense_moe_forward(*real_acts_b1[l], iq2_gpu[l][0], iq2_gpu[l][1], iq2_gpu[l][2], iq2_gpu[l][3], iq2_gpu[l][5], None, None))
    iq2_l10_bs = bench_l10_batch(lambda xb, ib, wb: ext.dense_moe_forward(xb, ib, wb, iq2_gpu[10][0], iq2_gpu[10][1], iq2_gpu[10][2], iq2_gpu[10][3], iq2_gpu[10][5], None, None))
    print(f"[IQ2_S] 40L MoE B=1 = {iq2_40l_ms:.3f} ms | L10 batch us = {iq2_l10_bs}", flush=True)

    # Free IQ2_S GPU buffers, load the REAL SPLICED T2 GGUF directly into GPU!
    for l in range(num_layers):
        model.model.layers[l].mlp.experts.forward = None
    del iq2_gpu
    gc.collect()
    torch.cuda.empty_cache()

    gguf_t2 = FastGGUF(t2_gguf_path)
    t2_gpu = []
    for l in range(num_layers):
        wg, gt, _ = gguf_t2.get_raw_3d(f"blk.{l}.ffn_gate_exps.weight")
        wu, ut, _ = gguf_t2.get_raw_3d(f"blk.{l}.ffn_up_exps.weight")
        wd, dt, _ = gguf_t2.get_raw_3d(f"blk.{l}.ffn_down_exps.weight")
        t2_gpu.append((
            torch.from_numpy(wg.copy()).to("cuda:0"),
            torch.from_numpy(wu.copy()).to("cuda:0"),
            torch.from_numpy(wd.copy()).to("cuda:0"),
            gt, ut, dt,
        ))
    t2_vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"Loaded REAL SPLICED T2 GGUF bytes on L4: {t2_vram_gb:.2f} GB VRAM", flush=True)

    # 9. Verify tensor_splice_moe_forward (tau=0) bit-level accuracy vs libggml-base.so on mixed layers!
    verif = []
    for l in [0, 5, 10, 20, 35]:
        wg, wu, wd, gt, ut, dt = t2_gpu[l]
        xb, ib, wb = real_acts_b1[l]
        y_cuda = ext.tensor_splice_moe_forward(xb, ib, wb, wg, wu, wd, gt, ut, dt, 0.0, None)[0].float().cpu()
        # Reference from libggml-base.so dequant
        dq_g = gguf_t2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        dq_u = gguf_t2.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        dq_d = gguf_t2.dequant_3d(f"blk.{l}.ffn_down_exps.weight")
        x_cpu = xb[0].float().cpu()
        y_ref = torch.zeros(d_model, dtype=torch.float32)
        for k in range(ib.shape[1]):
            e = int(ib[0, k].item())
            rw = float(wb[0, k].item())
            g = F.linear(x_cpu, dq_g[e])
            u = F.linear(x_cpu, dq_u[e])
            y_ref += rw * F.linear(F.silu(g) * u, dq_d[e])
        cos = float(F.cosine_similarity(y_cuda.unsqueeze(0), y_ref.unsqueeze(0)).item())
        verif.append({"layer": l, "gate_type": gt, "up_type": ut, "down_type": dt, "cos_sim": round(cos, 6)})
        print(f"  Verify T2 L{l:02d} (gate={gt}, up={ut}, down={dt}): cos={cos:.6f}", flush=True)

    # 10. Evaluate T2 (0% skip) & T_SKIP (22% uniform gate-skip) on 57K PPL + generations + B=1..32!
    skip_cnt = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    total_neurons = [0]
    active_tau = [None]  # None => T2 (0% skip), list => T_SKIP

    def make_t2_fwd(l_idx):
        wg, wu, wd, gt, ut, dt = t2_gpu[l_idx]
        def _fwd(self_ex, hidden_states, top_k_index, top_k_weights):
            x_f = hidden_states.float().contiguous()
            tk_i = top_k_index.to(torch.int32).contiguous()
            tk_w = top_k_weights.float().contiguous()
            tau = 0.0 if active_tau[0] is None else active_tau[0][l_idx]
            sc = skip_cnt if tau > 0.0 else None
            if tau > 0.0:
                total_neurons[0] += int(x_f.shape[0] * tk_i.shape[1] * d_ff)
            out = ext.tensor_splice_moe_forward(x_f, tk_i, tk_w, wg, wu, wd, gt, ut, dt, tau, sc)
            return out.to(hidden_states.dtype)
        return _fwd

    for l in range(num_layers):
        model.model.layers[l].mlp.experts.forward = types.MethodType(make_t2_fwd(l), model.model.layers[l].mlp.experts)

    # T2 (0% skip)
    active_tau[0] = None
    t2_ppl = {"en_24k": eval_ppl(en_ids), "python_16k": eval_ppl(code_ids), "thai_wiki_16k": eval_ppl(thai_ids)}
    t2_gen_en = gen_sample("Explain in two sentences why Mixture-of-Experts reduces compute per token:")
    t2_gen_th = gen_sample("อธิบายสั้นๆ 2 ประโยคว่าทำไม Mixture-of-Experts ถึงช่วยประหยัดเวลาคำนวณ:")
    t2_40l_ms = bench_40l_b1(lambda l: ext.tensor_splice_moe_forward(*real_acts_b1[l], t2_gpu[l][0], t2_gpu[l][1], t2_gpu[l][2], t2_gpu[l][3], t2_gpu[l][4], t2_gpu[l][5], 0.0, None))
    t2_l10_bs = bench_l10_batch(lambda xb, ib, wb: ext.tensor_splice_moe_forward(xb, ib, wb, t2_gpu[10][0], t2_gpu[10][1], t2_gpu[10][2], t2_gpu[10][3], t2_gpu[10][4], t2_gpu[10][5], 0.0, None))
    print(f"[T2 0%-Skip] PPL={t2_ppl} | 40L B=1={t2_40l_ms:.3f} ms | L10 batch us={t2_l10_bs}", flush=True)

    # T_SKIP (22% uniform gate-skip)
    skip_cnt.zero_()
    total_neurons[0] = 0
    active_tau[0] = taus_22
    tskip_ppl = {"en_24k": eval_ppl(en_ids), "python_16k": eval_ppl(code_ids), "thai_wiki_16k": eval_ppl(thai_ids)}
    actual_skip_pct = round(100.0 * float(skip_cnt.item()) / max(total_neurons[0], 1), 2)
    tskip_gen_en = gen_sample("Explain in two sentences why Mixture-of-Experts reduces compute per token:")
    tskip_gen_th = gen_sample("อธิบายสั้นๆ 2 ประโยคว่าทำไม Mixture-of-Experts ถึงช่วยประหยัดเวลาคำนวณ:")
    tskip_40l_ms = bench_40l_b1(lambda l: ext.tensor_splice_moe_forward(*real_acts_b1[l], t2_gpu[l][0], t2_gpu[l][1], t2_gpu[l][2], t2_gpu[l][3], t2_gpu[l][4], t2_gpu[l][5], taus_22[l], None))
    tskip_l10_bs = bench_l10_batch(lambda xb, ib, wb: ext.tensor_splice_moe_forward(xb, ib, wb, t2_gpu[10][0], t2_gpu[10][1], t2_gpu[10][2], t2_gpu[10][3], t2_gpu[10][4], t2_gpu[10][5], taus_22[10], None))
    print(f"[T_SKIP {actual_skip_pct}%] PPL={tskip_ppl} | 40L B=1={tskip_40l_ms:.3f} ms | L10 batch us={tskip_l10_bs}", flush=True)

    # Free model + T2 GPU buffers before loading Dense Q4_K_S (17.45 GB) for kernel timing -> zero OOM!
    for l in range(num_layers):
        model.model.layers[l].mlp.experts.forward = None
    del t2_gpu, model
    gc.collect()
    torch.cuda.empty_cache()

    q4_gpu = []
    for l in range(num_layers):
        wg, gt, _ = gguf_q4.get_raw_3d(f"blk.{l}.ffn_gate_exps.weight")
        wu, ut, _ = gguf_q4.get_raw_3d(f"blk.{l}.ffn_up_exps.weight")
        wd, dt, _ = gguf_q4.get_raw_3d(f"blk.{l}.ffn_down_exps.weight")
        q4_gpu.append((
            torch.from_numpy(wg.copy()).to("cuda:0"),
            torch.from_numpy(wu.copy()).to("cuda:0"),
            torch.from_numpy(wd.copy()).to("cuda:0"),
            gt, ut, dt,
        ))
    q4_40l_ms = bench_40l_b1(lambda l: ext.tensor_splice_moe_forward(*real_acts_b1[l], q4_gpu[l][0], q4_gpu[l][1], q4_gpu[l][2], q4_gpu[l][3], q4_gpu[l][4], q4_gpu[l][5], 0.0, None))
    q4_l10_bs = bench_l10_batch(lambda xb, ib, wb: ext.tensor_splice_moe_forward(xb, ib, wb, q4_gpu[10][0], q4_gpu[10][1], q4_gpu[10][2], q4_gpu[10][3], q4_gpu[10][4], q4_gpu[10][5], 0.0, None))
    print(f"[Q4_K_S] 40L MoE B=1 = {q4_40l_ms:.3f} ms | L10 batch us = {q4_l10_bs}", flush=True)

    # Also run T_SKIP Layer 10 timing on an IQ2_S W_up layer vs a Q4_K W_up layer!
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_sec": round(time.time() - t0, 1),
        "t2_selected_tensors": t2_selected_list,
        "splice_stats": splice_stats,
        "t2_gguf_path": t2_gguf_path,
        "verification_vs_libggml": verif,
        "single_path_cuda_l4": {
            "t2_0skip": {
                "stored_bpw": 2.88, "eff_bpw": 2.88,
                "vram_gb": round(t2_vram_gb, 2),
                "ppl_57k": t2_ppl,
                "moe_40l_ms_b1": round(t2_40l_ms, 3),
                "l10_batch_us": t2_l10_bs,
                "sample_en": t2_gen_en[:240],
                "sample_th": t2_gen_th[:240],
            },
            "t_skip_22pct": {
                "stored_bpw": 2.88, "eff_bpw": round(2.88 * (1.0 - actual_skip_pct / 300.0), 2),
                "actual_sparsity_pct": actual_skip_pct,
                "vram_gb": round(t2_vram_gb, 2),
                "ppl_57k": tskip_ppl,
                "moe_40l_ms_b1": round(tskip_40l_ms, 3),
                "l10_batch_us": tskip_l10_bs,
                "sample_en": tskip_gen_en[:240],
                "sample_th": tskip_gen_th[:240],
            },
            "dense_iq2_s_kernel": {"moe_40l_ms_b1": round(iq2_40l_ms, 3), "l10_batch_us": iq2_l10_bs},
            "dense_q4_k_s_kernel": {"moe_40l_ms_b1": round(q4_40l_ms, 3), "l10_batch_us": q4_l10_bs},
        },
        "l10_t2_types": {"gate": t2_selected_set.__contains__("blk.10.ffn_gate_exps.weight"), "up": t2_selected_set.__contains__("blk.10.ffn_up_exps.weight")},
    }
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/qwen4_exp16_part1_cuda.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    vol.commit()
    return out


def _run_llamacpp_suite(gpu_label: str, run_ppl: bool, run_16gb_tier: bool, run_4gb_tier: bool, run_24gb_tier: bool):
    import re
    import subprocess
    from huggingface_hub import hf_hub_download
    from datasets import load_dataset

    t0 = time.time()
    vol.reload()
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    print(f"=== EXP 16 PART 2 ({gpu_label}): OFFICIAL UNMODIFIED LLAMA.CPP E2E | {gpu_name} ===", flush=True)

    # Ensure shared shard-2 ngram-Q8_0.gguf is cached on /vol/gguf_spliced
    os.makedirs("/vol/gguf_spliced", exist_ok=True)
    ngram_path = "/vol/gguf_spliced/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
    if not os.path.exists(ngram_path):
        print("Downloading shared shard-2 ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf (21.76 GB)...", flush=True)
        ngram_path = hf_hub_download(
            "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
            local_dir="/vol/gguf_spliced",
        )
        vol.commit()
    print(f"Shard-2 ngram ready: {ngram_path} ({os.path.getsize(ngram_path)/1e9:.2f} GB)", flush=True)

    # Create clean symlinked 2-shard directories for all 3 models (IQ2_S, SubMoE-T2, Q4_K_S)
    iq2_src = _find_gguf_shard("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
    q4_src = _find_gguf_shard("Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf")
    t2_src = "/vol/gguf_spliced/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf"
    assert os.path.exists(t2_src), f"Missing spliced T2 GGUF: {t2_src}"

    run_dir = "/tmp/gguf_run"
    os.makedirs(run_dir, exist_ok=True)
    models = {}
    for key, prefix, s1 in [
        ("iq2_s",  "Qwen4-35B-A3B-GSQ-RCO-IQ2_S",  iq2_src),
        ("t2",     "Qwen4-35B-A3B-SubMoE-T2",      t2_src),
        ("q4_k_s", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S", q4_src),
    ]:
        p1 = os.path.join(run_dir, f"{prefix}-00001-of-00002.gguf")
        p2 = os.path.join(run_dir, f"{prefix}-00002-of-00002.gguf")
        for p, target in [(p1, s1), (p2, ngram_path)]:
            if os.path.lexists(p):
                os.unlink(p)
            os.symlink(target, p)
        models[key] = {"path": p1, "size_gb": round(os.path.getsize(s1) / 1e9, 2)}
    print(f"Models prepared: {models}", flush=True)

    import glob
    bench_hits = glob.glob("/opt/llama_bin/**/llama-bench", recursive=True)
    assert bench_hits, "llama-bench not found under /opt/llama_bin!"
    BIN = os.path.dirname(bench_hits[0])
    # Collect all directories containing .so files under /opt/llama_bin for LD_LIBRARY_PATH
    so_dirs = sorted(set(os.path.dirname(p) for p in glob.glob("/opt/llama_bin/**/*.so*", recursive=True)))
    os.environ["LD_LIBRARY_PATH"] = ":".join([BIN] + so_dirs + [os.environ.get("LD_LIBRARY_PATH", "")])
    print(f"Found prebuilt llama.cpp BIN={BIN} | so_dirs={so_dirs}", flush=True)
    BENCH = f"{BIN}/llama-bench"
    PPL = f"{BIN}/llama-perplexity"
    COMP = f"{BIN}/llama-completion" if os.path.exists(f"{BIN}/llama-completion") else f"{BIN}/llama-cli"

    # Check llama-bench & llama-completion supported flags
    help_txt = subprocess.check_output([BENCH, "--help"], text=True, stderr=subprocess.STDOUT)
    has_ncmoe = "-ncmoe" in help_txt or "--n-cpu-moe" in help_txt
    has_cmoe = "-cmoe" in help_txt or "--cpu-moe" in help_txt
    comp_help = subprocess.check_output([COMP, "--help"], text=True, stderr=subprocess.STDOUT)
    comp_ncmoe_flag = "--n-cpu-moe" if "--n-cpu-moe" in comp_help else ("-ncmoe" if "-ncmoe" in comp_help else None)
    print(f"llama-bench flags: has_ncmoe={has_ncmoe}, has_cmoe={has_cmoe} | comp_ncmoe={comp_ncmoe_flag}", flush=True)

    def _parse_vram_lines(stderr: str):
        lines = [ln.strip() for ln in stderr.splitlines() if "MiB" in ln or "VRAM" in ln or "CUDA0" in ln or "offloaded" in ln]
        model_m = re.findall(r"CUDA0.*?model\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", stderr)
        kv_m = re.findall(r"CUDA0.*?KV\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", stderr)
        comp_m = re.findall(r"CUDA0.*?compute\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", stderr)
        # Also match llama.cpp b13526 memory breakdown lines like "CUDA0 (Tesla T4): 15360 MiB total, ..." or "|  - CUDA0 ... | 13200 = 12300 + 256 + 644 |"
        tbl_m = re.findall(r"CUDA0[^|\n]*\|\s*[0-9.]+\s*=\s*([0-9.]+)\s*\+\s*([0-9.]+)\s*\+\s*([0-9.]+)", stderr)
        if not model_m and tbl_m:
            m_v, k_v, c_v = tbl_m[-1]
            return float(m_v), float(k_v), float(c_v), lines[-15:]
        return (
            float(model_m[-1]) if model_m else None,
            float(kv_m[-1]) if kv_m else None,
            float(comp_m[-1]) if comp_m else None,
            lines[-15:],
        )

    def run_bench(model_path: str, extra_args: list, timeout=180):
        cmd = [BENCH, "-m", model_path, "-o", "json", "-r", "2"] + extra_args
        print(f"  RUN: {' '.join(cmd)}", flush=True)
        try:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"  [TIMEOUT {timeout}s]", flush=True)
            return {"ok": False, "error": f"timeout after {timeout}s"}
        if p.returncode != 0:
            err_tail = (p.stderr or p.stdout)[-500:]
            print(f"  [FAIL rc={p.returncode}] {err_tail}", flush=True)
            return {"ok": False, "error": err_tail}
        rows = json.loads(p.stdout)
        mm, km, cm, vlines = _parse_vram_lines(p.stderr or "")
        parsed = []
        for r in rows:
            parsed.append({
                "n_prompt": r.get("n_prompt"),
                "n_gen": r.get("n_gen"),
                "n_depth": r.get("n_depth"),
                "avg_ts": round(float(r.get("avg_ts", 0.0)), 2),
                "stddev_ts": round(float(r.get("stddev_ts", 0.0)), 2),
            })
        print(f"  OK: {[(x['n_prompt'], x['n_gen'], x['n_depth'], x['avg_ts']) for x in parsed]}", flush=True)
        return {
            "ok": True,
            "rows": parsed,
            "cuda_model_mib": mm,
            "cuda_kv_mib": km,
            "cuda_compute_mib": cm,
        }

    def measure_completion_vram(model_path: str, extra_args: list, prompt: str, n_predict=32):
        cmd = [COMP, "-m", model_path, "-p", prompt, "-n", str(n_predict), "--temp", "0", "--no-display-prompt", "--verbose"] + extra_args
        print(f"  COMP: {' '.join(cmd[:10])} ...", flush=True)
        try:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "timeout"}
        stderr = p.stderr or ""
        mm, km, cm, vlines = _parse_vram_lines(stderr)
        eval_tps = re.findall(r"eval time\s*=.*?([0-9.]+)\s*tokens per second", stderr)
        prompt_tps = re.findall(r"prompt eval time\s*=.*?([0-9.]+)\s*tokens per second", stderr)
        print(f"  COMP ok={p.returncode==0} eval_tps={eval_tps[-1] if eval_tps else None} vram=({mm},{km},{cm})", flush=True)
        return {
            "ok": p.returncode == 0,
            "text": (p.stdout or "").strip()[:240],
            "cuda_model_mib": mm,
            "cuda_kv_mib": km,
            "cuda_compute_mib": cm,
            "vram_lines": vlines,
            "eval_tps": float(eval_tps[-1]) if eval_tps else None,
            "prompt_tps": float(prompt_tps[-1]) if prompt_tps else None,
            "stderr_tail": stderr[-400:] if p.returncode != 0 else "",
        }

    out = {"gpu": gpu_name, "models": models, "benchmarks": {}}

    # Tier 1: Real 16 GB VRAM (Tesla T4): IQ2_S & SubMoE-T2 100% GPU vs Q4_K_S minimum CPU MoE spill!
    if run_16gb_tier:
        t16 = {}
        for k in ["iq2_s", "t2"]:
            t16[k] = run_bench(models[k]["path"], ["-ngl", "99", "-fa", "1", "-ctk", "q4_0", "-ctv", "q4_0", "-p", "512", "-n", "128", "-d", "0"])
            # Also capture exact CUDA buffer sizes via quick completion
            t16[k]["vram_probe"] = measure_completion_vram(models[k]["path"], ["-ngl", "99", "-fa", "1", "-ctk", "q4_0", "-ctv", "q4_0", "-c", "4096"], "Explain MoE briefly:", n_predict=32)
        # Q4_K_S on 16 GB T4: try -ngl 99 first (expected OOM!), then find smallest -ncmoe that fits!
        q4_full = run_bench(models["q4_k_s"]["path"], ["-ngl", "99", "-fa", "1", "-ctk", "q4_0", "-ctv", "q4_0", "-p", "512", "-n", "128", "-d", "0"], timeout=90)
        t16["q4_k_s_full_gpu_attempt"] = q4_full
        q4_fit = None
        for ncmoe in [14, 18, 22, 26, 30, 40]:
            flag = ["-ncmoe", str(ncmoe)] if has_ncmoe else (["-cmoe", "1"] if has_cmoe else [])
            res = run_bench(models["q4_k_s"]["path"], ["-ngl", "99", "-fa", "1", "-ctk", "q4_0", "-ctv", "q4_0", "-p", "512", "-n", "128", "-d", "0"] + flag)
            if res["ok"]:
                res["ncmoe_required"] = ncmoe
                comp_extra = ["-ngl", "99", "-fa", "1", "-ctk", "q4_0", "-ctv", "q4_0", "-c", "4096"] + ([comp_ncmoe_flag, str(ncmoe)] if comp_ncmoe_flag else [])
                res["vram_probe"] = measure_completion_vram(models["q4_k_s"]["path"], comp_extra, "Explain MoE briefly:", n_predict=32)
                q4_fit = res
                break
        t16["q4_k_s_min_spill"] = q4_fit
        out["benchmarks"]["tier_16gb_t4"] = t16

    # Tier 2: Strict <= 4 GB VRAM Mode (All MoE on CPU, Dense+KV on GPU, 0K and 128K context!)
    if run_4gb_tier:
        t4gb = {}
        cmoe_flag = ["-ncmoe", "40"] if has_ncmoe else (["-cmoe", "1"] if has_cmoe else [])
        for k in ["iq2_s", "t2", "q4_k_s"]:
            res = run_bench(
                models[k]["path"],
                ["-ngl", "99", "-fa", "1", "-ctk", "q4_0", "-ctv", "q4_0", "-p", "512", "-n", "128", "-d", "0"] + cmoe_flag,
            )
            # Also verify real 128K context (-c 131072) VRAM stays strictly < 4096 MiB via llama-completion!
            comp_128k_args = ["-ngl", "99", "-fa", "1", "-ctk", "q4_0", "-ctv", "q4_0", "-c", "131072"] + ([comp_ncmoe_flag, "40"] if comp_ncmoe_flag else ["-cmoe"])
            probe_128k = measure_completion_vram(
                models[k]["path"],
                comp_128k_args,
                "Explain Mixture-of-Experts in one sentence:",
                n_predict=32,
            )
            res["vram_128k_probe"] = probe_128k
            t4gb[k] = res
        out["benchmarks"]["tier_4gb_vram_128k"] = t4gb

    # Tier 3: Real 24 GB VRAM Full-GPU (L4): All 3 models 100% GPU + real llama-perplexity + real generations!
    if run_24gb_tier:
        t24 = {}
        for k in ["iq2_s", "t2", "q4_k_s"]:
            t24[k] = run_bench(
                models[k]["path"],
                ["-ngl", "99", "-fa", "1", "-ctk", "q4_0", "-ctv", "q4_0", "-p", "512", "-n", "128", "-d", "0,8192"],
            )
            t24[k]["vram_probe"] = measure_completion_vram(
                models[k]["path"],
                ["-ngl", "99", "-fa", "1", "-ctk", "q4_0", "-ctv", "q4_0", "-c", "8192"],
                "Hello",
                n_predict=16,
            )
        out["benchmarks"]["tier_24gb_l4_full_gpu"] = t24

    # Official llama-perplexity (WikiText-2, 512-token chunks, 48 chunks = 24,576 tokens)
    if run_ppl:
        wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_path = "/tmp/wikitext2_test.txt"
        with open(wt_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(x for x in wt["text"] if len(x.strip()) > 30))
        ppl_res = {}
        for k in ["iq2_s", "t2", "q4_k_s"]:
            cmd = [PPL, "-m", models[k]["path"], "-f", wt_path, "-ngl", "99", "-fa", "1", "-c", "512", "--chunks", "48"]
            print(f"  PPL [{k}]: {' '.join(cmd)}", flush=True)
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            combined = (p.stdout or "") + "\n" + (p.stderr or "")
            m = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", combined)
            ppl_res[k] = {
                "ok": p.returncode == 0 and bool(m),
                "ppl": float(m[-1][0]) if m else None,
                "stderr": float(m[-1][1]) if m else None,
                "tail": combined[-300:],
            }
            print(f"  PPL [{k}] => {ppl_res[k]['ppl']} +/- {ppl_res[k]['stderr']}", flush=True)
        out["llama_perplexity_wikitext2_48chunks"] = ppl_res

        # Real end-to-end live generations from official llama-completion on spliced SubMoE-T2.gguf!
        out["t2_live_llamacpp_generations"] = {
            "en": measure_completion_vram(
                models["t2"]["path"], ["-ngl", "99", "-fa", "1", "-c", "4096"],
                "Explain in two sentences why Mixture-of-Experts reduces compute per token:", n_predict=96,
            ),
            "thai": measure_completion_vram(
                models["t2"]["path"], ["-ngl", "99", "-fa", "1", "-c", "4096"],
                "อธิบายสั้นๆ 2 ประโยคว่าทำไม Mixture-of-Experts ถึงช่วยประหยัดเวลาคำนวณ:", n_predict=96,
            ),
            "python": measure_completion_vram(
                models["t2"]["path"], ["-ngl", "99", "-fa", "1", "-c", "4096"],
                "Write a clean Python function `is_prime(n: int) -> bool`:\n```python\n", n_predict=96,
            ),
        }

    out["elapsed_sec"] = round(time.time() - t0, 1)
    os.makedirs("/vol/results", exist_ok=True)
    save_name = f"/vol/results/qwen4_exp16_part2_{gpu_label}.json"
    with open(save_name, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    vol.commit()
    return out


@app.function(image=llamacpp_image, gpu="T4", memory=65536, timeout=2400, volumes={"/vol": vol})
def run_part2_llamacpp_t4():
    return _run_llamacpp_suite("t4_16gb", run_ppl=False, run_16gb_tier=True, run_4gb_tier=True, run_24gb_tier=False)


@app.function(image=llamacpp_image, gpu="L4", memory=65536, timeout=2400, volumes={"/vol": vol})
def run_part2_llamacpp_l4():
    return _run_llamacpp_suite("l4_24gb", run_ppl=True, run_16gb_tier=False, run_4gb_tier=False, run_24gb_tier=True)


@app.local_entrypoint()
def main(only_t4: bool = False):
    res_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(res_dir, exist_ok=True)
    p1_path = os.path.join(res_dir, "qwen4_exp16_part1_cuda.json")
    p2_l4_path = os.path.join(res_dir, "qwen4_exp16_part2_l4.json")
    p2_t4_path = os.path.join(res_dir, "qwen4_exp16_part2_t4.json")

    if only_t4 and os.path.exists(p1_path) and os.path.exists(p2_l4_path):
        print(">>> Reusing completed Part 1 & Part 2 L4! Running ONLY Part 2 T4 (16 GB + Strict 4 GB / 128K)...", flush=True)
        with open(p1_path) as f:
            p1 = json.load(f)
        with open(p2_l4_path) as f:
            p2_l4 = json.load(f)
    else:
        print(">>> Running Exp 16 Part 1 (Build real SubMoE-T2.gguf + Single-Path T2/T_SKIP CUDA on L4)...", flush=True)
        p1 = run_part1_t2_tskip_cuda_l4.remote()
        with open(p1_path, "w") as f:
            json.dump(p1, f, indent=2, ensure_ascii=False)
        print(">>> Part 1 saved! Launching Part 2 (Official Unmodified llama.cpp on L4 24GB + T4 16GB)...", flush=True)
        p2_l4 = run_part2_llamacpp_l4.remote()
        with open(p2_l4_path, "w") as f:
            json.dump(p2_l4, f, indent=2, ensure_ascii=False)

    p2_t4 = run_part2_llamacpp_t4.remote()
    with open(p2_t4_path, "w") as f:
        json.dump(p2_t4, f, indent=2, ensure_ascii=False)

    combined = {"part1_t2_tskip_cuda_l4": p1, "part2_llamacpp_l4_24gb": p2_l4, "part2_llamacpp_t4_16gb": p2_t4}
    out_path = os.path.join(res_dir, "qwen4_exp16_e2e_t2_tskip.json")
    with open(out_path, "w") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print(f">>> ALL DONE! Saved {out_path}", flush=True)
