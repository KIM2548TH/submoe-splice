"""
Standard Downstream Accuracy Benchmarks (ARC-Challenge, MMLU-STEM/CS, GSM8K)
for Qwen/Qwen4-35B-A3B comparing REAL Official GGUFs vs OURS (Zero-Requantize Row-Splice + Hot-Protected Cold-Skip).
"""

import ctypes
import json
import math
import os
import re
import struct
import time
import types
from concurrent.futures import ThreadPoolExecutor
import modal

app = modal.App("qwen4-standard-benchmarks")
vol = modal.Volume.from_name("qwen4-research-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ca-certificates")
    .pip_install(
        "torch>=2.6.0",
        "accelerate>=1.3.0",
        "safetensors>=0.5.0",
        "huggingface_hub[hf_transfer,hf_xet]>=0.30.0",
        "datasets>=3.0.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "scikit-learn>=1.5.0",
        "einops>=0.8.0",
        "sentencepiece",
        "protobuf",
    )
    .pip_install("git+https://github.com/huggingface/transformers.git")
    .pip_install("tiktoken", "blobfile")
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file(
        os.environ.get("SUBMOE_GGML_LIB", "libggml-base.so"),
        "/root/libggml-base.so",
    )
)


class FastGGUFReader:
    def __init__(self, path: str, lib_path: str = "/root/libggml-base.so"):
        self.path = path
        self.lib = ctypes.CDLL(lib_path)
        self.lib.ggml_type_name.restype = ctypes.c_char_p
        self.lib.ggml_type_name.argtypes = [ctypes.c_int]
        self.lib.ggml_blck_size.restype = ctypes.c_int64
        self.lib.ggml_blck_size.argtypes = [ctypes.c_int]
        self.lib.ggml_type_size.restype = ctypes.c_size_t
        self.lib.ggml_type_size.argtypes = [ctypes.c_int]
        self.tensors = {}
        self._parse_header()

    def _parse_header(self):
        with open(self.path, "rb") as f:
            magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
            assert magic == b"GGUF"

            def read_str():
                return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")

            def skip_val(t):
                sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if t in sizes:
                    f.seek(sizes[t], 1)
                elif t == 8:
                    read_str()
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in sizes:
                        f.seek(sizes[et] * cnt, 1)
                    else:
                        for _ in range(cnt):
                            skip_val(et)

            align = 32
            for _ in range(n_kv):
                k = read_str()
                t = struct.unpack("<I", f.read(4))[0]
                if k == "general.alignment" and t == 4:
                    align = struct.unpack("<I", f.read(4))[0]
                else:
                    skip_val(t)

            entries = []
            for _ in range(n_tensors):
                name = read_str()
                ndim = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
                ttype, rel_off = struct.unpack("<IQ", f.read(12))
                entries.append((name, dims, ttype, rel_off))

            data_start = ((f.tell() + align - 1) // align) * align
            for name, dims, ttype, rel_off in entries:
                tname = self.lib.ggml_type_name(ttype).decode()
                bs = self.lib.ggml_blck_size(ttype)
                ts = self.lib.ggml_type_size(ttype)
                nelem = 1
                for d in dims:
                    nelem *= d
                nbytes = (nelem // bs) * ts
                self.tensors[name] = (dims, ttype, data_start + rel_off, nbytes, tname)

    def dequantize_tensor(self, name: str):
        import numpy as np
        import torch

        dims, ttype, abs_off, nbytes, tname = self.tensors[name]
        with open(self.path, "rb") as f:
            f.seek(abs_off)
            raw = f.read(nbytes)
        shape = tuple(reversed(dims))
        nelem = 1
        for d in shape:
            nelem *= d
        if tname == "f32":
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)).to(torch.bfloat16)
        elif tname == "f16":
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy().reshape(shape)).to(torch.bfloat16)
        elif tname == "bf16":
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)
        fn = getattr(self.lib, f"dequantize_row_{tname}")
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        out = np.empty(nelem, dtype=np.float32)
        fn(raw, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nelem)
        return torch.from_numpy(out.reshape(shape)).to(torch.bfloat16)


@app.function(
    image=image,
    gpu="H200",
    cpu=16.0,
    memory=196608,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_standard_benchmarks():
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    t_start = time.time()
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    MODEL_ID = "Qwen/Qwen4-35B-A3B"

    print("=" * 84, flush=True)
    print("STANDARD BENCHMARKS: ARC-Challenge (200Q) + MMLU-STEM/CS (200Q) + GSM8K (24Q)", flush=True)
    print("=" * 84, flush=True)

    # 1. Open cached GGUFs
    gguf_specs = {
        "unsloth_q4_k_m":  ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
        "unsloth_iq2_xxs": ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
        "unsloth_iq1_s":   ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"),
        "ista_iq2_s":      ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"),
        "ista_q4_k_s":     ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"),
    }
    readers = {k: FastGGUFReader(hf_hub_download(repo_id=r, filename=f, cache_dir="/vol/gguf_cache")) for k, (r, f) in gguf_specs.items()}

    # 2. Load cached BF16 model + datasets
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer-compat")
    model = Qwen4MoeForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "136GiB", "cpu": "160GiB"},
    )
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    num_experts = model.config.num_experts
    d_ff = model.config.moe_intermediate_size

    # Load standard datasets (200 ARC-C + 200 MMLU-STEM + 24 GSM8K batched!)
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = [x for x in arc_ds if len(x["choices"]["label"]) == 4][:200]

    mmlu_cs = load_dataset("cais/mmlu", "college_computer_science", split="test")
    mmlu_math = load_dataset("cais/mmlu", "high_school_mathematics", split="test")
    mmlu_phys = load_dataset("cais/mmlu", "college_physics", split="test")
    mmlu_items = list(mmlu_cs)[:80] + list(mmlu_math)[:60] + list(mmlu_phys)[:60]

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = list(gsm_ds)[:24]

    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_val_text = "\n\n".join([x for x in wt_val["text"] if len(x.strip()) > 30])
    cal_ids = tokenizer.encode(wt_val_text, add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i : i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]
    print(f"  Loaded ARC-C={len(arc_items)}, MMLU-STEM={len(mmlu_items)}, GSM8K={len(gsm_items)}", flush=True)

    # Instrumentation controller
    class Controller:
        def __init__(self):
            self.mode = "normal"
            self.neuron_energy = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.float32)
            self.gate_samples = [[] for _ in range(num_layers)]
            self.taus = None
            self.hot_mask = None

    ctrl = Controller()

    def make_experts_forward(layer_idx: int):
        def instrumented_forward(self, hidden_states, top_k_index, top_k_weights):
            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            g_buf = []
            for e_t in expert_hit:
                e_idx = int(e_t[0].item())
                if e_idx == self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                x = hidden_states[token_idx]
                gate, up = F.linear(x, self.gate_up_proj[e_idx]).chunk(2, dim=-1)
                g_act = self.act_fn(gate)
                z = g_act * up
                if ctrl.mode == "calibrate":
                    ctrl.neuron_energy[layer_idx, e_idx] += z.detach().float().pow(2).sum(dim=0).cpu()
                    if len(g_buf) < 64:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "cold_skip":
                    hm = ctrl.hot_mask[layer_idx, e_idx]
                    keep = hm.unsqueeze(0) | (g_act.abs() >= ctrl.taus[layer_idx])
                    z = z * keep.to(z.dtype)
                out_e = F.linear(z, self.down_proj[e_idx])
                out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))
            if ctrl.mode == "calibrate" and g_buf:
                ctrl.gate_samples[layer_idx].append(torch.cat(g_buf))
            return final_hidden_states
        return instrumented_forward

    for l_idx, layer in enumerate(layers):
        layer.mlp.experts.forward = types.MethodType(make_experts_forward(l_idx), layer.mlp.experts)

    # Calibrate Hot/Cold & gate_taus (45th pct)
    ctrl.mode = "calibrate"
    with torch.no_grad():
        for ch in cal_chunks:
            _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    taus_45 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.45).item()) for l in range(num_layers)]
    ctrl.gate_samples = [[] for _ in range(num_layers)]

    def build_hot_mask(k_hot: int):
        mask = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.bool)
        mask.scatter_(2, torch.topk(ctrl.neuron_energy, k=k_hot, dim=-1).indices, True)
        return mask

    # Fast batched 4-way MC accuracy via next-token letter probability ("A", "B", "C", "D")
    letter_ids = [tokenizer.encode(c, add_special_tokens=False)[-1] for c in ("A", "B", "C", "D")]
    letter_t = torch.tensor(letter_ids, device="cuda:0")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    @torch.no_grad()
    def eval_mc_batched(prompts, gts, bs=16):
        correct = 0
        for i in range(0, len(prompts), bs):
            batch_p = prompts[i : i + bs]
            batch_gt = gts[i : i + bs]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            logits = model(**enc, use_cache=False).logits[:, -1, letter_t]  # [B, 4]
            preds = torch.argmax(logits, dim=-1).tolist()
            for p_idx, gt in zip(preds, batch_gt):
                if ["A", "B", "C", "D"][p_idx] == gt:
                    correct += 1
        return round(correct / len(prompts) * 100.0, 2)

    @torch.no_grad()
    def eval_arc():
        norm_map = {"1": "A", "2": "B", "3": "C", "4": "D", "A": "A", "B": "B", "C": "C", "D": "D"}
        prompts, gts = [], []
        for item in arc_items:
            opts = "\n".join(f"{norm_map.get(lb, lb)}. {tx}" for lb, tx in zip(item["choices"]["label"], item["choices"]["text"]))
            prompts.append(f"<|im_start|>user\nQuestion: {item['question']}\n{opts}\nAnswer with only a single letter (A, B, C, or D).<|im_end|>\n<|im_start|>assistant\n<think></think>\n")
            gts.append(norm_map.get(item["answerKey"], "A"))
        return eval_mc_batched(prompts, gts, bs=32)

    @torch.no_grad()
    def eval_mmlu():
        prompts, gts = [], []
        for item in mmlu_items:
            opts = "\n".join(f"{lb}. {tx}" for lb, tx in zip(["A", "B", "C", "D"], item["choices"]))
            prompts.append(f"<|im_start|>user\nQuestion: {item['question']}\n{opts}\nAnswer with only a single letter (A, B, C, or D).<|im_end|>\n<|im_start|>assistant\n<think></think>\n")
            gts.append(["A", "B", "C", "D"][int(item["answer"])])
        return eval_mc_batched(prompts, gts, bs=32)

    @torch.no_grad()
    def eval_gsm8k():
        correct = 0
        eos_ids = [tokenizer.eos_token_id]
        for extra in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(extra)
            if isinstance(tid, int) and tid not in eos_ids and tid >= 0:
                eos_ids.append(tid)
        # Single full batch (bs=24 on H200 -> 3x faster & max_new_tokens=320 avoids BF16 truncation!)
        bs = 24
        for i in range(0, len(gsm_items), bs):
            batch = gsm_items[i : i + bs]
            prompts = [
                f"<|im_start|>user\nSolve this math problem concisely in 3-6 short lines and end your final line with `#### <number>`.\n\n{it['question']}<|im_end|>\n<|im_start|>assistant\n<think></think>\n"
                for it in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc, max_new_tokens=320, do_sample=False, use_cache=True,
                eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id,
            )
            for j, it in enumerate(batch):
                gt_str = it["answer"].split("####")[-1].strip().replace(",", "")
                txt = tokenizer.decode(out_ids[j, in_len:], skip_special_tokens=True)
                m = re.search(r"####\s*([-+]?[\d,\.]+)", txt)
                if not m:
                    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", txt.replace(",", ""))
                    pred_str = nums[-1] if nums else ""
                else:
                    pred_str = m.group(1).replace(",", "").rstrip(".")
                try:
                    if abs(float(pred_str) - float(gt_str)) < 1e-3:
                        correct += 1
                except Exception:
                    pass
        return round(correct / len(gsm_items) * 100.0, 2)

    @torch.no_grad()
    def load_gguf(r):
        def fn(l):
            return l, torch.cat([r.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), r.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")], dim=1), r.dequantize_tensor(f"blk.{l}.ffn_down_exps.weight")
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to(ex.gate_up_proj.device))
                ex.down_proj.data.copy_(dn.to(ex.down_proj.device))

    @torch.no_grad()
    def load_spliced(hr, cr, dr, hmask):
        def fn(l):
            gh, uh = hr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), hr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
            gc, uc = cr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), cr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
            dc = dr.dequantize_tensor(f"blk.{l}.ffn_down_exps.weight")
            m = hmask[l].unsqueeze(-1)
            return l, torch.cat([torch.where(m, gh, gc), torch.where(m, uh, uc)], dim=1), dc
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to(ex.gate_up_proj.device))
                ex.down_proj.data.copy_(dn.to(ex.down_proj.device))

    results = []
    os.makedirs("/vol/results", exist_ok=True)
    def run_suite(mid, name, stored_bpw, eff_bpw, use_skip=False, hmask_gpu=None):
        t0 = time.time()
        ctrl.mode = "cold_skip" if use_skip else "normal"
        ctrl.taus = taus_45 if use_skip else None
        ctrl.hot_mask = hmask_gpu if use_skip else None
        arc = eval_arc()
        mmlu = eval_mmlu()
        gsm = eval_gsm8k()
        ctrl.mode = "normal"
        avg = round((arc + mmlu + gsm) / 3.0, 2)
        rec = {"id": mid, "name": name, "stored_bpw": stored_bpw, "eff_bpw": eff_bpw, "arc_c": arc, "mmlu_stem": mmlu, "gsm8k": gsm, "avg": avg}
        results.append(rec)
        print(f"  [{mid}] {name:50s} | Eff={eff_bpw:5.2f}b | ARC-C={arc:5.1f}% | MMLU-STEM={mmlu:5.1f}% | GSM8K={gsm:5.1f}% | AVG={avg:5.1f}% [{time.time()-t0:.1f}s]", flush=True)
        # Incremental checkpoint commit so disconnect never loses progress
        snap = {"meta": {"gpu": torch.cuda.get_device_name(0), "runtime_sec": round(time.time() - t_start, 1), "n_arc": len(arc_items), "n_mmlu": len(mmlu_items), "n_gsm8k": len(gsm_items)}, "results": results}
        with open("/vol/results/qwen4_standard_benchmarks.json", "w") as f:
            json.dump(snap, f, indent=2)
        vol.commit()

    # 1) BF16 Ground Truth
    run_suite("B0", "BF16 Ground Truth", 16.00, 16.00)
    # 2) Official Unsloth UD-Q4_K_M (4-bit Reference!)
    load_gguf(readers["unsloth_q4_k_m"])
    run_suite("B1", "OFFICIAL Unsloth UD-Q4_K_M", 5.00, 5.00)
    # 3) Official Unsloth UD-IQ2_XXS
    load_gguf(readers["unsloth_iq2_xxs"])
    run_suite("B2", "OFFICIAL Unsloth UD-IQ2_XXS", 2.31, 2.31)
    # 4) Official ISTA-DASLab GSQ-RCO-IQ2_S
    load_gguf(readers["ista_iq2_s"])
    run_suite("B3", "OFFICIAL ISTA-DASLab GSQ-RCO-IQ2_S", 2.50, 2.50)
    # 5) OURS Sweet Spot A3 (GSQ-RCO 31%Q4+69%IQ2_S + Hot-Protected Cold-Skip)
    m31 = build_hot_mask(160)
    load_spliced(readers["ista_q4_k_s"], readers["ista_iq2_s"], readers["ista_iq2_s"], m31)
    run_suite("B4", "OURS A3: GSQ-RCO Splice + Hot-Prot Cold-Skip", 2.88, 2.33, True, m31.to("cuda:0"))
    # 6) OURS Ultra-Light A4 (25% GSQ-Q4 + 75% IQ1_S + Hot-Protected Cold-Skip)
    m25 = build_hot_mask(128)
    load_spliced(readers["ista_q4_k_s"], readers["unsloth_iq1_s"], readers["unsloth_iq1_s"], m25)
    run_suite("B5", "OURS A4: Ultra-Light 25%Q4+75%IQ1_S + Cold-Skip", 2.25, 1.81, True, m25.to("cuda:0"))

    final = {"meta": {"gpu": torch.cuda.get_device_name(0), "runtime_sec": round(time.time() - t_start, 1), "n_arc": len(arc_items), "n_mmlu": len(mmlu_items), "n_gsm8k": len(gsm_items)}, "results": results}
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/qwen4_standard_benchmarks.json", "w") as f:
        json.dump(final, f, indent=2)
    vol.commit()
    print(f"\nDONE in {time.time() - t_start:.1f}s!", flush=True)
    return final


@app.local_entrypoint()
def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
    res = run_standard_benchmarks.remote()
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_standard_benchmarks.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("Saved to results/qwen4_standard_benchmarks.json")
