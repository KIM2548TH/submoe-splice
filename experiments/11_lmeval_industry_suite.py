"""
Official Industry Benchmark Suite via EleutherAI `lm-evaluation-harness` (`lm-eval`) on NVIDIA H200
using 100% real dequantized official GGUF bytes (`libggml-base.so`).

Evaluates 5 models across 5 canonical industry benchmarks (1,885 questions/model, 9,425 total):
  - arc_challenge : 500Q (acc_norm)
  - winogrande    : 500Q (acc)
  - hellaswag     : 300Q (acc_norm)
  - boolq         : 300Q (acc)
  - mmlu          : ALL 57 subjects x 5Q = 285Q (acc)

Models:
  L0: BF16 Ground Truth (16.00 bpw)
  L1: OFFICIAL Unsloth UD-Q4_K_M (5.00 bpw)
  L2: OFFICIAL Unsloth UD-IQ2_XXS (2.31 bpw)
  L3: OFFICIAL ISTA-DASLab GSQ-RCO-IQ2_S (2.50 bpw)
  L4: OURS A3: GSQ-RCO 31.25% Q4_K_S + 68.75% IQ2_S + Hot-Protected Cold-Only Gate-Skip (2.33 eff bpw)
"""

import json
import os
import time
import modal

app = modal.App("submoe-lmeval-industry-suite")
vol = modal.Volume.from_name("qwen4-research-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.3.0",
        "accelerate>=1.3.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.28.0",
        "lm-eval>=0.4.7",
        "numpy",
    )
    .env({"HF_HOME": "/vol/hf_cache", "HF_HUB_CACHE": "/vol/hf_cache/hub", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(
        os.environ.get("SUBMOE_GGML_LIB", "libggml-base.so"),
        remote_path="/root/libggml-base.so",
    )
)

MODEL_ID = "Qwen/Qwen4-35B-A3B"


@app.function(image=image, gpu="H200", memory=196608, timeout=3600, volumes={"/vol": vol})
def run_lmeval_suite():
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/vol/hf_cache/hub"
    import ctypes
    import mmap
    import struct
    import types
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    os.environ["HF_HOME"] = "/vol/hf_cache"
    t_start = time.time()

    libggml = ctypes.CDLL("/root/libggml-base.so")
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
            ("from_float_ref", ctypes.c_void_p),
        ]

    libggml.ggml_get_type_traits.restype = ctypes.POINTER(GgmlTypeTraits)

    class FastGGUFReader:
        SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def __init__(self, path: str):
            self.f = open(path, "rb")
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
            self.tensors = {}
            self._parse()

        def _read_u32(self, p): return struct.unpack_from("<I", self.mm, p)[0], p + 4
        def _read_u64(self, p): return struct.unpack_from("<Q", self.mm, p)[0], p + 8
        def _read_str(self, p):
            n, p = self._read_u64(p)
            return self.mm[p : p + n].decode("utf-8", errors="replace"), p + n
        def _skip_val(self, p, vt):
            if vt == 8:
                _, p = self._read_str(p); return p
            if vt == 9:
                et, p = self._read_u32(p); cnt, p = self._read_u64(p)
                if et == 8:
                    for _ in range(cnt): _, p = self._read_str(p)
                else:
                    p += cnt * self.SCALAR_SIZES[et]
                return p
            return p + self.SCALAR_SIZES[vt]

        def _parse(self):
            p = 4
            _, p = self._read_u32(p)
            n_t, p = self._read_u64(p)
            n_kv, p = self._read_u64(p)
            align = 32
            for _ in range(n_kv):
                k, p = self._read_str(p); vt, p = self._read_u32(p)
                if k == "general.alignment" and vt == 4:
                    align, p = self._read_u32(p)
                else:
                    p = self._skip_val(p, vt)
            for _ in range(n_t):
                name, p = self._read_str(p); nd, p = self._read_u32(p)
                dims = []
                for _ in range(nd):
                    d, p = self._read_u64(p); dims.append(d)
                tt, p = self._read_u32(p); off, p = self._read_u64(p)
                self.tensors[name] = (dims, tt, off)
            self.data_off = ((p + align - 1) // align) * align

        def dequantize_tensor(self, name: str) -> torch.Tensor:
            dims, tt, off = self.tensors[name]
            n_elem = int(np.prod(dims))
            bs = int(libggml.ggml_blck_size(tt))
            ts = int(libggml.ggml_type_size(tt))
            n_bytes = (n_elem // bs) * ts
            raw = memoryview(self.mm)[self.data_off + off : self.data_off + off + n_bytes]
            out_np = np.empty(n_elem, dtype=np.float32)
            tr = libggml.ggml_get_type_traits(tt).contents
            src_arr = (ctypes.c_char * n_bytes).from_buffer_copy(raw)
            tr.to_float(ctypes.cast(src_arr, ctypes.c_void_p), out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_elem)
            return torch.from_numpy(out_np.reshape(tuple(reversed(dims)))).to(torch.bfloat16)

    print("=" * 94, flush=True)
    print("OFFICIAL ELEUTHERAI LM-EVAL-HARNESS SUITE (ARC-C 500Q | WinoGrande 500Q | HellaSwag 300Q | BoolQ 300Q | MMLU 57-Subj 285Q)", flush=True)
    print("=" * 94, flush=True)

    gguf_specs = {
        "unsloth_q4_k_m":  ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
        "unsloth_iq2_xxs": ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
        "ista_iq2_s":      ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"),
        "ista_q4_k_s":     ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"),
    }
    readers = {k: FastGGUFReader(hf_hub_download(repo_id=r, filename=f, cache_dir="/vol/gguf_cache")) for k, (r, f) in gguf_specs.items()}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = Qwen4MoeForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto", max_memory={0: "136GiB", "cpu": "160GiB"},
    )
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    num_experts = model.config.num_experts
    d_ff = model.config.moe_intermediate_size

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

    # Calibrate Hot/Cold & gate_taus on WikiText-2 validation (4096 tokens)
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    cal_ids = tokenizer.encode("\n\n".join([x for x in wt_val["text"] if len(x.strip()) > 30]), add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i : i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]
    ctrl.mode = "calibrate"
    with torch.no_grad():
        for ch in cal_chunks:
            _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    taus_45 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.45).item()) for l in range(num_layers)]
    ctrl.gate_samples = [[] for _ in range(num_layers)]
    m31 = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.bool)
    m31.scatter_(2, torch.topk(ctrl.neuron_energy, k=160, dim=-1).indices, True)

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
    def load_spliced(hr, cr, hmask):
        def fn(l):
            gh, uh = hr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), hr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
            gc, uc = cr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), cr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
            dc = cr.dequantize_tensor(f"blk.{l}.ffn_down_exps.weight")
            m = hmask[l].unsqueeze(-1)
            return l, torch.cat([torch.where(m, gh, gc), torch.where(m, uh, uc)], dim=1), dc
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to(ex.gate_up_proj.device))
                ex.down_proj.data.copy_(dn.to(ex.down_proj.device))

    # Wrap live in-memory HF model directly in EleutherAI HFLM (safe batch sizes prevent 248k-vocab log_softmax OOM!)
    hflm_short  = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=32)
    hflm_medium = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=16)
    hflm_long   = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8)

    def get_metric(res_dict, task, keys):
        d = res_dict["results"][task]
        for k in keys:
            if k in d:
                return round(float(d[k]) * 100.0, 2)
        raise KeyError(f"Metric not found for {task}: {list(d.keys())}")

    results = []
    os.makedirs("/vol/results", exist_ok=True)

    def eval_one(mid, name, stored_bpw, eff_bpw, use_skip=False):
        t0 = time.time()
        ctrl.mode = "cold_skip" if use_skip else "normal"
        ctrl.taus = taus_45 if use_skip else None
        ctrl.hot_mask = m31.to("cuda:0") if use_skip else None

        # Short contexts (bs=32): ARC-Challenge (500Q) + WinoGrande (500Q)
        r_short = lm_eval.simple_evaluate(
            model=hflm_short,
            tasks=["arc_challenge", "winogrande"],
            num_fewshot=0,
            limit=500,
            batch_size=32,
            log_samples=False,
        )
        torch.cuda.empty_cache()
        # Medium contexts (bs=16): HellaSwag (300Q)
        r_hella = lm_eval.simple_evaluate(
            model=hflm_medium,
            tasks=["hellaswag"],
            num_fewshot=0,
            limit=300,
            batch_size=16,
            log_samples=False,
        )
        torch.cuda.empty_cache()
        # Long passages (bs=8 -> avoids 248k vocab fp32 log_softmax OOM!): BoolQ (300Q)
        r_boolq = lm_eval.simple_evaluate(
            model=hflm_long,
            tasks=["boolq"],
            num_fewshot=0,
            limit=300,
            batch_size=8,
            log_samples=False,
        )
        torch.cuda.empty_cache()
        # MMLU across ALL 57 subjects (limit=5 per subject = 285Q, bs=16)
        r_mmlu = lm_eval.simple_evaluate(
            model=hflm_medium,
            tasks=["mmlu"],
            num_fewshot=0,
            limit=5,
            batch_size=16,
            log_samples=False,
        )
        torch.cuda.empty_cache()
        ctrl.mode = "normal"

        arc_c = get_metric(r_short, "arc_challenge", ["acc_norm,none", "acc,none"])
        wino  = get_metric(r_short, "winogrande",    ["acc,none"])
        hella = get_metric(r_hella, "hellaswag",     ["acc_norm,none", "acc,none"])
        boolq = get_metric(r_boolq, "boolq",         ["acc,none"])
        mmlu  = get_metric(r_mmlu,  "mmlu",          ["acc,none"])
        avg   = round((arc_c + wino + hella + mmlu + boolq) / 5.0, 2)

        rec = {
            "id": mid, "name": name, "stored_bpw": stored_bpw, "eff_bpw": eff_bpw,
            "arc_challenge_500": arc_c, "winogrande_500": wino,
            "hellaswag_300": hella, "mmlu_57subj_285": mmlu, "boolq_300": boolq,
            "avg_5bench": avg, "elapsed_sec": round(time.time() - t0, 1),
        }
        results.append(rec)
        print(
            f"  [{mid}] {name:38s} | Eff={eff_bpw:5.2f}b | ARC-C={arc_c:5.2f} | Wino={wino:5.2f} | Hella={hella:5.2f} | MMLU57={mmlu:5.2f} | BoolQ={boolq:5.2f} | AVG={avg:5.2f}% [{rec['elapsed_sec']}s]",
            flush=True,
        )
        snap = {
            "meta": {
                "harness": "EleutherAI lm-evaluation-harness",
                "lm_eval_version": getattr(lm_eval, "__version__", "0.4+"),
                "gpu": torch.cuda.get_device_name(0),
                "total_questions_per_model": 1885,
                "runtime_sec": round(time.time() - t_start, 1),
            },
            "results": results,
        }
        with open("/vol/results/qwen4_lmeval_industry.json", "w") as f:
            json.dump(snap, f, indent=2)
        vol.commit()

    # L0: BF16
    eval_one("L0", "BF16 Ground Truth", 16.00, 16.00, False)
    # L1: Official UD-Q4_K_M
    load_gguf(readers["unsloth_q4_k_m"])
    eval_one("L1", "OFFICIAL Unsloth UD-Q4_K_M", 5.00, 5.00, False)
    # L2: Official UD-IQ2_XXS
    load_gguf(readers["unsloth_iq2_xxs"])
    eval_one("L2", "OFFICIAL Unsloth UD-IQ2_XXS", 2.31, 2.31, False)
    # L3: Official GSQ-RCO-IQ2_S
    load_gguf(readers["ista_iq2_s"])
    eval_one("L3", "OFFICIAL ISTA-DASLab GSQ-RCO-IQ2_S", 2.50, 2.50, False)
    # L4: OURS A3 (Sweet Spot)
    load_spliced(readers["ista_q4_k_s"], readers["ista_iq2_s"], m31)
    eval_one("L4", "OURS A3: GSQ-RCO Splice + Cold-Skip", 2.88, 2.33, True)

    print(f"\nDONE ALL 5 MODELS (20,045 lm-eval evaluations) in {time.time() - t_start:.1f}s!", flush=True)
    with open("/vol/results/qwen4_lmeval_industry.json") as f:
        return json.load(f)


@app.local_entrypoint()
def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
    res = run_lmeval_suite.remote()
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_lmeval_industry.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("Saved results/qwen4_lmeval_industry.json")
