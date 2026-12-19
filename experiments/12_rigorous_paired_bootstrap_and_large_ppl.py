"""
Rigorous Peer-Review Verification Suite on NVIDIA H200 (Modal profile: mlkklm2267):
Directly addresses all peer-review methodological critiques:
  1. Size-matched baseline in lm-eval: adds Official Unsloth UD-IQ2_S (2.85 bpw) alongside
     UD-Q4_K_M (5.00), GSQ-RCO-IQ2_S (2.50), UD-IQ2_XXS (2.31), and OURS A3 (2.88 stored / 2.63 W_up-skip).
  2. Per-question binary (0/1) logging via EleutherAI lm-evaluation-harness v0.4.13 (1,885Q/model)
     + exact 10,000-resample Paired Bootstrap (mean diff, 95% CI, two-sided p-value) & McNemar test.
  3. Large-scale real held-out Perplexity (zero synthetic snippets):
       - English: WikiText-2 test (24,576 tokens)
       - Code:    Real Python code from iamtarun/python_code_instructions_18k_alpaca (16,384 tokens)
       - Thai:    Real Thai Wikipedia from wikimedia/wikipedia 20231101.th streaming (16,384 tokens)
"""

import json
import math
import os
import time
import modal

app = modal.App("submoe-rigorous-bootstrap-suite")
vol = modal.Volume.from_name("submoe-research-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.3.0",
        "accelerate>=1.3.0",
        "datasets>=3.0.0",
        "huggingface_hub[hf_xet]>=0.28.0",
        "lm-eval>=0.4.7",
        "scipy>=1.13.0",
        "numpy",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_HUB_CACHE": "/vol/hf_cache/hub",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file(
        os.environ.get("SUBMOE_GGML_LIB", "libggml-base.so"),
        remote_path="/root/libggml-base.so",
    )
)

MODEL_ID = "Qwen/Qwen4-35B-A3B"


@app.function(image=image, gpu="H200", memory=196608, timeout=5400, volumes={"/vol": vol})
def run_rigorous_suite():
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/vol/hf_cache/hub"
    import ctypes
    import mmap
    import struct
    import types
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from scipy.stats import binomtest
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM
    import lm_eval
    from lm_eval.models.huggingface import HFLM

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

    print("=" * 98, flush=True)
    print("RIGOROUS VERIFICATION: 6 MODELS (incl. SIZE-MATCHED UD-IQ2_S) + 16K-24K REAL PPL + PAIRED BOOTSTRAP", flush=True)
    print("=" * 98, flush=True)

    # 1. Download/cache official GGUF shards
    gguf_specs = {
        "unsloth_q4_k_m":  ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
        "unsloth_iq2_s":   ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf"),
        "unsloth_iq2_xxs": ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
        "ista_iq2_s":      ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"),
        "ista_q4_k_s":     ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"),
    }
    readers = {k: FastGGUFReader(hf_hub_download(repo_id=r, filename=f, cache_dir="/vol/gguf_cache")) for k, (r, f) in gguf_specs.items()}
    vol.commit()

    # 2. Load BF16 model + tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = Qwen4MoeForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto", max_memory={0: "136GiB", "cpu": "160GiB"},
    )
    vol.commit()
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    num_experts = model.config.num_experts
    d_ff = model.config.moe_intermediate_size

    # 3. Build LARGE real held-out PPL corpora (zero synthetic repeats!)
    print("  Loading large real held-out corpora (EN 24K, Python 16K, Thai Wikipedia 16K)...", flush=True)
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cal_ids = tokenizer.encode("\n\n".join([x for x in wt_val["text"] if len(x.strip()) > 30]), add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i : i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]

    en_ids = tokenizer.encode("\n\n".join([x for x in wt_test["text"] if len(x.strip()) > 30]), add_special_tokens=False)[:24576]

    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_texts = [row["output"] for row in py_ds.select(range(400)) if row.get("output") and len(row["output"]) > 120]
    code_ids = tokenizer.encode("\n\n".join(py_texts), add_special_tokens=False)[:16384]

    th_stream = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    th_texts = []
    th_chars = 0
    for art in th_stream:
        tx = art.get("text", "").strip()
        if len(tx) > 300:
            th_texts.append(tx)
            th_chars += len(tx)
            if th_chars >= 110000:
                break
    thai_ids = tokenizer.encode("\n\n".join(th_texts), add_special_tokens=False)[:16384]
    print(f"  Real Held-Out Tokens: EN={len(en_ids)}, Python={len(code_ids)}, ThaiWiki={len(thai_ids)}", flush=True)

    # 4. Instrumentation controller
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

    # Calibrate on BF16 WikiText-2 validation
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
    def eval_ppl_batched(ids, seq_len=512, bs=8):
        chunks = [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]
        total_nll, total_tok = 0.0, 0
        for i in range(0, len(chunks), bs):
            batch = torch.tensor(chunks[i : i + bs], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=batch, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), batch[:, 1:].reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_tok += int(batch.shape[0] * (batch.shape[1] - 1))
        return round(math.exp(total_nll / max(total_tok, 1)), 3), total_tok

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

    hflm_short  = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=32)
    hflm_medium = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=16)
    hflm_long   = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8)

    def get_metric(res_dict, task, keys):
        d = res_dict["results"][task]
        for k in keys:
            if k in d:
                return round(float(d[k]) * 100.0, 2)
        raise KeyError(f"Metric not found for {task}: {list(d.keys())}")

    def extract_binary_scores(res_dict, task_metric_map):
        """Returns sorted list of (key, 0/1) for exact paired bootstrap alignment across models."""
        out = {}
        samples = res_dict.get("samples", {})
        for tname, slist in samples.items():
            # Match metric preference (acc_norm for arc_challenge & hellaswag, acc otherwise)
            pref = task_metric_map.get(tname, "acc")
            for s in slist:
                doc_id = s["doc_id"]
                val = s.get(pref, s.get("acc", 0.0))
                out[f"{tname}::{doc_id}"] = int(round(float(val)))
        return out

    results = []
    binary_by_model = {}
    os.makedirs("/vol/results", exist_ok=True)

    def eval_one(mid, name, stored_bpw, eff_up_bpw, use_skip=False):
        t0 = time.time()
        ctrl.mode = "cold_skip" if use_skip else "normal"
        ctrl.taus = taus_45 if use_skip else None
        ctrl.hot_mask = m31.to("cuda:0") if use_skip else None

        # A. Large real held-out PPL
        en_ppl, en_tok = eval_ppl_batched(en_ids)
        code_ppl, code_tok = eval_ppl_batched(code_ids)
        thai_ppl, thai_tok = eval_ppl_batched(thai_ids)
        torch.cuda.empty_cache()

        # B. Official EleutherAI lm-eval WITH log_samples=True for exact paired bootstrap!
        r_short = lm_eval.simple_evaluate(model=hflm_short, tasks=["arc_challenge", "winogrande"], num_fewshot=0, limit=500, batch_size=32, log_samples=True)
        torch.cuda.empty_cache()
        r_hella = lm_eval.simple_evaluate(model=hflm_medium, tasks=["hellaswag"], num_fewshot=0, limit=300, batch_size=16, log_samples=True)
        torch.cuda.empty_cache()
        r_boolq = lm_eval.simple_evaluate(model=hflm_long, tasks=["boolq"], num_fewshot=0, limit=300, batch_size=8, log_samples=True)
        torch.cuda.empty_cache()
        r_mmlu = lm_eval.simple_evaluate(model=hflm_medium, tasks=["mmlu"], num_fewshot=0, limit=5, batch_size=16, log_samples=True)
        torch.cuda.empty_cache()
        ctrl.mode = "normal"

        arc_c = get_metric(r_short, "arc_challenge", ["acc_norm,none", "acc,none"])
        wino  = get_metric(r_short, "winogrande",    ["acc,none"])
        hella = get_metric(r_hella, "hellaswag",     ["acc_norm,none", "acc,none"])
        boolq = get_metric(r_boolq, "boolq",         ["acc,none"])
        mmlu  = get_metric(r_mmlu,  "mmlu",          ["acc,none"])
        avg   = round((arc_c + wino + hella + mmlu + boolq) / 5.0, 2)

        # Merge per-question 0/1 maps across all 5 benchmarks (exact 1,885 items)
        bmap = {}
        bmap.update(extract_binary_scores(r_short, {"arc_challenge": "acc_norm", "winogrande": "acc"}))
        bmap.update(extract_binary_scores(r_hella, {"hellaswag": "acc_norm"}))
        bmap.update(extract_binary_scores(r_boolq, {"boolq": "acc"}))
        bmap.update(extract_binary_scores(r_mmlu,  {}))
        binary_by_model[mid] = bmap

        rec = {
            "id": mid, "name": name, "stored_bpw": stored_bpw, "eff_up_bpw": eff_up_bpw,
            "ppl_large": {"en_24k": en_ppl, "python_16k": code_ppl, "thai_wiki_16k": thai_ppl},
            "lmeval": {
                "arc_challenge_500": arc_c, "winogrande_500": wino,
                "hellaswag_300": hella, "mmlu_57subj_285": mmlu, "boolq_300": boolq,
                "macro_avg_5bench": avg, "micro_acc_1885": round(100.0 * sum(bmap.values()) / max(len(bmap), 1), 2),
                "n_items": len(bmap),
            },
            "elapsed_sec": round(time.time() - t0, 1),
        }
        results.append(rec)
        print(
            f"  [{mid}] {name:34s} | St={stored_bpw:5.2f} Eff={eff_up_bpw:5.2f} | PPL EN={en_ppl:6.3f} Py={code_ppl:5.3f} Th={thai_ppl:5.3f} | "
            f"ARC={arc_c:5.2f} Wino={wino:5.2f} Hella={hella:5.2f} MMLU={mmlu:5.2f} BoolQ={boolq:5.2f} | Macro={avg:5.2f}% Micro={rec['lmeval']['micro_acc_1885']:5.2f}% [{rec['elapsed_sec']}s]",
            flush=True,
        )

        # Save incremental checkpoint
        with open("/vol/results/qwen4_rigorous_verification.json", "w") as f:
            json.dump({"meta": {"gpu": torch.cuda.get_device_name(0), "en_tok": en_tok, "code_tok": code_tok, "thai_tok": thai_tok}, "results": results}, f, indent=2)
        vol.commit()

    # Run all 6 models cleanly
    eval_one("R0", "BF16 Ground Truth",                  16.00, 16.00, False)
    load_gguf(readers["unsloth_q4_k_m"])
    eval_one("R1", "Official Unsloth UD-Q4_K_M",          5.00,  5.00, False)
    load_gguf(readers["unsloth_iq2_s"])
    eval_one("R2", "Official Unsloth UD-IQ2_S (2.85b)",   2.85,  2.85, False)
    load_gguf(readers["ista_iq2_s"])
    eval_one("R3", "Official GSQ-RCO-IQ2_S (2.50b)",      2.50,  2.50, False)
    load_gguf(readers["unsloth_iq2_xxs"])
    eval_one("R4", "Official Unsloth UD-IQ2_XXS (2.31b)", 2.31,  2.31, False)
    load_spliced(readers["ista_q4_k_s"], readers["ista_iq2_s"], m31)
    eval_one("R5", "OURS A3 (GSQ Splice + Cold-Skip)",    2.88,  2.63, True)

    # 5. Exact 10,000-resample Paired Bootstrap + Exact McNemar's Test (OURS A3 vs every baseline!)
    print("\n--- EXACT 10,000-RESAMPLE PAIRED BOOTSTRAP & MCNEMAR TEST (OURS A3 vs BASELINES, N=1,885) ---", flush=True)
    common_keys = sorted(set.intersection(*(set(binary_by_model[m].keys()) for m in binary_by_model)))
    # Group keys by benchmark for macro-averaged paired bootstrap as well!
    task_groups = {}
    for idx, k in enumerate(common_keys):
        t = k.split("::")[0]
        g = "mmlu" if t.startswith("mmlu") else t
        task_groups.setdefault(g, []).append(idx)

    rng = np.random.default_rng(42)
    N = len(common_keys)
    a3_vec = np.array([binary_by_model["R5"][k] for k in common_keys], dtype=np.int8)
    n_boot = 10000

    # Pre-generate bootstrap indices within each task group for stratified macro-average bootstrap
    boot_micro_idx = rng.integers(0, N, size=(n_boot, N))

    paired_stats = {}
    for bid in ("R0", "R1", "R2", "R3", "R4"):
        b_vec = np.array([binary_by_model[bid][k] for k in common_keys], dtype=np.int8)
        diff_vec = (a3_vec - b_vec).astype(np.float32)  # +1 where A3 wins, -1 where baseline wins
        n10 = int(np.sum((a3_vec == 1) & (b_vec == 0)))
        n01 = int(np.sum((a3_vec == 0) & (b_vec == 1)))
        mcnemar_p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

        # Micro paired bootstrap (all N items)
        micro_diffs = diff_vec[boot_micro_idx].mean(axis=1) * 100.0
        micro_mean = float(diff_vec.mean() * 100.0)
        micro_ci = [round(float(np.percentile(micro_diffs, 2.5)), 2), round(float(np.percentile(micro_diffs, 97.5)), 2)]
        micro_p = float(2.0 * min(np.mean(micro_diffs <= 0.0), np.mean(micro_diffs >= 0.0)))

        # Stratified macro paired bootstrap (equal weight across the 5 benchmarks)
        macro_boot = np.zeros(n_boot, dtype=np.float64)
        macro_obs = 0.0
        for g, idxs in task_groups.items():
            arr = diff_vec[idxs]
            macro_obs += float(arr.mean() * 100.0)
            g_idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
            macro_boot += arr[g_idx].mean(axis=1) * 100.0
        macro_obs /= len(task_groups)
        macro_boot /= len(task_groups)
        macro_ci = [round(float(np.percentile(macro_boot, 2.5)), 2), round(float(np.percentile(macro_boot, 97.5)), 2)]
        macro_p = float(2.0 * min(np.mean(macro_boot <= 0.0), np.mean(macro_boot >= 0.0)))

        bname = next(r["name"] for r in results if r["id"] == bid)
        paired_stats[bid] = {
            "baseline_name": bname,
            "n_common": N,
            "a3_only_correct": n10,
            "baseline_only_correct": n01,
            "mcnemar_p": round(mcnemar_p, 4),
            "micro_diff_pp": round(micro_mean, 2),
            "micro_ci95": micro_ci,
            "micro_boot_p": round(micro_p, 4),
            "macro_diff_pp": round(macro_obs, 2),
            "macro_ci95": macro_ci,
            "macro_boot_p": round(macro_p, 4),
        }
        print(
            f"  A3 vs {bname:34s} | Discordant (+{n10}/-{n01}) | Macro Δ={macro_obs:+5.2f} pp 95%CI={macro_ci} (p={macro_p:.4f}) | Micro Δ={micro_mean:+5.2f} pp 95%CI={micro_ci} (McNemar p={mcnemar_p:.4f})",
            flush=True,
        )

    final = {
        "meta": {
            "harness": "EleutherAI lm-evaluation-harness",
            "lm_eval_version": getattr(lm_eval, "__version__", "0.4+"),
            "gpu": torch.cuda.get_device_name(0),
            "n_common_items": N,
            "ppl_tokens": {"en_wikitext2": len(en_ids), "python_real": len(code_ids), "thai_wikipedia": len(thai_ids)},
            "runtime_sec": round(time.time() - t_start, 1),
        },
        "results": results,
        "paired_bootstrap_a3_vs_baselines": paired_stats,
    }
    with open("/vol/results/qwen4_rigorous_verification.json", "w") as f:
        json.dump(final, f, indent=2)
    vol.commit()
    print(f"\nDONE ALL 6 MODELS + PAIRED BOOTSTRAP in {time.time() - t_start:.1f}s!", flush=True)
    return final


@app.local_entrypoint()
def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
    res = run_rigorous_suite.remote()
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_rigorous_verification.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("Saved results/qwen4_rigorous_verification.json")
