"""
Experiment 13: Decisive Novelty & Mechanism Ablation Suite on NVIDIA H200 (mlkklm2267):
Directly tests the two key scientific questions from independent peer review:

  PART A — Row-Level Splice (Ours) vs Tensor-Level Splice at EXACT EQUAL SIZE (2.88 bpw):
    All three checkpoints splice raw bytes from the EXACT same two official GGUFs
    (ISTA-DASLab GSQ-RCO-Q4_K_S + GSQ-RCO-IQ2_S, W_down untouched in IQ2_S) with 0% skip:
      - T1 (Tensor-Boundary):    Upgrade 25/80 whole gate/up tensors (layers 0..6 & 34..39) -> 2.88 bpw
      - T2 (Tensor-Sensitivity): Upgrade top 25/80 whole gate/up tensors ranked by calib MSE -> 2.88 bpw
      - R_ROW (Ours Row-Splice): Upgrade top 31.25% (160/512) hot rows inside EVERY expert   -> 2.88 bpw

  PART B — Gate-Skip vs Up-Skip vs Oracle SwiGLU at EXACT EQUAL SPARSITY (~31.9% total, 2.63 eff bpw):
    All three protect the exact same 31.25% Hot rows dense and skip 45% of Cold rows:
      - S_GATE (Ours Gate-Skip): Read W_gate_cold first; skip W_up_cold when |SiLU(gate)| < tau_g -> 2.63 eff bpw
      - S_UP   (Sym. Up-Skip):   Read W_up_cold first;   skip W_gate_cold when |up| < tau_u       -> 2.63 eff bpw
      - S_BOTH (Oracle Upper):   Keep top 55% cold by |SiLU(gate)*up| (reads both -> 2.88 eff bpw)

Evaluated on 57,344 real held-out PPL tokens (EN 24K, Real Python 16K, Real Thai Wikipedia 16K)
AND EleutherAI lm-evaluation-harness v0.4.13 (1,885 aligned questions, log_samples=True) with
exact 10,000-resample Paired Bootstrap & McNemar p-values!
"""

import json
import math
import os
import time
import modal

app = modal.App("submoe-exp13-row-vs-tensor")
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
def run_exp13():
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
    print("EXP 13: ROW-LEVEL vs TENSOR-LEVEL SPLICE (@ EXACT 2.88 bpw) + GATE vs UP SKIP (@ 32% SPARSITY)", flush=True)
    print("=" * 98, flush=True)

    hr = FastGGUFReader(hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", cache_dir="/vol/gguf_cache"))
    cr = FastGGUFReader(hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", cache_dir="/vol/gguf_cache"))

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

    # Load exact same 57,344-token real held-out PPL corpora as Exp 12
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cal_ids = tokenizer.encode("\n\n".join([x for x in wt_val["text"] if len(x.strip()) > 30]), add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i : i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]
    en_ids = tokenizer.encode("\n\n".join([x for x in wt_test["text"] if len(x.strip()) > 30]), add_special_tokens=False)[:24576]

    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_texts = [row["output"] for row in py_ds.select(range(400)) if row.get("output") and len(row["output"]) > 120]
    code_ids = tokenizer.encode("\n\n".join(py_texts), add_special_tokens=False)[:16384]

    th_stream = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    th_texts, th_chars = [], 0
    for art in th_stream:
        tx = art.get("text", "").strip()
        if len(tx) > 300:
            th_texts.append(tx); th_chars += len(tx)
            if th_chars >= 110000: break
    thai_ids = tokenizer.encode("\n\n".join(th_texts), add_special_tokens=False)[:16384]
    print(f"  Real Held-Out Tokens: EN={len(en_ids)}, Python={len(code_ids)}, ThaiWiki={len(thai_ids)}", flush=True)

    class Controller:
        def __init__(self):
            self.mode = "normal"  # normal | calibrate | gate_skip | up_skip | oracle_skip
            self.neuron_energy = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.float32)
            self.layer_gate_energy = torch.zeros(num_layers, dtype=torch.float64)
            self.layer_up_energy = torch.zeros(num_layers, dtype=torch.float64)
            self.gate_samples = [[] for _ in range(num_layers)]
            self.up_samples = [[] for _ in range(num_layers)]
            self.z_samples = [[] for _ in range(num_layers)]
            self.taus = None
            self.hot_mask = None
            self.skip_num = 0
            self.skip_den = 0

    ctrl = Controller()

    def make_experts_forward(layer_idx: int):
        def instrumented_forward(self, hidden_states, top_k_index, top_k_weights):
            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            g_buf, u_buf, z_buf = [], [], []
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
                    ctrl.layer_gate_energy[layer_idx] += float(g_act.detach().float().pow(2).sum().item())
                    ctrl.layer_up_energy[layer_idx] += float(up.detach().float().pow(2).sum().item())
                    if len(g_buf) < 64:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                        u_buf.append(up.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                        z_buf.append(z.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode in ("gate_skip", "up_skip", "oracle_skip"):
                    hm = ctrl.hot_mask[layer_idx, e_idx]
                    if ctrl.mode == "gate_skip":
                        sig = g_act.abs()
                    elif ctrl.mode == "up_skip":
                        sig = up.abs()
                    else:
                        sig = z.abs()
                    keep = hm.unsqueeze(0) | (sig >= ctrl.taus[layer_idx])
                    ctrl.skip_num += int((~keep).sum().item())
                    ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                out_e = F.linear(z, self.down_proj[e_idx])
                out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))
            if ctrl.mode == "calibrate" and g_buf:
                ctrl.gate_samples[layer_idx].append(torch.cat(g_buf))
                ctrl.up_samples[layer_idx].append(torch.cat(u_buf))
                ctrl.z_samples[layer_idx].append(torch.cat(z_buf))
            return final_hidden_states
        return instrumented_forward

    for l_idx, layer in enumerate(layers):
        layer.mlp.experts.forward = types.MethodType(make_experts_forward(l_idx), layer.mlp.experts)

    # 1. Calibrate on BF16 WikiText-2 val (4,096 tokens) -> neuron energy, gate/up/z 45th-pct taus, and tensor sensitivity
    ctrl.mode = "calibrate"
    with torch.no_grad():
        for ch in cal_chunks:
            _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"

    # Also compute exact per-tensor quantization MSE delta (IQ2_S vs Q4_K_S weighted by activation energy) for T2!
    taus_gate = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.45).item()) for l in range(num_layers)]
    taus_up   = [float(torch.quantile(torch.cat(ctrl.up_samples[l]).float(), 0.45).item()) for l in range(num_layers)]
    taus_z    = [float(torch.quantile(torch.cat(ctrl.z_samples[l]).float(), 0.45).item()) for l in range(num_layers)]
    ctrl.gate_samples = [[] for _ in range(num_layers)]
    ctrl.up_samples = [[] for _ in range(num_layers)]
    ctrl.z_samples = [[] for _ in range(num_layers)]

    m31 = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.bool)
    m31.scatter_(2, torch.topk(ctrl.neuron_energy, k=160, dim=-1).indices, True)

    # Pre-dequantize Q4_K_S and IQ2_S gate/up/down into host RAM once? 40L x 256 x 512 x 2048 x 2B = 21.5 GB each -> fits in 192 GB RAM easily!
    print("  Computing exact per-tensor quantization MSE sensitivity (for fair T2 Tensor-Level baseline)...", flush=True)
    tensor_scores = []  # (score, layer_idx, kind in {"gate", "up"})
    def score_layer(l):
        ex = layers[l].mlp.experts
        bf_g, bf_u = ex.gate_up_proj.data.chunk(2, dim=1)
        bf_g_cpu, bf_u_cpu = bf_g.float().cpu(), bf_u.float().cpu()
        gh = hr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight").float()
        uh = hr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight").float()
        gc = cr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight").float()
        uc = cr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight").float()
        # Quantization MSE reduction gained by upgrading this whole tensor from IQ2_S -> Q4_K_S, weighted by layer energy!
        mse_g = float(((bf_g_cpu - gc).pow(2).mean() - (bf_g_cpu - gh).pow(2).mean()).item()) * float(ctrl.layer_gate_energy[l].item())
        mse_u = float(((bf_u_cpu - uc).pow(2).mean() - (bf_u_cpu - uh).pow(2).mean()).item()) * float(ctrl.layer_up_energy[l].item())
        return l, mse_g, mse_u

    with ThreadPoolExecutor(max_workers=8) as pool:
        for l, sg, su in pool.map(score_layer, range(num_layers)):
            tensor_scores.append((sg, l, "gate"))
            tensor_scores.append((su, l, "up"))

    tensor_scores.sort(reverse=True)
    # Exact 31.25% of 80 gate/up tensors = 25 tensors! -> EXACT 2.88 bpw stored!
    t2_selected = set((l, k) for _, l, k in tensor_scores[:25])
    # T1 Boundary heuristic (llama.cpp convention: protect earliest & latest layers):
    # Layers 0..6 (7 layers -> 14 tensors) + Layers 34..39 (6 layers -> 11 tensors: L34..L39 gate + L35..L39 up = 25/80 tensors!)
    t1_selected = set()
    for l in range(0, 7):
        t1_selected.add((l, "gate")); t1_selected.add((l, "up"))
    for l in range(34, 40):
        t1_selected.add((l, "gate"))
    for l in range(35, 40):
        t1_selected.add((l, "up"))
    assert len(t1_selected) == 25 and len(t2_selected) == 25
    print(f"  T1 Boundary (25/80 tensors = exact 2.88 bpw): layers 0..6 & 34..39", flush=True)
    print(f"  T2 Sensitivity-Guided (25/80 tensors = exact 2.88 bpw): top tensors = {sorted(t2_selected)[:10]}...", flush=True)

    @torch.no_grad()
    def load_tensor_splice(selected_set):
        def fn(l):
            g = hr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight") if (l, "gate") in selected_set else cr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight")
            u = hr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")   if (l, "up")   in selected_set else cr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
            d = cr.dequantize_tensor(f"blk.{l}.ffn_down_exps.weight")
            return l, torch.cat([g, u], dim=1), d
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to(ex.gate_up_proj.device))
                ex.down_proj.data.copy_(dn.to(ex.down_proj.device))

    @torch.no_grad()
    def load_row_splice():
        def fn(l):
            gh, uh = hr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), hr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
            gc, uc = cr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), cr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
            dc = cr.dequantize_tensor(f"blk.{l}.ffn_down_exps.weight")
            m = m31[l].unsqueeze(-1)
            return l, torch.cat([torch.where(m, gh, gc), torch.where(m, uh, uc)], dim=1), dc
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to(ex.gate_up_proj.device))
                ex.down_proj.data.copy_(dn.to(ex.down_proj.device))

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
        return round(math.exp(total_nll / max(total_tok, 1)), 3)

    hflm_short  = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=32)
    hflm_medium = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=16)
    hflm_long   = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8)

    def get_metric(res_dict, task, keys):
        d = res_dict["results"][task]
        for k in keys:
            if k in d:
                return round(float(d[k]) * 100.0, 2)
        raise KeyError(f"Metric not found for {task}")

    def extract_binary_scores(res_dict, task_metric_map):
        out = {}
        for tname, slist in res_dict.get("samples", {}).items():
            pref = task_metric_map.get(tname, "acc")
            for s in slist:
                out[f"{tname}::{s['doc_id']}"] = int(round(float(s.get(pref, s.get("acc", 0.0)))))
        return out

    results = []
    binary_by_model = {}
    m31_gpu = m31.to("cuda:0")
    os.makedirs("/vol/results", exist_ok=True)

    def eval_variant(vid, name, stored_bpw, eff_bpw, mode="normal", taus=None, run_lmeval=True):
        t0 = time.time()
        ctrl.mode = mode
        ctrl.taus = taus
        ctrl.hot_mask = m31_gpu if mode != "normal" else None
        ctrl.skip_num = 0; ctrl.skip_den = 0

        en_ppl = eval_ppl_batched(en_ids)
        sp_pct = round(100.0 * ctrl.skip_num / max(ctrl.skip_den, 1), 2) if mode != "normal" else 0.0
        code_ppl = eval_ppl_batched(code_ids)
        thai_ppl = eval_ppl_batched(thai_ids)
        torch.cuda.empty_cache()

        lm_rec = None
        if run_lmeval:
            r_short = lm_eval.simple_evaluate(model=hflm_short, tasks=["arc_challenge", "winogrande"], num_fewshot=0, limit=500, batch_size=32, log_samples=True)
            torch.cuda.empty_cache()
            r_hella = lm_eval.simple_evaluate(model=hflm_medium, tasks=["hellaswag"], num_fewshot=0, limit=300, batch_size=16, log_samples=True)
            torch.cuda.empty_cache()
            r_boolq = lm_eval.simple_evaluate(model=hflm_long, tasks=["boolq"], num_fewshot=0, limit=300, batch_size=8, log_samples=True)
            torch.cuda.empty_cache()
            r_mmlu = lm_eval.simple_evaluate(model=hflm_medium, tasks=["mmlu"], num_fewshot=0, limit=5, batch_size=16, log_samples=True)
            torch.cuda.empty_cache()

            arc_c = get_metric(r_short, "arc_challenge", ["acc_norm,none", "acc,none"])
            wino  = get_metric(r_short, "winogrande",    ["acc,none"])
            hella = get_metric(r_hella, "hellaswag",     ["acc_norm,none", "acc,none"])
            boolq = get_metric(r_boolq, "boolq",         ["acc,none"])
            mmlu  = get_metric(r_mmlu,  "mmlu",          ["acc,none"])
            avg   = round((arc_c + wino + hella + mmlu + boolq) / 5.0, 2)
            bmap = {}
            bmap.update(extract_binary_scores(r_short, {"arc_challenge": "acc_norm", "winogrande": "acc"}))
            bmap.update(extract_binary_scores(r_hella, {"hellaswag": "acc_norm"}))
            bmap.update(extract_binary_scores(r_boolq, {"boolq": "acc"}))
            bmap.update(extract_binary_scores(r_mmlu,  {}))
            binary_by_model[vid] = bmap
            lm_rec = {
                "arc_challenge_500": arc_c, "winogrande_500": wino, "hellaswag_300": hella,
                "mmlu_57subj_285": mmlu, "boolq_300": boolq,
                "macro_avg_5bench": avg, "micro_acc_1885": round(100.0 * sum(bmap.values()) / max(len(bmap), 1), 2),
            }

        ctrl.mode = "normal"
        rec = {
            "id": vid, "name": name, "stored_bpw": stored_bpw, "eff_bpw": eff_bpw,
            "actual_sparsity_pct": sp_pct,
            "ppl_57k": {"en_24k": en_ppl, "python_16k": code_ppl, "thai_wiki_16k": thai_ppl},
            "lmeval": lm_rec, "elapsed_sec": round(time.time() - t0, 1),
        }
        results.append(rec)
        lm_s = f"Macro={lm_rec['macro_avg_5bench']:5.2f}% Micro={lm_rec['micro_acc_1885']:5.2f}%" if lm_rec else "(PPL-only)"
        print(f"  [{vid:6s}] {name:38s} | St={stored_bpw:.2f} Eff={eff_bpw:.2f} Sp={sp_pct:5.1f}% | EN={en_ppl:6.3f} Py={code_ppl:5.3f} Th={thai_ppl:6.3f} | {lm_s} [{rec['elapsed_sec']}s]", flush=True)
        with open("/vol/results/qwen4_exp13_novelty.json", "w") as f:
            json.dump({"results": results}, f, indent=2)
        vol.commit()

    # PART A: Exact 2.88 bpw Tensor-Level vs Row-Level
    load_tensor_splice(t1_selected)
    eval_variant("T1", "Tensor-Splice Boundary (25/80, L0-6/34-39)", 2.88, 2.88, "normal", None, True)

    load_tensor_splice(t2_selected)
    eval_variant("T2", "Tensor-Splice Sensitivity-MSE (25/80)",     2.88, 2.88, "normal", None, True)

    load_row_splice()
    eval_variant("R_ROW",  "OURS Row-Splice Only (0% Skip)",            2.88, 2.88, "normal", None, True)

    # PART B: Gate-Skip vs Up-Skip vs Oracle @ exact ~31.9% sparsity on R_ROW
    eval_variant("S_GATE", "OURS A3: Row-Splice + Hot-Prot Gate-Skip",  2.88, 2.63, "gate_skip", taus_gate, True)
    eval_variant("S_UP",   "Row-Splice + Hot-Prot Up-Skip (SGA crit.)", 2.88, 2.63, "up_skip",   taus_up,   True)
    eval_variant("S_BOTH", "Row-Splice + Oracle |SiLU(g)*u| (Upper)",   2.88, 2.88, "oracle_skip", taus_z, False)

    # Exact 10,000-resample Paired Bootstrap comparisons!
    print("\n--- EXACT 10,000-RESAMPLE PAIRED BOOTSTRAP (N=1,885 ALIGNED QUESTIONS) ---", flush=True)
    common_keys = sorted(set.intersection(*(set(binary_by_model[m].keys()) for m in binary_by_model)))
    task_groups = {}
    for idx, k in enumerate(common_keys):
        t = k.split("::")[0]
        task_groups.setdefault("mmlu" if t.startswith("mmlu") else t, []).append(idx)

    rng = np.random.default_rng(42)
    N, n_boot = len(common_keys), 10000
    boot_micro_idx = rng.integers(0, N, size=(n_boot, N))

    def pair_compare(a_id, b_id):
        av = np.array([binary_by_model[a_id][k] for k in common_keys], dtype=np.int8)
        bv = np.array([binary_by_model[b_id][k] for k in common_keys], dtype=np.int8)
        dv = (av - bv).astype(np.float32)
        n10, n01 = int(np.sum((av == 1) & (bv == 0))), int(np.sum((av == 0) & (bv == 1)))
        mc_p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
        md = dv[boot_micro_idx].mean(axis=1) * 100.0
        macro_b, macro_o = np.zeros(n_boot, dtype=np.float64), 0.0
        for g, idxs in task_groups.items():
            arr = dv[idxs]
            macro_o += float(arr.mean() * 100.0)
            macro_b += arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1) * 100.0
        macro_o /= len(task_groups); macro_b /= len(task_groups)
        macro_ci = [round(float(np.percentile(macro_b, 2.5)), 2), round(float(np.percentile(macro_b, 97.5)), 2)]
        macro_p = float(2.0 * min(np.mean(macro_b <= 0.0), np.mean(macro_b >= 0.0)))
        micro_ci = [round(float(np.percentile(md, 2.5)), 2), round(float(np.percentile(md, 97.5)), 2)]
        res = {
            "pair": f"{a_id}_minus_{b_id}", "discordant": [n10, n01],
            "macro_diff_pp": round(macro_o, 2), "macro_ci95": macro_ci, "macro_p": round(macro_p, 4),
            "micro_diff_pp": round(float(dv.mean() * 100.0), 2), "micro_ci95": micro_ci, "mcnemar_p": round(mc_p, 4),
        }
        print(f"  {a_id:6s} - {b_id:6s} | (+{n10}/-{n01}) | Macro Δ={res['macro_diff_pp']:+5.2f} pp CI={macro_ci} (p={macro_p:.4f}) | Micro Δ={res['micro_diff_pp']:+5.2f} pp (McNemar p={mc_p:.4f})", flush=True)
        return res

    pairs = [
        pair_compare("R_ROW",  "T1"),
        pair_compare("R_ROW",  "T2"),
        pair_compare("S_GATE", "T1"),
        pair_compare("S_GATE", "T2"),
        pair_compare("S_UP",   "S_GATE"),
        pair_compare("S_UP",   "R_ROW"),
        pair_compare("S_GATE", "R_ROW"),
    ]

    final = {
        "meta": {"gpu": torch.cuda.get_device_name(0), "n_common": N, "t1_count": len(t1_selected), "t2_count": len(t2_selected), "runtime_sec": round(time.time() - t_start, 1)},
        "results": results,
        "paired_bootstrap": pairs,
    }
    with open("/vol/results/qwen4_exp13_novelty.json", "w") as f:
        json.dump(final, f, indent=2)
    vol.commit()
    print(f"\nDONE EXP 13 in {time.time() - t_start:.1f}s!", flush=True)
    return final


@app.local_entrypoint()
def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
    res = run_exp13.remote()
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_exp13_novelty.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("Saved results/qwen4_exp13_novelty.json")
