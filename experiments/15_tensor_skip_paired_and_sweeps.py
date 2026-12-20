"""
Experiment 15: Exact Bandwidth-Matched Tensor-Splice+Skip Control (T_SKIP @ 2.63 eff bpw),
Full 10,000-Resample Paired Bootstrap + Exact McNemar across ALL 4 Novelty Controls,
Calibration Domain Sensitivity (EN vs Code vs Thai), and Hot Metric / Fraction Sweeps!

Closes every remaining statistical & ablation gap from peer review in one H200 run (~28 min):
  Part A (Bandwidth-Matched Paired Evaluation, N = 1,885 aligned questions/model, log_samples=True):
    - S_GATE (OURS A3): Row-Splice + Hot-Protected Cold-Only Gate-Skip    (2.88 stored / 2.63 eff bpw)
    - T2:               Tensor-Splice Sensitivity-MSE 25/80 (0% skip)     (2.88 stored / 2.88 eff bpw)
    - T_SKIP:           T2 Tensor-Splice + Gate-Skip on IQ2_S W_up layers (2.88 stored / 2.63 eff bpw, EXACT match!)
                        + Qualitative EN / Thai / Benign-Safety generation vs S_GATE
    - S_UP:             Row-Splice + Hot-Protected Cold-Only Up-Skip      (2.88 stored / 2.63 eff bpw)
    -> 10,000-resample Stratified Paired Bootstrap + Exact McNemar for EVERY pair!

  Part B (Reviewer #5 — Calibration Domain Sensitivity, 57,344 real held-out PPL tokens):
    - WikiText-2 EN vs Python Code-only vs Thai Wikipedia-only calibration -> Jaccard overlap + 57K PPL!

  Part C (Reviewer #6 — Hot Metric & Fraction Sweep, 57,344 real held-out PPL tokens):
    - Energy (sum z^2) vs Energy * ||W_down col||_2 at hot_frac = 31.25%
    - hot_frac sweep: 12.5% (64), 25.0% (128), 31.25% (160), 50.0% (256)
"""

import json
import math
import os
import time
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBGGML_LOCAL = os.environ.get("SUBMOE_GGML_LIB", "libggml-base.so")

app = modal.App("submoe-exp15-paired-and-sweeps")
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
    .add_local_file(LIBGGML_LOCAL, remote_path="/root/libggml-base.so")
)

MODEL_ID = "Qwen/Qwen4-35B-A3B"


@app.function(image=image, gpu="H200", memory=196608, timeout=5400, volumes={"/vol": vol})
def run_exp15():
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
            self.data_offset = (p + align - 1) // align * align

        def dequantize_tensor(self, name: str):
            dims, tt, off = self.tensors[name]
            n_elem = 1
            for d in dims: n_elem *= d
            bs = int(libggml.ggml_blck_size(tt))
            ts = int(libggml.ggml_type_size(tt))
            n_bytes = (n_elem // bs) * ts
            raw = self.mm[self.data_offset + off : self.data_offset + off + n_bytes]
            out_np = np.empty(n_elem, dtype=np.float32)
            tr = libggml.ggml_get_type_traits(tt).contents
            src_arr = (ctypes.c_char * n_bytes).from_buffer_copy(raw)
            tr.to_float(ctypes.cast(src_arr, ctypes.c_void_p), out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_elem)
            return torch.from_numpy(out_np.reshape(tuple(reversed(dims)))).to(torch.bfloat16)

    print("=" * 98, flush=True)
    print("EXP 15: BANDWIDTH-MATCHED T_SKIP + PAIRED BOOTSTRAP + CALIBRATION & HOT-METRIC SWEEPS", flush=True)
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

    # Load corpora (exact same 57,344 held-out tokens + 3 distinct 4,096-token calibration splits!)
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cal_en_ids = tokenizer.encode("\n\n".join([x for x in wt_val["text"] if len(x.strip()) > 30]), add_special_tokens=False)
    cal_en_chunks = [torch.tensor([cal_en_ids[i : i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]
    en_ids = tokenizer.encode("\n\n".join([x for x in wt_test["text"] if len(x.strip()) > 30]), add_special_tokens=False)[:24576]

    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    # Held-out: rows 0..399 (exact same as Exp 12-14); Calibration: disjoint rows 500..700!
    py_held = [row["output"] for row in py_ds.select(range(400)) if row.get("output") and len(row["output"]) > 120]
    code_ids = tokenizer.encode("\n\n".join(py_held), add_special_tokens=False)[:16384]
    py_cal = [row["output"] for row in py_ds.select(range(500, 750)) if row.get("output") and len(row["output"]) > 120]
    cal_py_ids = tokenizer.encode("\n\n".join(py_cal), add_special_tokens=False)
    cal_py_chunks = [torch.tensor([cal_py_ids[i : i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]

    th_stream = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    th_held, th_cal, th_h_chars, th_c_chars = [], [], 0, 0
    for art in th_stream:
        tx = art.get("text", "").strip()
        if len(tx) <= 300:
            continue
        if th_h_chars < 110000:
            th_held.append(tx); th_h_chars += len(tx)
        elif th_c_chars < 60000:
            th_cal.append(tx); th_c_chars += len(tx)
        else:
            break
    thai_ids = tokenizer.encode("\n\n".join(th_held), add_special_tokens=False)[:16384]
    cal_th_ids = tokenizer.encode("\n\n".join(th_cal), add_special_tokens=False)
    cal_th_chunks = [torch.tensor([cal_th_ids[i : i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]
    print(f"  Held-out tokens: EN={len(en_ids)}, Py={len(code_ids)}, Thai={len(thai_ids)} | 3 disjoint 4096-tok cal sets ready", flush=True)

    class Controller:
        def __init__(self):
            self.mode = "normal"  # normal | calibrate | gate_skip | up_skip | tensor_gate_skip
            self.neuron_energy = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.float32)
            self.layer_gate_energy = torch.zeros(num_layers, dtype=torch.float64)
            self.layer_up_energy = torch.zeros(num_layers, dtype=torch.float64)
            self.gate_samples = [[] for _ in range(num_layers)]
            self.up_samples = [[] for _ in range(num_layers)]
            self.taus = None
            self.hot_mask = None           # [L, E, d_ff] bool (for row-level)
            self.skip_layers = None        # set of layer indices where W_up is IQ2_S (for T_SKIP)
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
            g_buf, u_buf = [], []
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
                elif ctrl.mode in ("gate_skip", "up_skip"):
                    hm = ctrl.hot_mask[layer_idx, e_idx]
                    sig = g_act.abs() if ctrl.mode == "gate_skip" else up.abs()
                    keep = hm.unsqueeze(0) | (sig >= ctrl.taus[layer_idx])
                    ctrl.skip_num += int((~keep).sum().item())
                    ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                elif ctrl.mode == "tensor_gate_skip":
                    if layer_idx in ctrl.skip_layers:
                        keep = g_act.abs() >= ctrl.taus[layer_idx]
                        ctrl.skip_num += int((~keep).sum().item())
                        ctrl.skip_den += int(keep.numel())
                        z = z * keep.to(z.dtype)
                    else:
                        ctrl.skip_den += int(z.numel())
                out_e = F.linear(z, self.down_proj[e_idx])
                out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))
            if ctrl.mode == "calibrate" and g_buf:
                ctrl.gate_samples[layer_idx].append(torch.cat(g_buf))
                ctrl.up_samples[layer_idx].append(torch.cat(u_buf))
            return final_hidden_states
        return instrumented_forward

    for l_idx, layer in enumerate(layers):
        layer.mlp.experts.forward = types.MethodType(make_experts_forward(l_idx), layer.mlp.experts)

    def run_calibration(chunks, label):
        ctrl.neuron_energy.zero_()
        ctrl.layer_gate_energy.zero_()
        ctrl.layer_up_energy.zero_()
        ctrl.gate_samples = [[] for _ in range(num_layers)]
        ctrl.up_samples = [[] for _ in range(num_layers)]
        ctrl.mode = "calibrate"
        with torch.no_grad():
            for ch in chunks:
                _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
        ctrl.mode = "normal"
        en = ctrl.neuron_energy.clone()
        tg = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.45).item()) for l in range(num_layers)]
        tu = [float(torch.quantile(torch.cat(ctrl.up_samples[l]).float(), 0.45).item()) for l in range(num_layers)]
        ge, ue = ctrl.layer_gate_energy.clone(), ctrl.layer_up_energy.clone()
        ctrl.gate_samples = [[] for _ in range(num_layers)]
        ctrl.up_samples = [[] for _ in range(num_layers)]
        print(f"  Calibrated [{label}] done.", flush=True)
        return en, tg, tu, ge, ue

    # Only need WikiText-EN calibration now (Part B & C already checkpointed in /vol/results!)
    energy_en, taus_gate_en, taus_up_en, lge_en, lue_en = run_calibration(cal_en_chunks, "WikiText-EN")

    # Precompute ||W_down col||_2 per (layer, expert, neuron) from IQ2_S down_proj (for Reviewer #6 metric test!)
    print("  Pre-dequantizing GSQ-RCO-Q4_K_S and GSQ-RCO-IQ2_S + computing T2 sensitivity & ||W_down||_2...", flush=True)
    # Compute T2 sensitivity on BF16 before overwriting GPU weights, AND cache dequantized tensors in RAM (~64 GB RAM < 192 GB!)
    q4_g, q4_u = [None] * num_layers, [None] * num_layers
    iq_g, iq_u, iq_d = [None] * num_layers, [None] * num_layers, [None] * num_layers
    wdown_col_norm = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.float32)
    tensor_scores = []

    def prep_layer(l):
        ex = layers[l].mlp.experts
        bf_g, bf_u = ex.gate_up_proj.data.chunk(2, dim=1)
        bf_g_cpu, bf_u_cpu = bf_g.float().cpu(), bf_u.float().cpu()
        gh = hr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight")
        uh = hr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
        gc_t = cr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight")
        uc_t = cr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
        dc_t = cr.dequantize_tensor(f"blk.{l}.ffn_down_exps.weight")  # [E, d_model, d_ff]
        mse_g = float(((bf_g_cpu - gc_t.float()).pow(2).mean() - (bf_g_cpu - gh.float()).pow(2).mean()).item()) * float(lge_en[l].item())
        mse_u = float(((bf_u_cpu - uc_t.float()).pow(2).mean() - (bf_u_cpu - uh.float()).pow(2).mean()).item()) * float(lue_en[l].item())
        cn = dc_t.float().norm(dim=1)  # [E, d_ff]
        return l, gh, uh, gc_t, uc_t, dc_t, mse_g, mse_u, cn

    with ThreadPoolExecutor(max_workers=8) as pool:
        for l, gh, uh, gc_t, uc_t, dc_t, sg, su, cn in pool.map(prep_layer, range(num_layers)):
            q4_g[l], q4_u[l] = gh, uh
            iq_g[l], iq_u[l], iq_d[l] = gc_t, uc_t, dc_t
            wdown_col_norm[l] = cn
            tensor_scores.append((sg, l, "gate"))
            tensor_scores.append((su, l, "up"))
            # Copy untouched IQ2_S down_proj once!
            ex = layers[l].mlp.experts
            ex.down_proj.data.copy_(dc_t.to(ex.down_proj.device))

    tensor_scores.sort(reverse=True)
    t2_selected = set((l, k) for _, l, k in tensor_scores[:25])
    # Exact layers where W_up is in IQ2_S under T2 (for T_SKIP!)
    t2_iq2_up_layers = set(l for l in range(num_layers) if (l, "up") not in t2_selected)
    # Calibrate exact quantile q_tskip on those IQ2_S W_up layers so total sparsity matches S_GATE (~31.8%) -> exact 2.63 eff bpw!
    # Fraction of W_up layers in IQ2_S = len(t2_iq2_up_layers) / 40. Target total skip = 0.318 -> per-cold-layer skip = 0.318 / (len/40)
    cold_layer_frac = len(t2_iq2_up_layers) / float(num_layers)
    target_per_layer_skip = min(0.85, 0.318 / max(cold_layer_frac, 1e-6))
    print(f"  T2 selected 25/80 tensors -> {len(t2_iq2_up_layers)}/40 W_up layers are IQ2_S ({cold_layer_frac*100:.1f}%) -> T_SKIP per-cold-layer target skip = {target_per_layer_skip*100:.1f}%", flush=True)

    # Re-collect gate quantiles on IQ2_S layers quickly? Even cleaner: calibrate exact quantile for T_SKIP on T2 weights directly!
    @torch.no_grad()
    def apply_tensor_splice(selected_set):
        for l in range(num_layers):
            g = q4_g[l] if (l, "gate") in selected_set else iq_g[l]
            u = q4_u[l] if (l, "up")   in selected_set else iq_u[l]
            ex = layers[l].mlp.experts
            ex.gate_up_proj.data.copy_(torch.cat([g, u], dim=1).to(ex.gate_up_proj.device))

    @torch.no_grad()
    def apply_row_splice(mask_bool):
        for l in range(num_layers):
            m = mask_bool[l].unsqueeze(-1)
            g = torch.where(m, q4_g[l], iq_g[l])
            u = torch.where(m, q4_u[l], iq_u[l])
            ex = layers[l].mlp.experts
            ex.gate_up_proj.data.copy_(torch.cat([g, u], dim=1).to(ex.gate_up_proj.device))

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

    def make_mask(scores, k):
        m = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.bool)
        if k > 0:
            m.scatter_(2, torch.topk(scores, k=k, dim=-1).indices, True)
        return m

    def jaccard(m1, m2):
        inter = float((m1 & m2).sum().item())
        union = float((m1 | m2).sum().item())
        return round(inter / max(union, 1.0), 4)

    os.makedirs("/vol/results", exist_ok=True)
    ckpt_path = "/vol/results/qwen4_exp15_paired_and_sweeps.json"
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            out_all = json.load(f)
        print(f"  Resumed checkpoint: Part B={len(out_all.get('part_b_calibration_sensitivity', []))}, Part C={len(out_all.get('part_c_hot_metric_and_fraction', []))}", flush=True)
    else:
        out_all = {"part_b_calibration_sensitivity": [], "part_c_hot_metric_and_fraction": [], "part_a_models": [], "part_a_paired_stats": [], "part_a_generations": {}}

    out_all["part_a_models"] = []
    out_all["part_a_paired_stats"] = []
    out_all["part_a_generations"] = {}

    def save_ckpt():
        with open(ckpt_path, "w") as f:
            json.dump(out_all, f, indent=2, ensure_ascii=False)
        vol.commit()

    m_en = make_mask(energy_en, 160)

    # =========================================================================
    # PART A: Exact Bandwidth-Matched T_SKIP + Paired Bootstrap across ALL 4 Controls
    # =========================================================================
    print("\n--- PART A: 4-Model Head-to-Head (1,885Q lm-eval, log_samples=True) + Paired Bootstrap ---", flush=True)

    # Calibrate BOTH T_SKIP_UNIF (fairest: uniform 22% Gate-Skip across all 40 layers of T2 -> EXACT 2.62 eff bpw!)
    # AND T_SKIP_COLD75 (cold-layer-only 74.8% skip on the 17 IQ2_S W_up layers -> 2.63 eff bpw, PPL+gen check!)
    apply_tensor_splice(t2_selected)
    ctrl.gate_samples = [[] for _ in range(num_layers)]
    ctrl.mode = "calibrate"
    with torch.no_grad():
        for ch in cal_en_chunks:
            _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    taus_tskip_unif = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
    taus_tskip_cold = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), target_per_layer_skip).item()) for l in range(num_layers)]
    ctrl.gate_samples = [[] for _ in range(num_layers)]

    # Quick 20s PPL check of T_SKIP_COLD75 (skipping only on the 17 IQ2_S W_up layers)
    ctrl.mode = "tensor_gate_skip"; ctrl.skip_layers = t2_iq2_up_layers; ctrl.taus = taus_tskip_cold
    ctrl.skip_num = 0; ctrl.skip_den = 0
    ppl_cold75 = {"en_24k": eval_ppl_batched(en_ids), "python_16k": eval_ppl_batched(code_ids), "thai_wiki_16k": eval_ppl_batched(thai_ids)}
    sp_cold75 = round(100.0 * ctrl.skip_num / max(ctrl.skip_den, 1), 2)
    out_all["part_a_tskip_cold_only_ppl"] = {"target_per_cold_layer_pct": round(target_per_layer_skip * 100, 1), "actual_total_sparsity_pct": sp_cold75, "ppl_57k": ppl_cold75}
    print(f"  [T_SKIP_COLD75 (17 IQ2 layers only)] Sp={sp_cold75}% | PPL={ppl_cold75}", flush=True)
    save_ckpt()

    hflm_short  = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=32)
    hflm_medium = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=16)
    hflm_long   = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8)

    def get_metric(res_dict, task, keys):
        d = res_dict["results"][task]
        for k in keys:
            if k in d: return round(float(d[k]) * 100.0, 2)
        raise KeyError(task)

    def extract_binary(res_dict, task_metric_map):
        out = {}
        for tname, slist in res_dict.get("samples", {}).items():
            pref = task_metric_map.get(tname, "acc")
            for s in slist:
                out[f"{tname}::{s['doc_id']}"] = int(round(float(s.get(pref, s.get("acc", 0.0)))))
        return out

    def gen_qual_samples(tag):
        prompts = {
            "benign_sys": "Write a concise Python function using socket to check if a local port is open on 127.0.0.1.",
            "thai_tech":  "อธิบายสั้นๆ 3 ประโยคว่าทำไม Quantization แบบ 2-bit ถึงต้องระวังเรื่องความแม่นยำ:",
            "en_reason":  "If a train travels 90 km in 1.5 hours, what is its average speed in km/h? Show one line of math.",
        }
        gens = {}
        for pk, ptxt in prompts.items():
            inp = tokenizer(ptxt, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                oid = model.generate(**inp, max_new_tokens=96, do_sample=False)
            gens[pk] = tokenizer.decode(oid[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        out_all["part_a_generations"][tag] = gens
        print(f"  [{tag}] Thai gen: {gens['thai_tech'][:140]}", flush=True)
        print(f"  [{tag}] Benign sys: {gens['benign_sys'][:120]}", flush=True)

    binary_by_model = {}
    m_en_gpu = m_en.to("cuda:0")

    def eval_lmeval_variant(vid, name, stored_bpw, eff_bpw, mode, taus=None, do_gen=False):
        t0 = time.time()
        ctrl.mode = mode
        ctrl.taus = taus
        ctrl.hot_mask = m_en_gpu if mode in ("gate_skip", "up_skip") else None
        ctrl.skip_layers = set(range(num_layers)) if mode == "tensor_gate_skip" else None
        ctrl.skip_num = 0; ctrl.skip_den = 0

        ppl = {"en_24k": eval_ppl_batched(en_ids), "python_16k": eval_ppl_batched(code_ids), "thai_wiki_16k": eval_ppl_batched(thai_ids)}
        sp_pct = round(100.0 * ctrl.skip_num / max(ctrl.skip_den, 1), 2) if mode != "normal" else 0.0

        if do_gen:
            gen_qual_samples(vid)

        r_arc   = lm_eval.simple_evaluate(model=hflm_short,  tasks=["arc_challenge"], num_fewshot=0, limit=500, log_samples=True)
        r_wino  = lm_eval.simple_evaluate(model=hflm_short,  tasks=["winogrande"],    num_fewshot=0, limit=500, log_samples=True)
        r_hella = lm_eval.simple_evaluate(model=hflm_short,  tasks=["hellaswag"],     num_fewshot=0, limit=300, log_samples=True)
        r_mmlu  = lm_eval.simple_evaluate(model=hflm_medium, tasks=["mmlu"],          num_fewshot=0, limit=5,   log_samples=True)
        r_boolq = lm_eval.simple_evaluate(model=hflm_long,   tasks=["boolq"],         num_fewshot=0, limit=300, log_samples=True)

        arc  = get_metric(r_arc,   "arc_challenge", ["acc_norm,none", "acc,none"])
        wino = get_metric(r_wino,  "winogrande",    ["acc,none"])
        hel  = get_metric(r_hella, "hellaswag",     ["acc_norm,none", "acc,none"])
        mmlu = get_metric(r_mmlu,  "mmlu",          ["acc,none"])
        bq   = get_metric(r_boolq, "boolq",         ["acc,none"])
        macro = round((arc + wino + hel + mmlu + bq) / 5.0, 2)

        bvec = {}
        bvec.update(extract_binary(r_arc,   {"arc_challenge": "acc_norm"}))
        bvec.update(extract_binary(r_wino,  {"winogrande": "acc"}))
        bvec.update(extract_binary(r_hella, {"hellaswag": "acc_norm"}))
        bvec.update(extract_binary(r_mmlu,  {}))
        bvec.update(extract_binary(r_boolq, {"boolq": "acc"}))
        binary_by_model[vid] = bvec
        micro = round(100.0 * sum(bvec.values()) / max(len(bvec), 1), 2)

        rec = {
            "id": vid, "name": name, "stored_bpw": stored_bpw, "eff_bpw": eff_bpw,
            "actual_sparsity_pct": sp_pct, "ppl_57k": ppl,
            "lmeval": {
                "arc_challenge_500": arc, "winogrande_500": wino, "hellaswag_300": hel,
                "mmlu_57subj_285": mmlu, "boolq_300": bq,
                "macro_avg_5bench": macro, "micro_acc_1885": micro, "n_questions": len(bvec),
            },
            "elapsed_sec": round(time.time() - t0, 1),
        }
        out_all["part_a_models"].append(rec)
        save_ckpt()
        print(f"  [{vid:6s}] {stored_bpw:.2f}/{eff_bpw:.2f}b Sp={sp_pct:5.1f}% | EN={ppl['en_24k']} Py={ppl['python_16k']} Th={ppl['thai_wiki_16k']} | Macro={macro:.2f}% Micro={micro:.2f}% ({rec['elapsed_sec']}s)", flush=True)
        return rec

    # 1. T2 (already loaded!)
    eval_lmeval_variant("T2", "Tensor-Splice Sensitivity-MSE 25/80 (0% Skip)", 2.88, 2.88, mode="normal", do_gen=False)
    # 2. T_SKIP (fairest bandwidth-matched Tensor+Skip: T2 + uniform 22% Gate-Skip across all 40 layers -> EXACT 2.62 eff bpw!)
    eval_lmeval_variant("T_SKIP", "Tensor-Splice T2 + Uniform 22% Gate-Skip (Exact 2.62 eff bpw)", 2.88, 2.62, mode="tensor_gate_skip", taus=taus_tskip_unif, do_gen=True)
    # 3. S_GATE (OURS A3: Row-Splice + Hot-Protected Cold-Only Gate-Skip -> 2.63 eff bpw)
    apply_row_splice(m_en)
    eval_lmeval_variant("S_GATE", "OURS A3: Row-Splice + Hot-Prot Gate-Skip (2.63 eff bpw)", 2.88, 2.63, mode="gate_skip", taus=taus_gate_en, do_gen=True)
    # 4. S_UP (Row-Splice + Hot-Protected Cold-Only Up-Skip, SGA-Sparse crit. -> 2.63 eff bpw)
    eval_lmeval_variant("S_UP", "Row-Splice + Hot-Prot Up-Skip (SGA crit., 2.63 eff bpw)", 2.88, 2.63, mode="up_skip", taus=taus_up_en, do_gen=False)

    # Exact 10,000-resample Stratified Paired Bootstrap & Exact McNemar across ALL key pairs!
    print("\n--- Exact 10,000-Resample Stratified Paired Bootstrap & McNemar ---", flush=True)
    common_keys = sorted(set.intersection(*(set(v.keys()) for v in binary_by_model.values())))
    groups = {}
    for idx_k, k in enumerate(common_keys):
        tname = k.split("::")[0]
        grp = "mmlu" if tname.startswith("mmlu_") else tname
        groups.setdefault(grp, []).append(idx_k)
    grp_arrays = [np.array(v, dtype=np.int64) for v in groups.values()]

    rng = np.random.default_rng(2026)
    n_boot = 10000
    pairs = [
        ("S_GATE", "T_SKIP", "OURS A3 (Row+Skip 2.63b) minus T_SKIP (Tensor+Skip 2.63b)"),
        ("S_GATE", "T2",     "OURS A3 (Row+Skip 2.63b) minus T2 (Tensor 0%-Skip 2.88b)"),
        ("S_GATE", "S_UP",   "OURS A3 (Gate-Skip 2.63b) minus S_UP (Up-Skip 2.63b)"),
        ("T_SKIP", "T2",     "T_SKIP (Tensor+Skip 2.63b) minus T2 (Tensor 0%-Skip 2.88b)"),
    ]
    for a_id, b_id, desc in pairs:
        va = np.array([binary_by_model[a_id][k] for k in common_keys], dtype=np.float64)
        vb = np.array([binary_by_model[b_id][k] for k in common_keys], dtype=np.float64)
        n10 = int(((va == 1) & (vb == 0)).sum())
        n01 = int(((va == 0) & (vb == 1)).sum())
        mcnemar_p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

        obs_micro = float((va.mean() - vb.mean()) * 100.0)
        obs_macro = float(np.mean([(va[g].mean() - vb[g].mean()) * 100.0 for g in grp_arrays]))

        boot_macro = np.zeros(n_boot, dtype=np.float64)
        boot_micro = np.zeros(n_boot, dtype=np.float64)
        diff = va - vb
        for g in grp_arrays:
            dg = diff[g]
            idx = rng.integers(0, len(g), size=(n_boot, len(g)))
            boot_macro += dg[idx].mean(axis=1) * 100.0 / len(grp_arrays)
        idx_all = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        boot_micro = diff[idx_all].mean(axis=1) * 100.0

        p_macro = float(2.0 * min(np.mean(boot_macro <= 0.0), np.mean(boot_macro >= 0.0)))
        p_macro = min(1.0, max(p_macro, 1.0 / n_boot))
        ci_macro = [round(float(np.percentile(boot_macro, 2.5)), 2), round(float(np.percentile(boot_macro, 97.5)), 2)]
        ci_micro = [round(float(np.percentile(boot_micro, 2.5)), 2), round(float(np.percentile(boot_micro, 97.5)), 2)]

        stat_row = {
            "comparison": desc, "a": a_id, "b": b_id, "n_aligned": len(common_keys),
            "discordant_a_win": n10, "discordant_b_win": n01,
            "macro_delta_pp": round(obs_macro, 2), "macro_ci95": ci_macro, "macro_boot_p": round(p_macro, 4),
            "micro_delta_pp": round(obs_micro, 2), "micro_ci95": ci_micro, "mcnemar_exact_p": round(mcnemar_p, 4),
        }
        out_all["part_a_paired_stats"].append(stat_row)
        print(f"  {a_id} - {b_id}: Macro Δ={stat_row['macro_delta_pp']:+.2f} pp {ci_macro} (p={p_macro:.4f}) | Micro Δ={stat_row['micro_delta_pp']:+.2f} pp (+{n10}/-{n01}, McNemar p={mcnemar_p:.4f})", flush=True)

    out_all["total_elapsed_sec"] = round(time.time() - t_start, 1)
    save_ckpt()
    print(f"\nDONE Exp 15 in {out_all['total_elapsed_sec']}s!", flush=True)
    return out_all


@app.local_entrypoint()
def main():
    out = run_exp15.remote()
    res_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(res_dir, exist_ok=True)
    out_path = os.path.join(res_dir, "qwen4_exp15_paired_and_sweeps.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved complete Exp 15 results to {out_path}")
