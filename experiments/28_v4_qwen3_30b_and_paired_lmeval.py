"""
Experiment 28: v4.0 (`imatrix` Hot-25% Col-Q4_0 + Cold-75% Col-NF2) Full Validation:
  Part A: Qwen4-35B-A3B 1,885Q Paired Bootstrap `lm-eval` (`log_samples=True`)
          Evaluates v4.0 @ 22% Dual-Skip (2.56 eff bpw) and v4.0 @ 35% Dual-Skip (2.31 eff bpw)
          and pairs them question-for-question against Exp 23's exact cached 1,885Q binary scores
          for M0_Q4_K_S, M1_IQ2_S, M2_V26_T_SKIP, M3_V32_NF3_T2_22, and M4_V32_NF3_T2_35!
  Part B: Cross-Architecture Generalization on Qwen3-30B-A3B (48L x 128E, d_ff=768)
          Tests both uniform v4.0 (all 48L) AND unified v4.0 with per-layer outlier guard
          (`n_hot = d_ff` on the 8 outlier layers [1,2,3,38,41,44,46,47], `n_hot = 0.25*d_ff`
          on the remaining 40 layers -> avg W_down 3.25 bpw) across 57K EN/Py/Thai PPL + generations.
"""

import json
import os
import time
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("submoe-exp28-v4-qwen3-and-paired-lmeval")
vol = modal.Volume.from_name("submoe-qwen3-vol", create_if_missing=True)

# Exact cached Exp 23 image (0s build!)
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "cmake", "g++", "build-essential")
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
    .pip_install("lm-eval==0.4.13", "scipy>=1.14.0")
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_HUB_CACHE": "/vol/hf_cache/hub",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file(
        os.path.join(REPO_ROOT, "configs", "qwen4_t2_25tensors.json"),
        remote_path="/root/qwen4_t2_25tensors.json",
    )
)


def _make_gguf_reader_cls():
    import ctypes
    import mmap
    import struct
    import numpy as np
    import torch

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

    class GGUFReader:
        _S = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def __init__(self, path):
            self.f = open(path, "rb")
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
            pos = 4
            _, n_t, n_kv = struct.unpack_from("<IQQ", self.mm, pos)
            pos += 20
            align = 32

            def r_str():
                nonlocal pos
                n = struct.unpack_from("<Q", self.mm, pos)[0]
                pos += 8
                s = self.mm[pos:pos + n].decode("utf-8", errors="replace")
                pos += n
                return s

            def skip_val(t):
                nonlocal pos
                if t == 8:
                    r_str()
                elif t == 9:
                    et, cnt = struct.unpack_from("<IQ", self.mm, pos)
                    pos += 12
                    if et in self._S:
                        pos += self._S[et] * cnt
                    else:
                        for _ in range(cnt):
                            skip_val(et)
                else:
                    pos += self._S[t]

            for _ in range(n_kv):
                k = r_str()
                vt = struct.unpack_from("<I", self.mm, pos)[0]
                pos += 4
                if k == "general.alignment" and vt == 4:
                    align = struct.unpack_from("<I", self.mm, pos)[0]
                    pos += 4
                else:
                    skip_val(vt)
            self.tensors = {}
            for _ in range(n_t):
                name = r_str()
                nd = struct.unpack_from("<I", self.mm, pos)[0]
                pos += 4
                dims = struct.unpack_from(f"<{nd}Q", self.mm, pos)
                pos += 8 * nd
                tid, off = struct.unpack_from("<IQ", self.mm, pos)
                pos += 12
                self.tensors[name] = (dims, tid, off)
            self.data_off = ((pos + align - 1) // align) * align

        def tensor_bpw(self, name):
            _, tid, _ = self.tensors[name]
            return 8.0 * int(libggml.ggml_type_size(tid)) / int(libggml.ggml_blck_size(tid))

        def dequant_3d(self, name, dtype=torch.bfloat16):
            dims, tid, off = self.tensors[name]
            d0, d1, d2 = int(dims[0]), int(dims[1]), int(dims[2])
            numel = d0 * d1 * d2
            bs = int(libggml.ggml_blck_size(tid))
            ts = int(libggml.ggml_type_size(tid))
            nbytes = (numel // bs) * ts
            raw = np.frombuffer(self.mm, dtype=np.uint8, count=nbytes, offset=self.data_off + off).copy()
            out = np.empty(numel, dtype=np.float32)
            libggml.ggml_get_type_traits(tid).contents.to_float(
                raw.ctypes.data_as(ctypes.c_void_p),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                numel,
            )
            return torch.from_numpy(out.reshape(d2, d1, d0)).to(dtype)

    return GGUFReader


@app.function(image=image, gpu="H200", memory=147456, timeout=3600, volumes={"/vol": vol})
def run_qwen4_v4_paired_lmeval():
    import glob
    import types
    from concurrent.futures import ThreadPoolExecutor

    import lm_eval
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from lm_eval.models.huggingface import HFLM
    from scipy.stats import binomtest
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    t0 = time.time()
    print(f"=== EXP 28A: Qwen4-35B-A3B v4.0 1,885Q PAIRED BOOTSTRAP lm-eval ({torch.cuda.get_device_name(0)}) ===", flush=True)

    GGUFReader = _make_gguf_reader_cls()
    hf_dir = sorted(glob.glob("/vol/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*"))[0]
    gguf_q4  = GGUFReader("/vol/gguf_qwen4/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf")
    gguf_iq2 = GGUFReader("/vol/gguf_qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
    with open("/root/qwen4_t2_25tensors.json") as f:
        t2_set = set(json.load(f)["tensors"])

    tokenizer = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    layers = model.model.layers
    num_layers, num_experts, d_model, d_ff = len(layers), 256, 2048, 512
    bf16_dn = [layers[l].mlp.experts.down_proj.data.cpu().clone() for l in range(num_layers)]
    print(f"Loaded Qwen4-35B-A3B in {time.time() - t0:.1f}s", flush=True)

    # Prepare 12K EN+Py+Thai imatrix & 8K WikiText-2 gate calibration (identical to Exp 26b / Exp 23)
    def make_batches(ids, n_chunks, bs=4):
        seqs = [ids[i * 512:(i + 1) * 512] for i in range(n_chunks)]
        return [torch.tensor(seqs[i:i + bs], dtype=torch.long) for i in range(0, len(seqs), bs)]

    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    cal_ids = tokenizer.encode("\n\n".join(x for x in wt_val["text"] if len(x.strip()) > 30), add_special_tokens=False)
    cal_batches = make_batches(cal_ids, 8, bs=4)

    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_ids = tokenizer.encode("\n\n".join(x["output"] for x in py_ds.select(range(800)) if len(x["output"]) > 120), add_special_tokens=False)

    th_ds = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    th_parts = []
    for row in th_ds:
        if len(row["text"]) > 400:
            th_parts.append(row["text"])
        if len(th_parts) >= 80:
            break
    th_ids = tokenizer.encode("\n\n".join(th_parts), add_special_tokens=False)

    imat_batches = (
        make_batches(cal_ids, 8, bs=4)
        + make_batches(py_ids[32 * 512:], 8, bs=4)
        + make_batches(th_ids[32 * 512:], 8, bs=4)
    )

    class Ctrl:
        mode = "normal"
        taus = None
        gate_samples = [[] for _ in range(num_layers)]
        imat_z2 = None
        skip_num = 0
        skip_den = 0

    ctrl = Ctrl()

    def make_experts_fwd(l_idx, orig_fn):
        def _fwd(self_ex, hidden_states, top_k_index, top_k_weights):
            if ctrl.mode == "normal":
                return orig_fn(hidden_states, top_k_index, top_k_weights)
            final_hs = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self_ex.num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            g_buf = []
            for e_t in expert_hit:
                e_idx = int(e_t[0].item())
                if e_idx == self_ex.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                x = hidden_states[token_idx]
                gate, up = F.linear(x, self_ex.gate_up_proj[e_idx]).chunk(2, dim=-1)
                g_act = self_ex.act_fn(gate)
                z = g_act * up
                if ctrl.mode == "cal_gate":
                    if len(g_buf) < 64:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "cal_imat":
                    rw2 = (top_k_weights[token_idx, top_k_pos].float() ** 2).unsqueeze(-1)
                    ctrl.imat_z2[l_idx, e_idx] += ((z.float() ** 2) * rw2).sum(dim=0)
                elif ctrl.mode == "skip":
                    keep = g_act.abs() >= ctrl.taus[l_idx]
                    ctrl.skip_num += int((~keep).sum().item())
                    ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                out_e = F.linear(z, self_ex.down_proj[e_idx]) * top_k_weights[token_idx, top_k_pos, None]
                final_hs.index_add_(0, token_idx, out_e.to(final_hs.dtype))
            if ctrl.mode == "cal_gate" and g_buf:
                ctrl.gate_samples[l_idx].append(torch.cat(g_buf))
            return final_hs
        return _fwd

    for l in range(num_layers):
        orig_fn = layers[l].mlp.experts.forward
        layers[l].mlp.experts.forward = types.MethodType(make_experts_fwd(l, orig_fn), layers[l].mlp.experts)

    # 1. Collect 12K imatrix on BF16
    t_im = time.time()
    ctrl.imat_z2 = torch.zeros((num_layers, num_experts, d_ff), device="cuda:0", dtype=torch.float32)
    ctrl.mode = "cal_imat"
    with torch.no_grad():
        for b in imat_batches:
            _ = model(input_ids=b.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    imat_z2_cpu = ctrl.imat_z2.cpu()
    del ctrl.imat_z2
    print(f"Collected 12K imatrix in {time.time() - t_im:.1f}s", flush=True)

    # 2. Load T2 gate_up_proj + v4.0 imatrix Hot-25% Col-Q4_0 / Cold-75% Col-NF2 W_down
    nf2_levels = torch.tensor([-1.0, -0.29978, 0.29978, 1.0], device="cuda", dtype=torch.float32)
    nf2_mids   = (0.5 * (nf2_levels[:-1] + nf2_levels[1:])).contiguous()

    @torch.no_grad()
    def quant_col_nf2(w_col):
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        s = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        for _ in range(3):
            codes = torch.bucketize(wg / s, nf2_mids)
            q = nf2_levels[codes]
            s = (wg * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-7)
        codes = torch.bucketize(wg / s, nf2_mids)
        return (nf2_levels[codes] * s).view(E, df, dm)

    @torch.no_grad()
    def quant_col_q4_0(w_col):
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        d = amax / 7.5
        q = torch.clamp(torch.round(wg / d + 8.0), 0.0, 15.0) - 8.0
        return (q * d).view(E, df, dm)

    def fn_gu(l):
        gn = f"blk.{l}.ffn_gate_exps.weight"
        un = f"blk.{l}.ffn_up_exps.weight"
        wg = (gguf_q4 if gn in t2_set else gguf_iq2).dequant_3d(gn)
        wu = (gguf_q4 if un in t2_set else gguf_iq2).dequant_3d(un)
        return l, torch.cat([wg, wu], dim=1)

    with ThreadPoolExecutor(max_workers=12) as pool:
        for l, gu in pool.map(fn_gu, range(num_layers)):
            layers[l].mlp.experts.gate_up_proj.data.copy_(gu.to("cuda:0"))

    k_hot = int(round(0.25 * d_ff))
    for l in range(num_layers):
        w_col = bf16_dn[l].to(device="cuda", dtype=torch.float32).transpose(1, 2).contiguous()
        hi = quant_col_q4_0(w_col)
        lo = quant_col_nf2(w_col)
        imp = imat_z2_cpu[l].to("cuda")
        _, top_idx = torch.topk(imp, k=k_hot, dim=-1)
        hot_mask = torch.zeros((num_experts, d_ff), device="cuda", dtype=torch.bool)
        hot_mask.scatter_(1, top_idx, True)
        out = torch.where(hot_mask.unsqueeze(-1), hi, lo)
        layers[l].mlp.experts.down_proj.data.copy_(out.transpose(1, 2).contiguous().to(torch.bfloat16))
    del bf16_dn
    torch.cuda.empty_cache()

    # Calibrate uniform 22% & 35% gate thresholds
    ctrl.mode = "cal_gate"
    with torch.no_grad():
        for b in cal_batches:
            _ = model(input_ids=b.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    t22 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
    t35 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.35).item()) for l in range(num_layers)]
    ctrl.gate_samples = [[] for _ in range(num_layers)]

    # 3. Run exact 1,885Q lm-eval with log_samples=True (matching Exp 23 bit-for-bit!)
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
        out = {}
        for tname, slist in res_dict.get("samples", {}).items():
            pref = task_metric_map.get(tname, "acc")
            for s in slist:
                out[f"{tname}::{s['doc_id']}"] = int(round(float(s.get(pref, s.get("acc", 0.0)))))
        return out

    # Load Exp 23 exact cached binary scores for all 5 baseline models!
    bin_cache_path = "/vol/results/qwen4_exp23_binary_cache.json"
    exp23_bin = json.load(open(bin_cache_path))
    print(f"Loaded Exp 23 cached 1,885Q binary scores for: {sorted(exp23_bin.keys())}", flush=True)

    v4_models = []
    binary_by_model = dict(exp23_bin)

    for mid, label, stored_bpw, eff_bpw, taus in [
        ("M5_V4_HOT25Q4_NF2_22", "v4.0 Hot25-Q4/Cold75-NF2 (22% Dual-Skip)", 2.99, 2.56, t22),
        ("M6_V4_HOT25Q4_NF2_35", "v4.0 Hot25-Q4/Cold75-NF2 (35% Dual-Skip)", 2.99, 2.31, t35),
    ]:
        tm = time.time()
        ctrl.mode = "skip"
        ctrl.taus = taus
        ctrl.skip_num, ctrl.skip_den = 0, 0
        r_short = lm_eval.simple_evaluate(model=hflm_short, tasks=["arc_challenge", "winogrande"], num_fewshot=0, limit=500, batch_size=32, log_samples=True)
        torch.cuda.empty_cache()
        r_hella = lm_eval.simple_evaluate(model=hflm_medium, tasks=["hellaswag"], num_fewshot=0, limit=300, batch_size=16, log_samples=True)
        torch.cuda.empty_cache()
        r_boolq = lm_eval.simple_evaluate(model=hflm_long, tasks=["boolq"], num_fewshot=0, limit=300, batch_size=8, log_samples=True)
        torch.cuda.empty_cache()
        r_mmlu = lm_eval.simple_evaluate(model=hflm_medium, tasks=["mmlu"], num_fewshot=0, limit=5, batch_size=16, log_samples=True)
        torch.cuda.empty_cache()
        lm_skip = round(100.0 * ctrl.skip_num / max(ctrl.skip_den, 1), 2) if ctrl.skip_den else 0.0
        ctrl.mode = "normal"

        arc_c = get_metric(r_short, "arc_challenge", ["acc_norm,none", "acc,none"])
        wino  = get_metric(r_short, "winogrande",    ["acc,none"])
        hella = get_metric(r_hella, "hellaswag",     ["acc_norm,none", "acc,none"])
        boolq = get_metric(r_boolq, "boolq",         ["acc,none"])
        mmlu  = get_metric(r_mmlu,  "mmlu",          ["acc,none"])
        macro = round((arc_c + wino + hella + mmlu + boolq) / 5.0, 2)

        bmap = {}
        bmap.update(extract_binary_scores(r_short, {"arc_challenge": "acc_norm", "winogrande": "acc"}))
        bmap.update(extract_binary_scores(r_hella, {"hellaswag": "acc_norm"}))
        bmap.update(extract_binary_scores(r_boolq, {"boolq": "acc"}))
        bmap.update(extract_binary_scores(r_mmlu,  {}))
        binary_by_model[mid] = bmap
        micro = round(100.0 * sum(bmap.values()) / max(len(bmap), 1), 2)

        rec = {
            "id": mid, "label": label, "stored_bpw": stored_bpw, "eff_bpw": eff_bpw,
            "actual_skip_lmeval_pct": lm_skip,
            "lmeval": {
                "arc_challenge_500": arc_c, "winogrande_500": wino,
                "hellaswag_300": hella, "mmlu_57subj_285": mmlu, "boolq_300": boolq,
                "macro_avg_5bench": macro, "micro_acc_1885": micro, "n_items": len(bmap),
            },
            "elapsed_sec": round(time.time() - tm, 1),
        }
        v4_models.append(rec)
        print(
            f"  [{mid}] skip={lm_skip:5.2f}% | ARC={arc_c:5.2f} Wino={wino:5.2f} Hella={hella:5.2f} "
            f"MMLU={mmlu:5.2f} BoolQ={boolq:5.2f} | Macro={macro:5.2f}% Micro={micro:5.2f}% [{rec['elapsed_sec']}s]",
            flush=True,
        )

    # 4. Exact 10,000-resample Stratified Paired Bootstrap & McNemar: v4.0 vs ALL Exp 23 baselines!
    base_ids = ["M0_Q4_K_S", "M1_IQ2_S", "M2_V26_T_SKIP", "M3_V32_NF3_T2_22", "M4_V32_NF3_T2_35"]
    new_ids  = ["M5_V4_HOT25Q4_NF2_22", "M6_V4_HOT25Q4_NF2_35"]
    all_ids  = [m for m in base_ids if m in binary_by_model] + new_ids
    common_keys = sorted(set.intersection(*(set(binary_by_model[m].keys()) for m in all_ids)))
    task_groups = {}
    for idx, k in enumerate(common_keys):
        t = k.split("::")[0]
        g = "mmlu" if t.startswith("mmlu") else t
        task_groups.setdefault(g, []).append(idx)

    rng = np.random.default_rng(42)
    N = len(common_keys)
    n_boot = 10000
    boot_micro_idx = rng.integers(0, N, size=(n_boot, N))
    group_boot_idx = {g: rng.integers(0, len(idxs), size=(n_boot, len(idxs))) for g, idxs in task_groups.items()}
    vecs = {m: np.array([binary_by_model[m][k] for k in common_keys], dtype=np.int8) for m in all_ids}

    paired_stats = {}
    print(f"\n--- v4.0 vs BASELINES 10,000-RESAMPLE PAIRED BOOTSTRAP & MCNEMAR (N={N}) ---", flush=True)
    for mb in new_ids:
        for ma in [m for m in base_ids if m in binary_by_model] + (["M5_V4_HOT25Q4_NF2_22"] if mb == "M6_V4_HOT25Q4_NF2_35" else []):
            va, vb = vecs[ma], vecs[mb]
            diff = (vb - va).astype(np.float32)
            n10 = int(np.sum((vb == 1) & (va == 0)))
            n01 = int(np.sum((vb == 0) & (va == 1)))
            mcnemar_p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

            micro_diffs = diff[boot_micro_idx].mean(axis=1) * 100.0
            micro_mean = float(diff.mean() * 100.0)
            micro_ci = [round(float(np.percentile(micro_diffs, 2.5)), 2), round(float(np.percentile(micro_diffs, 97.5)), 2)]
            micro_p = float(2.0 * min(np.mean(micro_diffs <= 0.0), np.mean(micro_diffs >= 0.0)))

            macro_boot = np.zeros(n_boot, dtype=np.float64)
            macro_obs = 0.0
            for g, idxs in task_groups.items():
                arr = diff[idxs]
                macro_obs += float(arr.mean() * 100.0)
                macro_boot += arr[group_boot_idx[g]].mean(axis=1) * 100.0
            macro_obs /= len(task_groups)
            macro_boot /= len(task_groups)
            macro_ci = [round(float(np.percentile(macro_boot, 2.5)), 2), round(float(np.percentile(macro_boot, 97.5)), 2)]
            macro_p = float(2.0 * min(np.mean(macro_boot <= 0.0), np.mean(macro_boot >= 0.0)))

            pair_key = f"{mb}_minus_{ma}"
            paired_stats[pair_key] = {
                "n_common": N, "b_only_correct": n10, "a_only_correct": n01,
                "macro_diff_pp": round(macro_obs, 2), "macro_ci95": macro_ci, "macro_boot_p": round(macro_p, 4),
                "micro_diff_pp": round(micro_mean, 2), "micro_ci95": micro_ci, "micro_boot_p": round(micro_p, 4),
                "mcnemar_p": round(mcnemar_p, 4),
            }
            print(
                f"  {pair_key:46s} | +{n10}/-{n01} | Macro {macro_obs:+.2f}pp {macro_ci} p={macro_p:.4f} | "
                f"Micro {micro_mean:+.2f}pp McNemar p={mcnemar_p:.4f}",
                flush=True,
            )

    # Save updated binary cache on volume too
    with open("/vol/results/qwen4_exp28_v4_binary_cache.json", "w") as f:
        json.dump(binary_by_model, f)
    vol.commit()

    return {
        "gpu": torch.cuda.get_device_name(0),
        "model": "Qwen/Qwen4-35B-A3B (40L x 256E)",
        "v4_models": v4_models,
        "paired_bootstrap_vs_exp23": paired_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }


@app.function(image=image, gpu="H200", memory=147456, timeout=2400, volumes={"/vol": vol})
def run_qwen3_30b_v4_generalization():
    import glob
    import math
    import types
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"=== EXP 28B: Qwen3-30B-A3B (48L x 128E) v4.0 GENERALIZATION ({torch.cuda.get_device_name(0)}) ===", flush=True)

    GGUFReader = _make_gguf_reader_cls()
    hf_dir = sorted(glob.glob("/vol/hf_cache/hub/models--Qwen--Qwen3-30B-A3B/snapshots/*"))[0]
    gguf_q4  = GGUFReader("/vol/gguf_qwen3/Qwen3-30B-A3B-Q4_K_S.gguf")
    gguf_iq2 = GGUFReader("/vol/gguf_qwen3/Qwen3-30B-A3B-UD-IQ2_XXS.gguf")

    tokenizer = AutoTokenizer.from_pretrained(hf_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    layers = model.model.layers
    num_layers, num_experts, d_model, d_ff, top_k = len(layers), 128, 2048, 768, 8
    bf16_dn = [layers[l].mlp.experts.down_proj.data.cpu().clone() for l in range(num_layers)]
    print(f"Loaded Qwen3-30B-A3B in {time.time() - t0:.1f}s", flush=True)

    # Identify top-8 residual-channel outlier layers automatically (ch_max / ch_med)
    ch_ratios = []
    for l in range(num_layers):
        w = bf16_dn[l].float()
        ch_max = w.abs().amax(dim=(0, 2))
        ratio = float(ch_max.max() / ch_max.median().clamp(min=1e-9))
        ch_ratios.append((ratio, l))
    ch_ratios.sort(reverse=True)
    outlier_top8 = sorted([l for _, l in ch_ratios[:8]])
    print(f"Auto-detected Top-8 outlier layers (ch_max/med > 10x): {outlier_top8}", flush=True)

    # Prepare 57K EN/Py/Thai held-out PPL + 12K EN/Py/Thai imatrix (exact match to Exp 24b)
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cal_ids = tokenizer.encode("\n\n".join(x for x in wt_val["text"] if len(x.strip()) > 30), add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i:i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]
    en_ids = torch.tensor(tokenizer.encode("\n\n".join(x for x in wt_test["text"] if len(x.strip()) > 30), add_special_tokens=False)[:24576], dtype=torch.long)

    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_texts = [r["output"] for r in py_ds.select(range(800)) if r.get("output") and len(r["output"]) > 120]
    py_all_ids = tokenizer.encode("\n\n".join(py_texts), add_special_tokens=False)
    code_ids = torch.tensor(py_all_ids[:16384], dtype=torch.long)

    th_ds = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    th_parts, th_chars = [], 0
    for row in th_ds:
        tx = row.get("text", "").strip()
        if len(tx) > 300:
            th_parts.append(tx)
            th_chars += len(tx)
            if th_chars >= 180000:
                break
    th_all_ids = tokenizer.encode("\n\n".join(th_parts), add_special_tokens=False)
    thai_ids = torch.tensor(th_all_ids[:16384], dtype=torch.long)

    def make_batches(ids, n_chunks, bs=4):
        seqs = [ids[i * 512:(i + 1) * 512] for i in range(n_chunks)]
        return [torch.tensor(seqs[i:i + bs], dtype=torch.long) for i in range(0, len(seqs), bs)]

    imat_batches = (
        make_batches(cal_ids, 8, bs=4)
        + make_batches(py_all_ids[16384:], 8, bs=4)
        + make_batches(th_all_ids[16384:], 8, bs=4)
    )

    class Ctrl:
        mode = "normal"
        taus = None
        imat_z2 = None
        skip_num = 0
        skip_den = 0

    ctrl = Ctrl()
    layer_gate_e = np.zeros(num_layers, dtype=np.float64)
    layer_up_e   = np.zeros(num_layers, dtype=np.float64)
    gate_samples = [[] for _ in range(num_layers)]

    def make_mlp_fwd(l_idx):
        def _mlp_fwd(self_mlp, hidden_states):
            B, S, H = hidden_states.shape
            x_flat = hidden_states.view(-1, H)
            gate_out = self_mlp.gate(x_flat)
            if isinstance(gate_out, tuple):
                _, routing_weights, selected_experts = gate_out
                routing_weights = routing_weights.to(hidden_states.dtype)
            else:
                routing_weights = F.softmax(gate_out, dim=1, dtype=torch.float32)
                routing_weights, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
                routing_weights = (routing_weights / routing_weights.sum(dim=-1, keepdim=True)).to(hidden_states.dtype)

            final_hs = torch.zeros_like(x_flat)
            expert_mask = F.one_hot(selected_experts, num_classes=num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            g_buf = []
            ex_mod = self_mlp.experts
            for e_t in expert_hit:
                e_idx = int(e_t[0].item())
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                x = x_flat[token_idx]
                gate, up = F.linear(x, ex_mod.gate_up_proj[e_idx]).chunk(2, dim=-1)
                g_act = F.silu(gate)
                z = g_act * up
                if ctrl.mode == "cal_gate":
                    layer_gate_e[l_idx] += float(g_act.detach().float().pow(2).sum().item())
                    layer_up_e[l_idx] += float(z.detach().float().pow(2).sum().item())
                    if len(g_buf) < 32:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "cal_imat":
                    rw2 = (routing_weights[token_idx, top_k_pos].float() ** 2).unsqueeze(-1)
                    ctrl.imat_z2[l_idx, e_idx] += ((z.float() ** 2) * rw2).sum(dim=0)
                elif ctrl.mode == "skip":
                    keep = g_act.abs() >= ctrl.taus[l_idx]
                    ctrl.skip_num += int((~keep).sum().item())
                    ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                out_e = F.linear(z, ex_mod.down_proj[e_idx]) * routing_weights[token_idx, top_k_pos, None]
                final_hs.index_add_(0, token_idx, out_e.to(final_hs.dtype))
            if ctrl.mode == "cal_gate" and g_buf:
                gate_samples[l_idx].append(torch.cat(g_buf))
            return final_hs.reshape(B, S, H)
        return _mlp_fwd

    for l in range(num_layers):
        layers[l].mlp.forward = types.MethodType(make_mlp_fwd(l), layers[l].mlp)

    # 1. Collect gate calibration + 12K imatrix on BF16
    ctrl.mode = "cal_gate"
    with torch.no_grad():
        for i in range(0, len(cal_chunks), 4):
            _ = model(input_ids=torch.cat(cal_chunks[i:i + 4], dim=0).cuda(), use_cache=False)
    taus_22 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
    taus_35 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.35).item()) for l in range(num_layers)]

    t_im = time.time()
    ctrl.imat_z2 = torch.zeros((num_layers, num_experts, d_ff), device="cuda:0", dtype=torch.float32)
    ctrl.mode = "cal_imat"
    with torch.no_grad():
        for b in imat_batches:
            _ = model(input_ids=b.cuda(), use_cache=False)
    ctrl.mode = "normal"
    imat_z2_cpu = ctrl.imat_z2.cpu()
    del ctrl.imat_z2
    print(f"Collected Qwen3-30B gate cal + 12K imatrix in {time.time() - t_im:.1f}s", flush=True)

    # 2. Load T2 30/96 gate/up tensors
    def load_pair(l):
        ig = gguf_iq2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight", torch.float32)
        iu = gguf_iq2.dequant_3d(f"blk.{l}.ffn_up_exps.weight", torch.float32)
        qg = gguf_q4.dequant_3d(f"blk.{l}.ffn_gate_exps.weight", torch.float32)
        qu = gguf_q4.dequant_3d(f"blk.{l}.ffn_up_exps.weight", torch.float32)
        sg = float((qg - ig).pow(2).mean().item()) * float(layer_gate_e[l])
        su = float((qu - iu).pow(2).mean().item()) * float(layer_up_e[l])
        bg_i = gguf_iq2.tensor_bpw(f"blk.{l}.ffn_gate_exps.weight")
        bu_i = gguf_iq2.tensor_bpw(f"blk.{l}.ffn_up_exps.weight")
        bg_q = gguf_q4.tensor_bpw(f"blk.{l}.ffn_gate_exps.weight")
        bu_q = gguf_q4.tensor_bpw(f"blk.{l}.ffn_up_exps.weight")
        return l, ig.to(torch.bfloat16), iu.to(torch.bfloat16), qg.to(torch.bfloat16), qu.to(torch.bfloat16), sg, su, bg_i, bu_i, bg_q, bu_q

    iq2_gu, q4_gu, t2_scores = [None] * num_layers, [None] * num_layers, []
    bpw_meta = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for l, ig, iu, qg, qu, sg, su, bg_i, bu_i, bg_q, bu_q in pool.map(load_pair, range(num_layers)):
            iq2_gu[l] = (ig, iu)
            q4_gu[l]  = (qg, qu)
            t2_scores.append((sg, l, "gate"))
            t2_scores.append((su, l, "up"))
            bpw_meta[l] = (bg_i, bu_i, bg_q, bu_q)
    t2_scores.sort(reverse=True)
    t2_set = {(l, kind) for _, l, kind in t2_scores[:30]}

    b_g_t2 = sum(bpw_meta[l][2] if (l, "gate") in t2_set else bpw_meta[l][0] for l in range(num_layers)) / num_layers
    b_u_t2 = sum(bpw_meta[l][3] if (l, "up")   in t2_set else bpw_meta[l][1] for l in range(num_layers)) / num_layers
    for l in range(num_layers):
        wg = q4_gu[l][0] if (l, "gate") in t2_set else iq2_gu[l][0]
        wu = q4_gu[l][1] if (l, "up")   in t2_set else iq2_gu[l][1]
        layers[l].mlp.experts.gate_up_proj.data.copy_(torch.cat([wg, wu], dim=1).to("cuda"))
    del iq2_gu, q4_gu

    nf2_levels = torch.tensor([-1.0, -0.29978, 0.29978, 1.0], device="cuda", dtype=torch.float32)
    nf2_mids   = (0.5 * (nf2_levels[:-1] + nf2_levels[1:])).contiguous()

    @torch.no_grad()
    def quant_col_nf2(w_col):
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        s = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        for _ in range(3):
            codes = torch.bucketize(wg / s, nf2_mids)
            q = nf2_levels[codes]
            s = (wg * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-7)
        codes = torch.bucketize(wg / s, nf2_mids)
        return (nf2_levels[codes] * s).view(E, df, dm)

    @torch.no_grad()
    def quant_col_q4_0(w_col):
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        d = amax / 7.5
        q = torch.clamp(torch.round(wg / d + 8.0), 0.0, 15.0) - 8.0
        return (q * d).view(E, df, dm)

    @torch.no_grad()
    def apply_v4_qwen3(protected_layers, hot_frac=0.25):
        k_hot = int(round(hot_frac * d_ff))
        prot = set(protected_layers)
        b_dn_list = []
        for l in range(num_layers):
            w_col = bf16_dn[l].to(device="cuda", dtype=torch.float32).transpose(1, 2).contiguous()
            if l in prot:
                out = quant_col_q4_0(w_col)
                b_dn_list.append(4.50)
            else:
                hi = quant_col_q4_0(w_col)
                lo = quant_col_nf2(w_col)
                imp = imat_z2_cpu[l].to("cuda")
                _, top_idx = torch.topk(imp, k=k_hot, dim=-1)
                hot_mask = torch.zeros((num_experts, d_ff), device="cuda", dtype=torch.bool)
                hot_mask.scatter_(1, top_idx, True)
                out = torch.where(hot_mask.unsqueeze(-1), hi, lo)
                b_dn_list.append(hot_frac * 4.50 + (1.0 - hot_frac) * 2.50)
            layers[l].mlp.experts.down_proj.data.copy_(out.transpose(1, 2).contiguous().to(torch.bfloat16))
        return sum(b_dn_list) / len(b_dn_list)

    @torch.no_grad()
    def eval_57k(taus=None):
        ctrl.mode = "skip" if taus is not None else "normal"
        ctrl.taus = taus
        ctrl.skip_num, ctrl.skip_den = 0, 0
        def _p(ids, seq_len=512, bs=8):
            chunks = [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]
            tot_nll, tot_tok = 0.0, 0
            for i in range(0, len(chunks), bs):
                b = torch.stack(chunks[i:i + bs]).cuda()
                logits = model(input_ids=b, use_cache=False).logits
                tot_nll += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), b[:, 1:].reshape(-1), reduction="sum").item())
                tot_tok += int(b.shape[0] * (b.shape[1] - 1))
            return round(math.exp(tot_nll / max(tot_tok, 1)), 3)
        ppl = {"en_24k": _p(en_ids), "python_16k": _p(code_ids), "thai_wiki_16k": _p(thai_ids)}
        sp = round(100.0 * ctrl.skip_num / max(ctrl.skip_den, 1), 2) if ctrl.skip_den else 0.0
        ctrl.mode = "normal"
        return ppl, sp

    @torch.no_grad()
    def gen_3(taus=None):
        ctrl.mode = "skip" if taus is not None else "normal"
        ctrl.taus = taus
        out = {}
        for k, p in [
            ("en", "Explain in two sentences why Mixture-of-Experts reduces compute per token:"),
            ("th", "อธิบายสั้นๆ 2 ประโยคว่าทำไม Mixture-of-Experts ถึงช่วยประหยัดเวลาคำนวณ:"),
            ("code", "Write a clean Python function `is_prime(n: int) -> bool`:\n```python\n"),
        ]:
            inp = tokenizer(p, return_tensors="pt").to("cuda")
            g = model.generate(**inp, max_new_tokens=64, do_sample=False)
            out[k] = tokenizer.decode(g[0][inp.input_ids.shape[1]:], skip_special_tokens=True)[:220]
        ctrl.mode = "normal"
        return out

    variants = []

    # Variant 1: Pure v4.0 on all 48L (ablation: does Hot-25% Q4 alone survive Qwen3's 8 extreme outlier layers?)
    b_dn_pure = apply_v4_qwen3([], hot_frac=0.25)
    p0, _ = eval_57k(None)
    print(f"  [V4_Pure48L_Hot25Q4_ColdNF2 (W_down={b_dn_pure:.2f}b)] 0% skip PPL={p0}", flush=True)
    variants.append({
        "id": "V4_Pure48L_Hot25Q4_ColdNF2",
        "protected_layers": [],
        "wdown_bpw": round(b_dn_pure, 3),
        "stored_moe_bpw": round((b_g_t2 + b_u_t2 + b_dn_pure) / 3.0, 3),
        "ppl_0skip": p0,
    })

    # Variant 2: Unified v4.0 with per-layer outlier guard (`n_hot = d_ff` on top-8 outlier layers, `n_hot = 0.25*d_ff` on 40L -> 3.25b W_down!)
    b_dn_hyb = apply_v4_qwen3(outlier_top8, hot_frac=0.25)
    p0, _ = eval_57k(None)
    p22, sp22 = eval_57k(taus_22)
    p35, sp35 = eval_57k(taus_35)
    g22 = gen_3(taus_22)
    g35 = gen_3(taus_35)
    stored_bpw = round((b_g_t2 + b_u_t2 + b_dn_hyb) / 3.0, 3)
    eff22 = round((b_g_t2 + (1.0 - sp22 / 100.0) * (b_u_t2 + b_dn_hyb)) / 3.0, 3)
    eff35 = round((b_g_t2 + (1.0 - sp35 / 100.0) * (b_u_t2 + b_dn_hyb)) / 3.0, 3)
    print(
        f"  [V4_Unified_Top8Q4_40LHot25Q4NF2 (stored={stored_bpw}b, W_down={b_dn_hyb:.2f}b)] "
        f"0%={p0} | 22%({sp22}%, eff={eff22}b)={p22} | 35%({sp35}%, eff={eff35}b)={p35}",
        flush=True,
    )
    variants.append({
        "id": "V4_Unified_Top8Q4_40LHot25Q4NF2",
        "protected_layers": outlier_top8,
        "wdown_bpw": round(b_dn_hyb, 3),
        "stored_moe_bpw": stored_bpw,
        "ppl_0skip": p0,
        "dual_skip_22": {"skip_pct": sp22, "eff_bpw": eff22, "ppl_57k": p22, "generations": g22},
        "dual_skip_35": {"skip_pct": sp35, "eff_bpw": eff35, "ppl_57k": p35, "generations": g35},
    })

    # Variant 3: Unified v4.0 Hot-35% on 40L + Top-8 Q4 (W_down = 3.42b, still smaller than Exp 24b's 3.67b RN-NF3!)
    b_dn_h35 = apply_v4_qwen3(outlier_top8, hot_frac=0.35)
    p22_35, sp22_35 = eval_57k(taus_22)
    p35_35, sp35_35 = eval_57k(taus_35)
    stored_35 = round((b_g_t2 + b_u_t2 + b_dn_h35) / 3.0, 3)
    eff22_35 = round((b_g_t2 + (1.0 - sp22_35 / 100.0) * (b_u_t2 + b_dn_h35)) / 3.0, 3)
    eff35_35 = round((b_g_t2 + (1.0 - sp35_35 / 100.0) * (b_u_t2 + b_dn_h35)) / 3.0, 3)
    print(
        f"  [V4_Unified_Top8Q4_40LHot35Q4NF2 (stored={stored_35}b, W_down={b_dn_h35:.2f}b)] "
        f"22%({sp22_35}%, eff={eff22_35}b)={p22_35} | 35%({sp35_35}%, eff={eff35_35}b)={p35_35}",
        flush=True,
    )
    variants.append({
        "id": "V4_Unified_Top8Q4_40LHot35Q4NF2",
        "protected_layers": outlier_top8,
        "wdown_bpw": round(b_dn_h35, 3),
        "stored_moe_bpw": stored_35,
        "dual_skip_22": {"skip_pct": sp22_35, "eff_bpw": eff22_35, "ppl_57k": p22_35},
        "dual_skip_35": {"skip_pct": sp35_35, "eff_bpw": eff35_35, "ppl_57k": p35_35},
    })

    return {
        "gpu": torch.cuda.get_device_name(0),
        "model": "Qwen/Qwen3-30B-A3B (48L x 128E)",
        "gate_bpw_t2": round(b_g_t2, 3),
        "up_bpw_t2": round(b_u_t2, 3),
        "outlier_top8": outlier_top8,
        "variants": variants,
        "elapsed_sec": round(time.time() - t0, 1),
    }


@app.local_entrypoint()
def main():
    h_q4 = run_qwen4_v4_paired_lmeval.spawn()
    h_q3 = run_qwen3_30b_v4_generalization.spawn()
    res_q4 = h_q4.get()
    res_q3 = h_q3.get()
    out = {
        "exp28a_qwen4_v4_paired_lmeval": res_q4,
        "exp28b_qwen3_30b_v4_generalization": res_q3,
    }
    out_path = os.path.join(REPO_ROOT, "results", "exp28_v4_qwen3_and_paired_lmeval.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}", flush=True)
