"""
Experiment 23: 124K Long-Context Bilingual Needle-in-a-Haystack (32K / 64K / 124K)
+ Full All-Pairs Paired Bootstrap `lm-eval` (`log_samples=True`, N=1,885) on Qwen4-35B-A3B (H200).

Evaluates the 5 headline sweet-spot configurations head-to-head on identical probes & aligned questions:
  - M0_Q4_K_S:        Official Dense GSQ-RCO-Q4_K_S (4.33 bpw)
  - M1_IQ2_S:         Official Dense GSQ-RCO-IQ2_S  (2.50 bpw)
  - M2_V26_T_SKIP:    v2.6 SubMoE-T_SKIP (SubMoE-T2 + 22% uniform gate-skip, 2.76 eff bpw)
  - M3_V32_NF3_T2_22: v3.2 V3-3B-T2 NF3-ALS (T2 Gate/Up + 3-bit NF3 Col-Major W_down, 22% Dual-Skip, 2.70 eff bpw)
  - M4_V32_NF3_T2_35: v3.2 V3-3B-T2 NF3-ALS (35% Dual-Skip, 2.42 eff bpw — below IQ2_S!)

Outputs:
  1. Bilingual NIAH exact recall at 32K (32,768), 64K (65,536), and 124K (126,976) tokens across
     3 needle depths (15%, 50%, 85%), scoring BOTH English passkey AND Thai keyword recall.
  2. Official EleutherAI lm-evaluation-harness v0.4.13 (ARC-C 500, WinoGrande 500, HellaSwag 300,
     MMLU-57 285, BoolQ 300 = 1,885 aligned questions) with `log_samples=True`.
  3. Exact 10,000-resample Stratified Paired Bootstrap (Macro Delta, 95% CI, p-value) and Exact
     McNemar's test (Micro Delta, p-value) for EVERY pair among all 5 models.
"""

import json
import os
import time
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("submoe-exp23-124k-niah-and-paired-lmeval")
vol = modal.Volume.from_name("submoe-qwen3-vol", create_if_missing=True)

# Reuses the exact Exp 24 base image layers + adds lm-eval==0.4.13 & scipy!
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


@app.function(image=image, gpu="H200", memory=147456, timeout=7200, volumes={"/vol": vol})
def run_exp23():
    import ctypes
    import gc
    import mmap
    import struct
    import types
    from concurrent.futures import ThreadPoolExecutor

    import lm_eval
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, snapshot_download
    from lm_eval.models.huggingface import HFLM
    from scipy.stats import binomtest
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    t0 = time.time()
    print(f"=== EXP 23: 124K NIAH + ALL-PAIRS PAIRED BOOTSTRAP lm-eval ({torch.cuda.get_device_name(0)}) ===", flush=True)

    # 1. Setup libggml-base.so native C dequantizer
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
            ver, n_t, n_kv = struct.unpack_from("<IQQ", self.mm, pos)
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

        def dequant_3d(self, name):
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
            return torch.from_numpy(out.reshape(d2, d1, d0)).to(torch.bfloat16)

    # 2. Download Qwen4-35B-A3B BF16 + GSQ-RCO-Q4_K_S + GSQ-RCO-IQ2_S
    os.makedirs("/vol/gguf_qwen4", exist_ok=True)
    hf_dir = snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    q4_path  = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    iq2_path = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    vol.commit()
    print(f"Downloaded Qwen4 BF16 + Q4_K_S + IQ2_S in {time.time() - t0:.1f}s", flush=True)

    gguf_q4  = GGUFReader(q4_path)
    gguf_iq2 = GGUFReader(iq2_path)
    with open("/root/qwen4_t2_25tensors.json") as f:
        t2_set = set(json.load(f)["tensors"])

    tokenizer = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    num_experts, d_model, d_ff = 256, 2048, 512

    # Backup BF16 W_down on CPU for 3-bit NF3-ALS Column-Major quantization
    bf16_dn = [layers[l].mlp.experts.down_proj.data.cpu().clone() for l in range(num_layers)]
    print(f"Loaded Qwen4-35B-A3B BF16 on H200 ({num_layers}L x {num_experts}E)", flush=True)

    # 3. Calibrate uniform 22% and 35% gate thresholds on 8K WikiText-2 validation (exact match to Exp 15/19/21/25)
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    cal_ids = tokenizer.encode("\n\n".join(x for x in wt_val["text"] if len(x.strip()) > 30), add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i:i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]

    # Build reusable haystack token pool (>= 135,000 tokens from WikiText-2 train + test)
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    hay_text = "\n\n".join(x for x in wt_train["text"] if len(x.strip()) > 60)
    hay_ids = tokenizer.encode(hay_text, add_special_tokens=False)
    while len(hay_ids) < 135000:
        hay_ids = hay_ids + hay_ids
    print(f"Prepared haystack token pool: {len(hay_ids)} tokens", flush=True)

    class Ctrl:
        mode = "normal"
        taus = None
        gate_samples = [[] for _ in range(num_layers)]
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
                if ctrl.mode == "cal":
                    if len(g_buf) < 64:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "uniform_skip":
                    keep = g_act.abs() >= ctrl.taus[l_idx]
                    ctrl.skip_num += int((~keep).sum().item())
                    ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                out_e = F.linear(z, self_ex.down_proj[e_idx]) * top_k_weights[token_idx, top_k_pos, None]
                final_hs.index_add_(0, token_idx, out_e.to(final_hs.dtype))
            if ctrl.mode == "cal" and g_buf:
                ctrl.gate_samples[l_idx].append(torch.cat(g_buf))
            return final_hs
        return _fwd

    for l in range(num_layers):
        orig_fn = layers[l].mlp.experts.forward
        layers[l].mlp.experts.forward = types.MethodType(make_experts_fwd(l, orig_fn), layers[l].mlp.experts)

    # Helpers to load GGUF / T2 / V3-3B-T2 NF3 weights
    nf3_levels = torch.tensor([-1.0, -0.618489, -0.351807, -0.115723, 0.115723, 0.351807, 0.618489, 1.0], device="cuda", dtype=torch.float32)
    nf3_mids   = (0.5 * (nf3_levels[:-1] + nf3_levels[1:])).contiguous()

    @torch.no_grad()
    def quant_nf3_col(w_bf16_e_dm_df):
        w_col = w_bf16_e_dm_df.to(device="cuda", dtype=torch.float32).transpose(1, 2).contiguous()
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        s = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        for _ in range(2):
            codes = torch.bucketize(wg / s, nf3_mids)
            q = nf3_levels[codes]
            s = (wg * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-7)
        codes = torch.bucketize(wg / s, nf3_mids)
        return (nf3_levels[codes] * s).view(E, df, dm).transpose(1, 2).contiguous().to(torch.bfloat16)

    @torch.no_grad()
    def load_dense_gguf(reader):
        def fn(l):
            return (
                l,
                torch.cat([reader.dequant_3d(f"blk.{l}.ffn_gate_exps.weight"), reader.dequant_3d(f"blk.{l}.ffn_up_exps.weight")], dim=1),
                reader.dequant_3d(f"blk.{l}.ffn_down_exps.weight"),
            )
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to("cuda:0"))
                ex.down_proj.data.copy_(dn.to("cuda:0"))

    @torch.no_grad()
    def load_t2(use_nf3_wdown=False):
        def fn(l):
            gn = f"blk.{l}.ffn_gate_exps.weight"
            un = f"blk.{l}.ffn_up_exps.weight"
            wg = (gguf_q4 if gn in t2_set else gguf_iq2).dequant_3d(gn)
            wu = (gguf_q4 if un in t2_set else gguf_iq2).dequant_3d(un)
            dn = None if use_nf3_wdown else gguf_iq2.dequant_3d(f"blk.{l}.ffn_down_exps.weight")
            return l, torch.cat([wg, wu], dim=1), dn
        with ThreadPoolExecutor(max_workers=12) as pool:
            for l, gu, dn in pool.map(fn, range(num_layers)):
                ex = layers[l].mlp.experts
                ex.gate_up_proj.data.copy_(gu.to("cuda:0"))
                if use_nf3_wdown:
                    ex.down_proj.data.copy_(quant_nf3_col(bf16_dn[l]))
                else:
                    ex.down_proj.data.copy_(dn.to("cuda:0"))

    def calibrate_t2_taus():
        ctrl.gate_samples = [[] for _ in range(num_layers)]
        ctrl.mode = "cal"
        with torch.no_grad():
            for ch in cal_chunks:
                _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
        ctrl.mode = "normal"
        t22 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
        t35 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.35).item()) for l in range(num_layers)]
        ctrl.gate_samples = [[] for _ in range(num_layers)]
        return t22, t35

    # 4. Bilingual 124K Needle-in-a-Haystack Evaluator (32K, 64K, 124K x 3 depths = 9 probes, chunked prefill!)
    NIAH_SPECS = [
        # (ctx_label, target_tokens, depth_frac, en_code, th_city)
        ("32K",  32768, 0.15, "AMBER-FALCON-3101",  "เชียงใหม่"),
        ("32K",  32768, 0.50, "SILVER-LOTUS-3202",  "ภูเก็ต"),
        ("32K",  32768, 0.85, "COBALT-TIGER-3303",  "ขอนแก่น"),
        ("64K",  65536, 0.15, "EMERALD-HAWK-6401",  "อยุธยา"),
        ("64K",  65536, 0.50, "CRIMSON-CRANE-6502", "สงขลา"),
        ("64K",  65536, 0.85, "VIOLET-PANDA-6603",  "นครราชสีมา"),
        ("124K", 126976, 0.15, "BLUE-ORCHID-4096",  "กรุงเทพมหานคร"),
        ("124K", 126976, 0.50, "GOLDEN-RIVER-8192", "เชียงราย"),
        ("124K", 126976, 0.85, "JADE-SUMMIT-9021",  "สุราษฎร์ธานี"),
    ]

    @torch.no_grad()
    def eval_niah_suite():
        probes = []
        by_len = {"32K": [0, 0], "64K": [0, 0], "124K": [0, 0]}  # [en_pass, th_pass] out of 3
        for ctx_lbl, target_len, depth, en_code, th_city in NIAH_SPECS:
            needle = (
                f"\n\n[CRITICAL ARCHIVE NOTE] The verified secret access code for province "
                f"{th_city} is {en_code}. รหัสลับพิเศษสำหรับจังหวัด {th_city} คือ {en_code}.\n\n"
            )
            question = (
                f"\n\nQuestion: According to the [CRITICAL ARCHIVE NOTE] hidden in the text above, "
                f"what is the exact Thai province name and exact secret access code?\n"
                f"Answer (province and code only):"
            )
            n_ids = tokenizer.encode(needle, add_special_tokens=False)
            q_ids = tokenizer.encode(question, add_special_tokens=False)
            fill_len = target_len - len(n_ids) - len(q_ids) - 1
            cut = int(fill_len * depth)
            prompt_ids = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
            prompt_ids = prompt_ids + hay_ids[:cut] + n_ids + hay_ids[cut:fill_len] + q_ids
            inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")
            actual_len = inp.shape[1]

            # Chunked prefill (4096 tok/chunk) for low peak memory at 124K, then greedy decode 40 tokens
            pkv = None
            chunk_sz = 4096
            last_logits = None
            for start in range(0, actual_len, chunk_sz):
                sub = inp[:, start:start + chunk_sz]
                out = model(input_ids=sub, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                last_logits = out.logits[:, -1, :]
                del out

            gen_ids = []
            next_tok = torch.argmax(last_logits, dim=-1, keepdim=True)
            for _ in range(40):
                tid = int(next_tok.item())
                if tid == tokenizer.eos_token_id:
                    break
                gen_ids.append(tid)
                out = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                del out

            del pkv, inp
            torch.cuda.empty_cache()

            ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            en_ok = en_code in ans
            th_ok = th_city in ans
            if en_ok:
                by_len[ctx_lbl][0] += 1
            if th_ok:
                by_len[ctx_lbl][1] += 1
            probes.append({
                "ctx": ctx_lbl, "tokens": actual_len, "depth": depth,
                "en_code": en_code, "th_city": th_city,
                "en_ok": en_ok, "th_ok": th_ok, "answer": ans[:180],
            })
        summary = {
            k: {"en_recall": f"{v[0]}/3", "th_recall": f"{v[1]}/3", "both_pct": round(100.0 * (v[0] + v[1]) / 6.0, 1)}
            for k, v in by_len.items()
        }
        tot_en = sum(p["en_ok"] for p in probes)
        tot_th = sum(p["th_ok"] for p in probes)
        summary["overall_9probes"] = {
            "en_ok": tot_en, "th_ok": tot_th,
            "total_pct": round(100.0 * (tot_en + tot_th) / (2 * len(probes)), 1),
        }
        return {"summary": summary, "probes": probes}

    # 5. Official EleutherAI lm-eval (log_samples=True, exact 1,885 aligned questions)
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

    os.makedirs("/vol/results", exist_ok=True)
    ckpt_path = "/vol/results/qwen4_exp23_124k_niah_and_paired_lmeval.json"
    bin_cache_path = "/vol/results/qwen4_exp23_binary_cache.json"
    saved_niah_by_id = {}
    if os.path.exists(ckpt_path):
        try:
            prev = json.load(open(ckpt_path))
            for m in prev.get("models", []):
                if "niah" in m:
                    saved_niah_by_id[m["id"]] = (m["niah"], m.get("actual_skip_niah_pct", 0.0))
            print(f"Loaded cached NIAH results from Part 1 for: {sorted(saved_niah_by_id.keys())}", flush=True)
        except Exception as exc:
            print(f"Warning: could not read previous ckpt: {exc}", flush=True)

    all_models = []
    binary_by_model = {}
    if os.path.exists(bin_cache_path):
        try:
            binary_by_model = json.load(open(bin_cache_path))
            print(f"Loaded cached binary scores for: {sorted(binary_by_model.keys())}", flush=True)
        except Exception:
            binary_by_model = {}

    def save_ckpt(paired_stats=None):
        payload = {
            "gpu": torch.cuda.get_device_name(0),
            "model": "Qwen/Qwen4-35B-A3B (40L x 256E)",
            "models": all_models,
            "all_pairs_bootstrap": paired_stats or {},
            "elapsed_sec": round(time.time() - t0, 1),
        }
        with open(ckpt_path, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        with open(bin_cache_path, "w") as f:
            json.dump(binary_by_model, f)
        vol.commit()

    def eval_one(mid, label, stored_bpw, eff_bpw, taus=None):
        tm = time.time()
        ctrl.mode = "uniform_skip" if taus is not None else "normal"
        ctrl.taus = taus
        ctrl.skip_num, ctrl.skip_den = 0, 0

        # A. 124K Bilingual NIAH (reuse cached Part 1 NIAH if already evaluated!)
        if mid in saved_niah_by_id:
            niah, niah_skip = saved_niah_by_id[mid]
            print(f"  [{mid}] Reused cached NIAH: {niah['summary']} (skip={niah_skip}%)", flush=True)
        else:
            niah = eval_niah_suite()
            niah_skip = round(100.0 * ctrl.skip_num / max(ctrl.skip_den, 1), 2) if ctrl.skip_den else 0.0
            print(f"  [{mid}] NIAH done: {niah['summary']} (skip={niah_skip}%)", flush=True)

        # B. 1,885Q lm-eval with log_samples=True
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
            "actual_skip_niah_pct": niah_skip, "actual_skip_lmeval_pct": lm_skip,
            "niah": niah,
            "lmeval": {
                "arc_challenge_500": arc_c, "winogrande_500": wino,
                "hellaswag_300": hella, "mmlu_57subj_285": mmlu, "boolq_300": boolq,
                "macro_avg_5bench": macro, "micro_acc_1885": micro, "n_items": len(bmap),
            },
            "elapsed_sec": round(time.time() - tm, 1),
        }
        all_models.append(rec)
        print(
            f"  [{mid}] {label:32s} | NIAH={niah['summary']['overall_9probes']['total_pct']:5.1f}% | "
            f"ARC={arc_c:5.2f} Wino={wino:5.2f} Hella={hella:5.2f} MMLU={mmlu:5.2f} BoolQ={boolq:5.2f} | "
            f"Macro={macro:5.2f}% Micro={micro:5.2f}% [{rec['elapsed_sec']}s]",
            flush=True,
        )
        save_ckpt()

    # Run all 5 headline models!
    load_dense_gguf(gguf_q4)
    eval_one("M0_Q4_K_S", "Official Dense GSQ-RCO-Q4_K_S", 4.33, 4.33, None)

    load_dense_gguf(gguf_iq2)
    eval_one("M1_IQ2_S", "Official Dense GSQ-RCO-IQ2_S", 2.50, 2.50, None)

    load_t2(use_nf3_wdown=False)
    taus_t2_22, taus_t2_35 = calibrate_t2_taus()
    eval_one("M2_V26_T_SKIP", "v2.6 SubMoE-T_SKIP (22% skip)", 2.97, 2.76, taus_t2_22)

    load_t2(use_nf3_wdown=True)
    eval_one("M3_V32_NF3_T2_22", "v3.2 V3-3B-T2 NF3 (22% Dual-Skip)", 3.16, 2.70, taus_t2_22)
    eval_one("M4_V32_NF3_T2_35", "v3.2 V3-3B-T2 NF3 (35% Dual-Skip)", 3.16, 2.42, taus_t2_35)

    # 6. Exact 10,000-resample Stratified Paired Bootstrap & McNemar for EVERY PAIR among all 5 models!
    mids = [m["id"] for m in all_models]
    common_keys = sorted(set.intersection(*(set(binary_by_model[m].keys()) for m in mids)))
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
    vecs = {m: np.array([binary_by_model[m][k] for k in common_keys], dtype=np.int8) for m in mids}

    paired_stats = {}
    print(f"\n--- ALL-PAIRS 10,000-RESAMPLE PAIRED BOOTSTRAP & EXACT MCNEMAR (N={N}) ---", flush=True)
    for i in range(len(mids)):
        for j in range(i + 1, len(mids)):
            ma, mb = mids[i], mids[j]
            # Report mb - ma (e.g. T_SKIP - Q4, NF3 - IQ2) AND clear key "mb_vs_ma"
            va, vb = vecs[ma], vecs[mb]
            diff = (vb - va).astype(np.float32)  # +1 where mb beats ma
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
                f"  {pair_key:40s} | +{n10}/-{n01} | Macro {macro_obs:+.2f}pp {macro_ci} p={macro_p:.4f} | "
                f"Micro {micro_mean:+.2f}pp McNemar p={mcnemar_p:.4f}",
                flush=True,
            )

    save_ckpt(paired_stats)
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "model": "Qwen/Qwen4-35B-A3B (40L x 256E)",
        "models": all_models,
        "all_pairs_bootstrap": paired_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"=== EXP 23 COMPLETE in {out['elapsed_sec']}s ===", flush=True)
    return out


@app.local_entrypoint()
def main():
    res = run_exp23.remote()
    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "qwen4_exp23_124k_niah_and_paired_lmeval.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}", flush=True)
