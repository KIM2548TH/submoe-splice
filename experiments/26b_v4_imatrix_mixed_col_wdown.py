"""
Experiment 26b (v4.0 Track B — Fast Batched H200 Sweep):
  Activation-Weighted (`imatrix`) Mixed-Precision Column-Major W_down for 16 GB T4 + Dual-Skip!

Key Physics Hypothesis:
  - Exp 26 Track A1 just proved coarse Inter-Expert Top-p Skip hurts PPL badly on fine-grained
    256-expert Qwen4-35B-A3B (13.4% exp skip on Q4_K_S -> EN 8.809 / Thai 18.346 at 3.75 eff bpw,
    strictly dominated by Intra-Expert Neuron Dual-Skip at 2.42 eff bpw!).
  - Meanwhile, Exp 18 showed uniform 2-bit Column-Major W_down breaks Thai PPL (24.10), forcing
    v3.2 to use 3-bit NF3 on all 512 columns (3.50 bpw W_down -> 3.155 bpw stored, ~17.5 GB).
  - CAN `imatrix` E[(rw * z_j)^2] column importance put Top-K% Hot columns in 3-bit NF3 / 4-bit Col-Q4_0
    and Bottom-(100-K)% Cold columns in 2-bit NF2-ALS (100% Column-Major, 100% Dual-Skip compatible!),
    shrinking total model size below 15 GB (fits 16 GB Tesla T4!) AND eff_bpw down to 2.18-2.34 bpw
    WITHOUT hurting Thai PPL or 124K Bilingual NIAH?!
"""

import json
import os
import time
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("submoe-exp26b-v4-imatrix-col-wdown")
vol = modal.Volume.from_name("submoe-qwen3-vol", create_if_missing=True)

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


@app.function(image=image, gpu="H200", memory=147456, timeout=2400, volumes={"/vol": vol})
def run_exp26b():
    import ctypes
    import math
    import mmap
    import struct
    import types
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    t0 = time.time()
    print(f"=== EXP 26b: IMATRIX MIXED COLUMN-MAJOR W_DOWN ({torch.cuda.get_device_name(0)}) ===", flush=True)

    # 1. Native libggml-base.so bit-exact GGUF dequantizer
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

    # 2. Load cached Qwen4-35B-A3B BF16 + GGUFs
    hf_dir = snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    q4_path  = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    iq2_path = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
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
    bf16_dn = [layers[l].mlp.experts.down_proj.data.cpu().clone() for l in range(num_layers)]
    print(f"Loaded Qwen4-35B-A3B in {time.time() - t0:.1f}s", flush=True)

    # 3. Prepare batched (BS=4) 57,344-token PPL suite + 12K imatrix + 135K haystack
    def make_batches(ids, n_chunks, bs=4):
        seqs = [ids[i * 512:(i + 1) * 512] for i in range(n_chunks)]
        return [torch.tensor(seqs[i:i + bs], dtype=torch.long) for i in range(0, len(seqs), bs)]

    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    cal_ids = tokenizer.encode("\n\n".join(x for x in wt_val["text"] if len(x.strip()) > 30), add_special_tokens=False)
    cal_batches = make_batches(cal_ids, 8, bs=4)

    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    en_ids = tokenizer.encode("\n\n".join(x for x in wt_test["text"] if len(x.strip()) > 20), add_special_tokens=False)
    en_batches = make_batches(en_ids, 48, bs=4)  # 24,576 tok

    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_ids = tokenizer.encode("\n\n".join(x["output"] for x in py_ds.select(range(800)) if len(x["output"]) > 120), add_special_tokens=False)
    py_batches = make_batches(py_ids, 32, bs=4)  # 16,384 tok

    th_ds = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    th_parts = []
    for row in th_ds:
        if len(row["text"]) > 400:
            th_parts.append(row["text"])
        if len(th_parts) >= 80:
            break
    th_ids = tokenizer.encode("\n\n".join(th_parts), add_special_tokens=False)
    th_batches = make_batches(th_ids, 32, bs=4)  # 16,384 tok

    imat_batches = (
        make_batches(cal_ids, 8, bs=4)
        + make_batches(py_ids[32 * 512:], 8, bs=4)
        + make_batches(th_ids[32 * 512:], 8, bs=4)
    )

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    hay_ids = tokenizer.encode("\n\n".join(x for x in wt_train["text"] if len(x.strip()) > 60), add_special_tokens=False)
    while len(hay_ids) < 135000:
        hay_ids = hay_ids + hay_ids

    # 4. Fast MoE hook (supports batched BS=4 forward!)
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

    # 5. Collect 12K mixed EN+Py+Thai imatrix E[(rw*z)^2] (BS=4 -> ~25s!)
    t_im = time.time()
    ctrl.imat_z2 = torch.zeros((num_layers, num_experts, d_ff), device="cuda:0", dtype=torch.float32)
    ctrl.mode = "cal_imat"
    with torch.no_grad():
        for b in imat_batches:
            _ = model(input_ids=b.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    imat_z2_cpu = ctrl.imat_z2.cpu()
    del ctrl.imat_z2
    print(f"Collected 12K imatrix (BS=4) in {time.time() - t_im:.1f}s", flush=True)

    # Load T2 gate_up_proj ONCE (shared by all Track B W_down variants!)
    def fn_gu(l):
        gn = f"blk.{l}.ffn_gate_exps.weight"
        un = f"blk.{l}.ffn_up_exps.weight"
        wg = (gguf_q4 if gn in t2_set else gguf_iq2).dequant_3d(gn)
        wu = (gguf_q4 if un in t2_set else gguf_iq2).dequant_3d(un)
        return l, torch.cat([wg, wu], dim=1)

    with ThreadPoolExecutor(max_workers=12) as pool:
        for l, gu in pool.map(fn_gu, range(num_layers)):
            layers[l].mlp.experts.gate_up_proj.data.copy_(gu.to("cuda:0"))
    b_g_t2, b_u_t2 = 3.081, 2.884

    # Calibrate uniform 22% & 35% gate thresholds ONCE (W_gate is fixed across all variants!)
    ctrl.gate_samples = [[] for _ in range(num_layers)]
    ctrl.mode = "cal_gate"
    with torch.no_grad():
        for b in cal_batches:
            _ = model(input_ids=b.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    t22 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
    t35 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.35).item()) for l in range(num_layers)]
    ctrl.gate_samples = [[] for _ in range(num_layers)]

    # 6. Column-Major Quantizers
    nf3_levels = torch.tensor([-1.0, -0.618489, -0.351807, -0.115723, 0.115723, 0.351807, 0.618489, 1.0], device="cuda", dtype=torch.float32)
    nf3_mids   = (0.5 * (nf3_levels[:-1] + nf3_levels[1:])).contiguous()
    nf2_levels = torch.tensor([-1.0, -0.29978, 0.29978, 1.0], device="cuda", dtype=torch.float32)
    nf2_mids   = (0.5 * (nf2_levels[:-1] + nf2_levels[1:])).contiguous()

    @torch.no_grad()
    def quant_col_nf(w_col, levels, mids, iters=3):
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        s = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        for _ in range(iters):
            codes = torch.bucketize(wg / s, mids)
            q = levels[codes]
            s = (wg * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-7)
        codes = torch.bucketize(wg / s, mids)
        return (levels[codes] * s).view(E, df, dm)

    @torch.no_grad()
    def quant_col_q4_0(w_col):
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        d = amax / 7.5
        q = torch.clamp(torch.round(wg / d + 8.0), 0.0, 15.0) - 8.0
        return (q * d).view(E, df, dm)

    @torch.no_grad()
    def apply_wdown_variant(variant):
        for l in range(num_layers):
            w_col = bf16_dn[l].to(device="cuda", dtype=torch.float32).transpose(1, 2).contiguous()
            if variant == "nf3":
                out = quant_col_nf(w_col, nf3_levels, nf3_mids, iters=2)
            elif variant == "nf2":
                out = quant_col_nf(w_col, nf2_levels, nf2_mids, iters=3)
            else:
                imp = imat_z2_cpu[l].to("cuda")
                if variant == "imat_hot35_nf3_cold65_nf2":
                    k_hot = int(round(0.35 * d_ff))
                    hi = quant_col_nf(w_col, nf3_levels, nf3_mids, iters=2)
                elif variant == "imat_hot50_nf3_cold50_nf2":
                    k_hot = int(round(0.50 * d_ff))
                    hi = quant_col_nf(w_col, nf3_levels, nf3_mids, iters=2)
                elif variant == "imat_hot25_q4_cold75_nf2":
                    k_hot = int(round(0.25 * d_ff))
                    hi = quant_col_q4_0(w_col)
                elif variant == "imat_hot35_q4_cold65_nf2":
                    k_hot = int(round(0.35 * d_ff))
                    hi = quant_col_q4_0(w_col)
                else:
                    raise ValueError(variant)
                lo = quant_col_nf(w_col, nf2_levels, nf2_mids, iters=3)
                _, top_idx = torch.topk(imp, k=k_hot, dim=-1)
                hot_mask = torch.zeros((num_experts, d_ff), device="cuda", dtype=torch.bool)
                hot_mask.scatter_(1, top_idx, True)
                out = torch.where(hot_mask.unsqueeze(-1), hi, lo)
            layers[l].mlp.experts.down_proj.data.copy_(out.transpose(1, 2).contiguous().to(torch.bfloat16))

    @torch.no_grad()
    def eval_ppl_57k(tag, b_dn, taus):
        ctrl.mode = "skip" if taus is not None else "normal"
        ctrl.taus = taus
        ctrl.skip_num = 0
        ctrl.skip_den = 0
        res = {}
        for name, batches in [("en_24k", en_batches), ("python_16k", py_batches), ("thai_wiki_16k", th_batches)]:
            tot_nll, tot_tok = 0.0, 0
            for b in batches:
                inp = b.to("cuda:0")
                logits = model(input_ids=inp, use_cache=False).logits
                shift_logits = logits[:, :-1, :].float()
                shift_labels = inp[:, 1:]
                loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), reduction="sum")
                tot_nll += float(loss.item())
                tot_tok += int(shift_labels.numel())
            res[name] = round(math.exp(tot_nll / tot_tok), 3)
        s_nrn = ctrl.skip_num / max(1, ctrl.skip_den) if taus is not None else 0.0
        stored = (b_g_t2 + b_u_t2 + b_dn) / 3.0
        eff_bpw = (b_g_t2 + (1.0 - s_nrn) * (b_u_t2 + b_dn)) / 3.0
        # Exact MoE GB (40L x 256E x 3 x 2048 x 512 = 32.21B MoE params -> 4.0265 GB per bpw) + ~3.1 GB dense/embed/lm_head
        est_total_gb = round(stored * 4.0265 + 3.10, 2)
        rec = {
            "id": tag,
            "wdown_bpw": b_dn,
            "stored_bpw": round(stored, 3),
            "est_total_gb": est_total_gb,
            "eff_bpw": round(eff_bpw, 3),
            "actual_skip_pct": round(100.0 * s_nrn, 2),
            "ppl_57k": res,
        }
        print(f"  [{tag}] wdown={b_dn:.2f}b stored={rec['stored_bpw']:.3f}b (~{est_total_gb:.2f}GB) eff={rec['eff_bpw']:.3f}b skip={rec['actual_skip_pct']:.1f}% | EN={res['en_24k']:.3f} Py={res['python_16k']:.3f} Th={res['thai_wiki_16k']:.3f}", flush=True)
        return rec

    @torch.no_grad()
    def eval_niah(taus):
        NIAH_SPECS = [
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
        ctrl.mode = "skip"
        ctrl.taus = taus
        by_len = {"32K": [0, 0], "64K": [0, 0], "124K": [0, 0]}
        for ctx_lbl, target_len, depth, en_code, th_city in NIAH_SPECS:
            needle = f"\n\n[CRITICAL ARCHIVE NOTE] The verified secret access code for province {th_city} is {en_code}. รหัสลับพิเศษสำหรับจังหวัด {th_city} คือ {en_code}.\n\n"
            question = "\n\nQuestion: According to the [CRITICAL ARCHIVE NOTE] hidden in the text above, what is the exact Thai province name and exact secret access code?\nAnswer (province and code only):"
            n_ids = tokenizer.encode(needle, add_special_tokens=False)
            q_ids = tokenizer.encode(question, add_special_tokens=False)
            fill_len = target_len - len(n_ids) - len(q_ids) - 1
            cut = int(fill_len * depth)
            prompt_ids = ([tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []) + hay_ids[:cut] + n_ids + hay_ids[cut:fill_len] + q_ids
            inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")
            past = None
            for pos in range(0, inp.shape[1] - 1, 4096):
                out = model(input_ids=inp[:, pos:min(pos + 4096, inp.shape[1] - 1)], past_key_values=past, use_cache=True)
                past = out.past_key_values
            tok = inp[:, -1:]
            gen_ids = []
            for _ in range(36):
                out = model(input_ids=tok, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_ids.append(int(nxt.item()))
                tok = nxt
                if int(nxt.item()) == tokenizer.eos_token_id:
                    break
            ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            if en_code in ans:
                by_len[ctx_lbl][0] += 1
            if th_city in ans:
                by_len[ctx_lbl][1] += 1
            del past
            torch.cuda.empty_cache()
        en_ok = sum(v[0] for v in by_len.values())
        th_ok = sum(v[1] for v in by_len.values())
        summary = {
            "32K_pct": round(100.0 * sum(by_len["32K"]) / 6.0, 1),
            "64K_pct": round(100.0 * sum(by_len["64K"]) / 6.0, 1),
            "124K_pct": round(100.0 * sum(by_len["124K"]) / 6.0, 1),
            "overall_pct": round(100.0 * (en_ok + th_ok) / 18.0, 1),
            "en_ok": en_ok,
            "th_ok": th_ok,
        }
        print(f"    -> NIAH: overall={summary['overall_pct']}% (32K={summary['32K_pct']}%, 64K={summary['64K_pct']}%, 124K={summary['124K_pct']}%, EN={en_ok}/9, TH={th_ok}/9)", flush=True)
        return summary

    # Record verified Track A1 Top-p Expert Skip negative ablation alongside Track B!
    results = {
        "gpu": torch.cuda.get_device_name(0),
        "model": "Qwen/Qwen4-35B-A3B",
        "track_a1_expert_skip_ablation": [
            {"id": "Q4_0skip_ref",   "eff_bpw": 4.330, "exp_skip_pct": 0.0,  "ppl_57k": {"en_24k": 8.448, "python_16k": 2.162, "thai_wiki_16k": 17.433}},
            {"id": "Q4_TopP92_min5", "eff_bpw": 4.133, "exp_skip_pct": 4.6,  "ppl_57k": {"en_24k": 8.581, "python_16k": 2.166, "thai_wiki_16k": 17.812}},
            {"id": "Q4_TopP88_min4", "eff_bpw": 3.749, "exp_skip_pct": 13.4, "ppl_57k": {"en_24k": 8.809, "python_16k": 2.185, "thai_wiki_16k": 18.346}},
            {"id": "Q4_TopP82_min4", "eff_bpw": 3.469, "exp_skip_pct": 19.9, "ppl_57k": {"en_24k": 9.160, "python_16k": 2.216, "thai_wiki_16k": 19.334}},
        ],
        "track_b_imatrix": [],
        "niah_checks": {},
    }

    configs = [
        ("V4_Pure_NF2",             "nf2",                       2.500),
        ("V4_ImatHot35NF3_ColdNF2", "imat_hot35_nf3_cold65_nf2", 2.850),
        ("V4_ImatHot50NF3_ColdNF2", "imat_hot50_nf3_cold50_nf2", 3.000),
        ("V4_ImatHot25Q4_ColdNF2",  "imat_hot25_q4_cold75_nf2",  3.000),
        ("V4_ImatHot35Q4_ColdNF2",  "imat_hot35_q4_cold65_nf2",  3.200),
        ("V4_NF3_Ref",              "nf3",                       3.500),
    ]

    best_t4_variant = None
    best_t4_score = 1e9
    for tag, wmode, b_dn in configs:
        apply_wdown_variant(wmode)
        r22 = eval_ppl_57k(f"{tag}_Skip22", b_dn, t22)
        r35 = eval_ppl_57k(f"{tag}_Skip35", b_dn, t35)
        results["track_b_imatrix"].extend([r22, r35])
        if r35["est_total_gb"] <= 15.3 and r35["ppl_57k"]["thai_wiki_16k"] < best_t4_score:
            best_t4_score = r35["ppl_57k"]["thai_wiki_16k"]
            best_t4_variant = (tag, wmode)

    # Run 124K Bilingual NIAH on the best <=15.3 GB T4-fitting winner at 35% Dual-Skip!
    if best_t4_variant:
        wtag, wmode = best_t4_variant
        print(f"\n--- 124K NIAH Check on Best T4-Fitting Winner: {wtag}_Skip35 ---", flush=True)
        apply_wdown_variant(wmode)
        results["niah_checks"][f"{wtag}_Skip35"] = eval_niah(t35)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    with open("/vol/qwen4_exp26b_v4_imatrix_col_wdown.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    vol.commit()
    print(f"\nDONE Exp 26b in {results['elapsed_sec']}s!", flush=True)
    return results


@app.local_entrypoint()
def main():
    res = run_exp26b.remote()
    out_local = os.path.join(REPO_ROOT, "results", "qwen4_exp26b_v4_imatrix_col_wdown.json")
    os.makedirs(os.path.dirname(out_local), exist_ok=True)
    with open(out_local, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved local results to {out_local}")
