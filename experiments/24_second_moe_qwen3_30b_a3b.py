"""
Experiment 24: Second MoE Family Generalization — Qwen/Qwen3-30B-A3B (48L x 128E, top-8, d_ff=768).

Tests whether ALL core findings of SubMoE-Splice generalize to a completely different MoE architecture
(48 pure full-attention layers, 128 experts, d_ff=768, no DeltaNet, no ngram table) on exact 57,344
held-out PPL tokens (EN 24K + Python 16K + Thai Wiki 16K) + live EN/Thai/Code generations:
  1. Static Hot-Cold Neuron Energy Power Law (top 30% / 50% energy share).
  2. Official Baselines: BF16, Unsloth Q4_K_S, Unsloth Q2_K (size-matched), Unsloth UD-IQ2_XXS.
  3. Zero-Requantize Intra-Expert Row-Splicing (A3: 31.25% Hot Q4_K_S + 68.75% Cold UD-IQ2_XXS + Cold-Skip)
     vs. Zero-Requantize Whole-Tensor Splicing (T2 + T_SKIP 22% uniform gate-skip) at matched stored bpw.
  4. Training-Free Column-Major W_down Dual-Skip: 2-bit NF2-ALS (collapse check) vs. 3-bit NF3-ALS
     at 0%, 22%, and 35% True Dual-Skip (W_up + W_down).
"""

import json
import os
import time
import modal

app = modal.App("submoe-exp24-qwen3-30b-a3b-generalization")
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
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_HUB_CACHE": "/vol/hf_cache/hub",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)


@app.function(image=image, gpu="H200", memory=147456, timeout=3600, volumes={"/vol": vol})
def run_exp24():
    import ctypes
    import gc
    import math
    import mmap
    import struct
    import types

    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"=== EXP 24: SECOND MoE GENERALIZATION — Qwen3-30B-A3B ({torch.cuda.get_device_name(0)}) ===", flush=True)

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
            self.path = path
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

        def tensor_bpw(self, name):
            _, tid, _ = self.tensors[name]
            bs = int(libggml.ggml_blck_size(tid))
            ts = int(libggml.ggml_type_size(tid))
            return 8.0 * ts / bs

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
            return torch.from_numpy(out.reshape(d2, d1, d0))

    # 2. Download Qwen3-30B-A3B BF16 + Unsloth GGUFs (Q4_K_S, Q2_K, UD-IQ2_XXS) into /vol
    os.makedirs("/vol/gguf_qwen3", exist_ok=True)
    hf_dir = snapshot_download("Qwen/Qwen3-30B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    q4_path  = hf_hub_download("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_S.gguf", local_dir="/vol/gguf_qwen3")
    q2k_path = hf_hub_download("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q2_K.gguf", local_dir="/vol/gguf_qwen3")
    iq2_path = hf_hub_download("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-IQ2_XXS.gguf", local_dir="/vol/gguf_qwen3")
    vol.commit()
    print(f"Downloaded Qwen3-30B-A3B HF + 3 GGUFs in {time.time() - t0:.1f}s", flush=True)

    gguf_q4  = GGUFReader(q4_path)
    gguf_q2k = GGUFReader(q2k_path)
    gguf_iq2 = GGUFReader(iq2_path)

    tokenizer = AutoTokenizer.from_pretrained(hf_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    num_experts = model.config.num_experts
    d_model = model.config.hidden_size
    d_ff = model.config.moe_intermediate_size
    top_k = model.config.num_experts_per_tok
    print(f"Loaded Qwen3-30B-A3B BF16 on H200: {num_layers}L x {num_experts}E, top-{top_k}, d_model={d_model}, d_ff={d_ff}", flush=True)

    # Detect exact expert layout in transformers >= 5.3 (fused 3D gate_up_proj/down_proj vs ModuleList)
    ex0 = layers[0].mlp.experts
    is_fused_3d = hasattr(ex0, "gate_up_proj") and hasattr(ex0, "down_proj")
    gu_transposed = False
    dn_transposed = False
    if is_fused_3d:
        print(
            f"Detected Qwen3Moe fused 3D experts: gate_up_proj={tuple(ex0.gate_up_proj.shape)}, "
            f"down_proj={tuple(ex0.down_proj.shape)}",
            flush=True,
        )
        gu_transposed = (ex0.gate_up_proj.shape[1] == d_model and ex0.gate_up_proj.shape[2] == 2 * d_ff)
        dn_transposed = (ex0.down_proj.shape[1] == d_ff and ex0.down_proj.shape[2] == d_model)
    else:
        print(f"Detected Qwen3Moe ModuleList experts: type={type(ex0).__name__}", flush=True)

    # Keep BF16 W_down backup on CPU in canonical [E, d_model, d_ff] layout for NF2/NF3 Column-Major quantization
    bf16_dn = []
    for l in range(num_layers):
        ex = layers[l].mlp.experts
        if is_fused_3d:
            wd_t = ex.down_proj.data
            if dn_transposed:
                wd_t = wd_t.transpose(1, 2)
            bf16_dn.append(wd_t.cpu().clone())
        else:
            bf16_dn.append(torch.stack([ex[e].down_proj.weight.data.cpu().clone() for e in range(num_experts)], dim=0))

    # Helper to overwrite MoE expert weights cleanly regardless of HF layout
    @torch.no_grad()
    def set_layer_moe(l, wg_e_df_dm, wu_e_df_dm, wd_e_dm_df):
        ex = layers[l].mlp.experts
        if is_fused_3d:
            gu = torch.cat([wg_e_df_dm, wu_e_df_dm], dim=1)  # [E, 2*d_ff, d_model]
            if gu_transposed:
                gu = gu.transpose(1, 2).contiguous()
            wd = wd_e_dm_df.transpose(1, 2).contiguous() if dn_transposed else wd_e_dm_df
            ex.gate_up_proj.data.copy_(gu.to(dtype=torch.bfloat16, device="cuda"))
            ex.down_proj.data.copy_(wd.to(dtype=torch.bfloat16, device="cuda"))
        else:
            for e in range(num_experts):
                ex[e].gate_proj.weight.data.copy_(wg_e_df_dm[e].to(dtype=torch.bfloat16, device="cuda"))
                ex[e].up_proj.weight.data.copy_(wu_e_df_dm[e].to(dtype=torch.bfloat16, device="cuda"))
                ex[e].down_proj.weight.data.copy_(wd_e_dm_df[e].to(dtype=torch.bfloat16, device="cuda"))

    # 3. Prepare 8K cal + exact 57,344 held-out PPL tokens (EN 24K + Py 16K + Thai 16K)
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
    print(f"Prepared Held-Out Tokens: EN={len(en_ids)}, Py={len(code_ids)}, Thai={len(thai_ids)}", flush=True)

    # 4. Instrument Qwen3Moe MLP forward cleanly for calibration + dynamic skipping
    neuron_energy = torch.zeros((num_layers, num_experts, d_ff), dtype=torch.float32)
    layer_gate_e = np.zeros(num_layers, dtype=np.float64)
    layer_up_e   = np.zeros(num_layers, dtype=np.float64)
    gate_samples = [[] for _ in range(num_layers)]

    class Ctrl:
        mode = "normal"
        hot_mask = None
        taus = None
        skip_num = 0
        skip_den = 0

    ctrl = Ctrl()

    def make_mlp_fwd(l_idx):
        def _mlp_fwd(self_mlp, hidden_states):
            B, S, H = hidden_states.shape
            x_flat = hidden_states.view(-1, H)
            gate_out = self_mlp.gate(x_flat)
            if isinstance(gate_out, tuple):
                # transformers >= 5.3 Qwen3MoeTopKRouter returns (router_logits, routing_weights, selected_experts)
                router_logits, routing_weights, selected_experts = gate_out
                routing_weights = routing_weights.to(hidden_states.dtype)
            else:
                router_logits = gate_out
                routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
                routing_weights, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
                if getattr(self_mlp, "norm_topk_prob", getattr(model.config, "norm_topk_prob", True)):
                    routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
                routing_weights = routing_weights.to(hidden_states.dtype)

            final_hs = torch.zeros_like(x_flat)
            expert_mask = F.one_hot(selected_experts, num_classes=num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            g_buf = []
            ex_mod = self_mlp.experts

            for e_t in expert_hit:
                e_idx = int(e_t[0].item())
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                x = x_flat[token_idx]
                if is_fused_3d:
                    gu_w = ex_mod.gate_up_proj[e_idx].t() if gu_transposed else ex_mod.gate_up_proj[e_idx]
                    gate, up = F.linear(x, gu_w).chunk(2, dim=-1)
                    g_act = F.silu(gate)
                    z = g_act * up
                    wd = ex_mod.down_proj[e_idx].t() if dn_transposed else ex_mod.down_proj[e_idx]
                else:
                    gate = ex_mod[e_idx].gate_proj(x)
                    up = ex_mod[e_idx].up_proj(x)
                    g_act = F.silu(gate)
                    z = g_act * up
                    wd = ex_mod[e_idx].down_proj.weight

                if ctrl.mode == "cal":
                    neuron_energy[l_idx, e_idx] += z.detach().float().pow(2).sum(dim=0).cpu()
                    layer_gate_e[l_idx] += float(g_act.detach().float().pow(2).sum().item())
                    layer_up_e[l_idx] += float(z.detach().float().pow(2).sum().item())
                    if len(g_buf) < 32:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "uniform_skip":
                    keep = g_act.abs() >= ctrl.taus[l_idx]
                    ctrl.skip_num += int((~keep).sum().item())
                    ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)
                elif ctrl.mode == "hot_cold_skip":
                    keep = ctrl.hot_mask[l_idx, e_idx].unsqueeze(0) | (g_act.abs() >= ctrl.taus[l_idx])
                    ctrl.skip_num += int((~keep).sum().item())
                    ctrl.skip_den += int(keep.numel())
                    z = z * keep.to(z.dtype)

                out_e = F.linear(z, wd) * routing_weights[token_idx, top_k_pos, None]
                final_hs.index_add_(0, token_idx, out_e.to(final_hs.dtype))

            if ctrl.mode == "cal" and g_buf:
                gate_samples[l_idx].append(torch.cat(g_buf))
            return final_hs.reshape(B, S, H), router_logits

        return _mlp_fwd

    # Verify exact numerical equivalence of our instrumented MLP forward vs original HF Qwen3Moe MLP!
    with torch.no_grad():
        test_in = torch.randn((1, 4, d_model), device="cuda", dtype=torch.bfloat16)
        orig_out = layers[0].mlp(test_in)
        mlp_returns_tuple = isinstance(orig_out, tuple)
        orig_hs = orig_out[0] if mlp_returns_tuple else orig_out
        custom_hs = make_mlp_fwd(0)(layers[0].mlp, test_in)[0]
        mlp_cos = float(F.cosine_similarity(orig_hs.float().flatten().unsqueeze(0), custom_hs.float().flatten().unsqueeze(0)).item())
    print(f"Qwen3Moe MLP returns tuple={mlp_returns_tuple}, instrumented parity cos={mlp_cos:.6f}", flush=True)
    assert mlp_cos > 0.9999, f"Instrumented Qwen3Moe MLP mismatch: cos={mlp_cos}"

    for l in range(num_layers):
        fn = make_mlp_fwd(l)
        if not mlp_returns_tuple:
            def _wrap(self_mlp, hs, _fn=fn):
                return _fn(self_mlp, hs)[0]
            layers[l].mlp.forward = types.MethodType(_wrap, layers[l].mlp)
        else:
            layers[l].mlp.forward = types.MethodType(fn, layers[l].mlp)

    @torch.no_grad()
    def eval_57k(mode="normal", hm=None, taus=None):
        ctrl.mode, ctrl.hot_mask, ctrl.taus = mode, hm, taus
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
    def gen_3(mode="normal", hm=None, taus=None):
        ctrl.mode, ctrl.hot_mask, ctrl.taus = mode, hm, taus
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

    # 5. BF16 Profiling + Ground Truth PPL
    ctrl.mode = "cal"
    with torch.no_grad():
        for i in range(0, len(cal_chunks), 4):
            _ = model(input_ids=torch.cat(cal_chunks[i:i + 4], dim=0).cuda(), use_cache=False)
    ctrl.mode = "normal"

    # Compute Static Hot-Cold Power Law stats on Qwen3-30B-A3B!
    e_sorted, _ = torch.sort(neuron_energy, dim=-1, descending=True)
    e_sum = e_sorted.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    e_cum = e_sorted.cumsum(dim=-1) / e_sum
    k30 = int(round(0.30 * d_ff))
    k50 = int(round(0.50 * d_ff))
    top30_share = round(100.0 * float(e_cum[..., k30 - 1].mean().item()), 2)
    top50_share = round(100.0 * float(e_cum[..., k50 - 1].mean().item()), 2)
    l0_top30    = round(100.0 * float(e_cum[0, :, k30 - 1].mean().item()), 2)
    print(f"Qwen3-30B-A3B Power Law: Top 30% neurons hold {top30_share}% energy (L0={l0_top30}%), Top 50% hold {top50_share}%!", flush=True)

    taus_22 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.22).item()) for l in range(num_layers)]
    taus_35 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.35).item()) for l in range(num_layers)]
    taus_45 = [float(torch.quantile(torch.cat(gate_samples[l]).float(), 0.45).item()) for l in range(num_layers)]

    n_hot = int(round(0.3125 * d_ff))  # 240/768 = exact 31.25% Hot!
    hot_mask = torch.zeros((num_layers, num_experts, d_ff), dtype=torch.bool, device="cuda")
    for l in range(num_layers):
        top_idx = torch.topk(neuron_energy[l].cuda(), k=n_hot, dim=-1).indices
        hot_mask[l].scatter_(1, top_idx, True)

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "model": "Qwen/Qwen3-30B-A3B (48L x 128E, top-8, d_model=2048, d_ff=768)",
        "power_law": {"top30_pct_energy": top30_share, "top50_pct_energy": top50_share, "layer0_top30_pct": l0_top30},
        "variants": [],
    }
    os.makedirs("/vol/results", exist_ok=True)
    ckpt_path = "/vol/results/qwen3_30b_exp24_generalization.json"

    def save_ckpt():
        with open(ckpt_path, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        vol.commit()

    # [1/7] BF16 Ground Truth
    ppl_bf16, _ = eval_57k("normal")
    results["variants"].append({"id": "BF16_GroundTruth", "stored_bpw": 16.0, "eff_bpw": 16.0, "ppl_57k": ppl_bf16})
    print(f"  [1/7 BF16] PPL={ppl_bf16}", flush=True)
    save_ckpt()

    # Helper to compute exact average MoE bpw of a GGUF
    def avg_moe_bpw(reader):
        vals = []
        for l in range(num_layers):
            for suf in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
                vals.append(reader.tensor_bpw(f"blk.{l}.{suf}"))
        return round(float(np.mean(vals)), 3)

    bpw_q4  = avg_moe_bpw(gguf_q4)
    bpw_q2k = avg_moe_bpw(gguf_q2k)
    bpw_iq2 = avg_moe_bpw(gguf_iq2)
    print(f"Exact MoE bpw: Q4_K_S={bpw_q4}, Q2_K={bpw_q2k}, UD-IQ2_XXS={bpw_iq2}", flush=True)

    # [2/7] Official Dense Q4_K_S
    for l in range(num_layers):
        set_layer_moe(
            l,
            gguf_q4.dequant_3d(f"blk.{l}.ffn_gate_exps.weight"),
            gguf_q4.dequant_3d(f"blk.{l}.ffn_up_exps.weight"),
            gguf_q4.dequant_3d(f"blk.{l}.ffn_down_exps.weight"),
        )
    ppl_q4, _ = eval_57k("normal")
    results["variants"].append({"id": "Official_Q4_K_S", "stored_bpw": bpw_q4, "eff_bpw": bpw_q4, "ppl_57k": ppl_q4})
    print(f"  [2/7 Q4_K_S ({bpw_q4}b)] PPL={ppl_q4}", flush=True)
    save_ckpt()

    # [3/7] Official Dense Q2_K (Size-Matched Baseline ~2.8 bpw!)
    for l in range(num_layers):
        set_layer_moe(
            l,
            gguf_q2k.dequant_3d(f"blk.{l}.ffn_gate_exps.weight"),
            gguf_q2k.dequant_3d(f"blk.{l}.ffn_up_exps.weight"),
            gguf_q2k.dequant_3d(f"blk.{l}.ffn_down_exps.weight"),
        )
    ppl_q2k, _ = eval_57k("normal")
    results["variants"].append({"id": "Official_Q2_K", "stored_bpw": bpw_q2k, "eff_bpw": bpw_q2k, "ppl_57k": ppl_q2k})
    print(f"  [3/7 Q2_K ({bpw_q2k}b)] PPL={ppl_q2k}", flush=True)
    save_ckpt()

    # [4/7] Official Dense UD-IQ2_XXS (also score T2 sensitivity ||Q4 - IQ2||^2 * energy!)
    t2_scores = []
    for l in range(num_layers):
        ig = gguf_iq2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        iu = gguf_iq2.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        idn = gguf_iq2.dequant_3d(f"blk.{l}.ffn_down_exps.weight")
        qg = gguf_q4.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        qu = gguf_q4.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        t2_scores.append((float((qg - ig).pow(2).mean().item()) * float(layer_gate_e[l]), l, "gate"))
        t2_scores.append((float((qu - iu).pow(2).mean().item()) * float(layer_up_e[l]),   l, "up"))
        set_layer_moe(l, ig, iu, idn)
    ppl_iq2, _ = eval_57k("normal")
    gens_iq2 = gen_3("normal")
    results["variants"].append({"id": "Official_UD_IQ2_XXS", "stored_bpw": bpw_iq2, "eff_bpw": bpw_iq2, "ppl_57k": ppl_iq2, "generations": gens_iq2})
    print(f"  [4/7 UD-IQ2_XXS ({bpw_iq2}b)] PPL={ppl_iq2}", flush=True)
    save_ckpt()

    # [5/7] Zero-Requantize Intra-Expert Row-Splice A3 (31.25% Hot Q4_K_S + 68.75% Cold UD-IQ2_XXS)
    a3_bpw_list = []
    for l in range(num_layers):
        qg = gguf_q4.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        qu = gguf_q4.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        ig = gguf_iq2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        iu = gguf_iq2.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        idn = gguf_iq2.dequant_3d(f"blk.{l}.ffn_down_exps.weight")
        hm_cpu = hot_mask[l].cpu().unsqueeze(-1)  # [E, d_ff, 1]
        sg = torch.where(hm_cpu, qg, ig)
        su = torch.where(hm_cpu, qu, iu)
        set_layer_moe(l, sg, su, idn)
        bg = 0.3125 * gguf_q4.tensor_bpw(f"blk.{l}.ffn_gate_exps.weight") + 0.6875 * gguf_iq2.tensor_bpw(f"blk.{l}.ffn_gate_exps.weight")
        bu = 0.3125 * gguf_q4.tensor_bpw(f"blk.{l}.ffn_up_exps.weight")   + 0.6875 * gguf_iq2.tensor_bpw(f"blk.{l}.ffn_up_exps.weight")
        bd = gguf_iq2.tensor_bpw(f"blk.{l}.ffn_down_exps.weight")
        a3_bpw_list.append((bg + bu + bd) / 3.0)
    a3_stored = round(float(np.mean(a3_bpw_list)), 3)
    ppl_a3_0, _ = eval_57k("normal")
    ppl_a3_skip, sp_a3 = eval_57k("hot_cold_skip", hot_mask, taus_45)
    gens_a3 = gen_3("hot_cold_skip", hot_mask, taus_45)
    a3_eff = round(a3_stored - (sp_a3 / 100.0) * bpw_iq2 / 3.0, 3)
    results["variants"].append({
        "id": "SubMoE_A3_RowSplice",
        "stored_bpw": a3_stored,
        "eff_bpw": a3_eff,
        "actual_skip_pct": sp_a3,
        "ppl_0skip": ppl_a3_0,
        "ppl_57k": ppl_a3_skip,
        "generations": gens_a3,
    })
    print(f"  [5/7 A3 Row-Splice ({a3_stored}b / {a3_eff}b @ {sp_a3}% skip)] 0%={ppl_a3_0} | skip={ppl_a3_skip}", flush=True)
    save_ckpt()

    # [6/7] Zero-Requantize Whole-Tensor T2 + T_SKIP (30/96 = 31.25% sensitivity-selected Q4_K_S tensors!)
    t2_scores.sort(reverse=True)
    t2_set = {(l, kind) for _, l, kind in t2_scores[:30]}
    t2_bpw_list = []
    for l in range(num_layers):
        wg = gguf_q4.dequant_3d(f"blk.{l}.ffn_gate_exps.weight") if (l, "gate") in t2_set else gguf_iq2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        wu = gguf_q4.dequant_3d(f"blk.{l}.ffn_up_exps.weight")   if (l, "up")   in t2_set else gguf_iq2.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        wd = gguf_iq2.dequant_3d(f"blk.{l}.ffn_down_exps.weight")
        set_layer_moe(l, wg, wu, wd)
        bg = (gguf_q4 if (l, "gate") in t2_set else gguf_iq2).tensor_bpw(f"blk.{l}.ffn_gate_exps.weight")
        bu = (gguf_q4 if (l, "up")   in t2_set else gguf_iq2).tensor_bpw(f"blk.{l}.ffn_up_exps.weight")
        bd = gguf_iq2.tensor_bpw(f"blk.{l}.ffn_down_exps.weight")
        t2_bpw_list.append((bg + bu + bd) / 3.0)
    t2_stored = round(float(np.mean(t2_bpw_list)), 3)
    ppl_t2_0, _ = eval_57k("normal")
    ppl_tskip, sp_tskip = eval_57k("uniform_skip", None, taus_22)
    gens_tskip = gen_3("uniform_skip", None, taus_22)
    results["variants"].append({
        "id": "SubMoE_T2_and_T_SKIP",
        "stored_bpw": t2_stored,
        "actual_skip_pct": sp_tskip,
        "ppl_t2_0skip": ppl_t2_0,
        "ppl_tskip_22": ppl_tskip,
        "generations": gens_tskip,
    })
    print(f"  [6/7 T2 ({t2_stored}b) / T_SKIP ({sp_tskip}%)] T2={ppl_t2_0} | T_SKIP={ppl_tskip}", flush=True)
    save_ckpt()

    # [7/7] Training-Free Column-Major W_down Dual-Skip: 2-bit NF2-ALS vs 3-bit NF3-ALS!
    nf2_levels = torch.tensor([-1.0, -0.333333, 0.333333, 1.0], device="cuda", dtype=torch.float32)
    nf2_mids   = (0.5 * (nf2_levels[:-1] + nf2_levels[1:])).contiguous()
    nf3_levels = torch.tensor([-1.0, -0.618489, -0.351807, -0.115723, 0.115723, 0.351807, 0.618489, 1.0], device="cuda", dtype=torch.float32)
    nf3_mids   = (0.5 * (nf3_levels[:-1] + nf3_levels[1:])).contiguous()

    @torch.no_grad()
    def quant_col_major(w_bf16_e_dm_df, levels, mids):
        w_col = w_bf16_e_dm_df.to(device="cuda", dtype=torch.float32).transpose(1, 2).contiguous()  # [E, d_ff, d_model]
        E, df, dm = w_col.shape
        wg = w_col.view(E, df, dm // 32, 32)
        s = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        for _ in range(2):
            codes = torch.bucketize(wg / s, mids)
            q = levels[codes]
            s = (wg * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-7)
        codes = torch.bucketize(wg / s, mids)
        q_col = (levels[codes] * s).view(E, df, dm).transpose(1, 2).contiguous()  # back to [E, d_model, d_ff]
        return q_col

    # First test 2-bit NF2-ALS Col-Major W_down on UD-IQ2_XXS Gate/Up
    for l in range(num_layers):
        ig = gguf_iq2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        iu = gguf_iq2.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        wd_nf2 = quant_col_major(bf16_dn[l], nf2_levels, nf2_mids)
        set_layer_moe(l, ig, iu, wd_nf2)
    ppl_nf2_0, _ = eval_57k("normal")
    gens_nf2 = gen_3("normal")
    results["variants"].append({
        "id": "V3_ColWdown_2bit_NF2_Control",
        "stored_bpw": round((2 * bpw_iq2 + 2.50) / 3.0, 3),
        "ppl_57k": ppl_nf2_0,
        "generations": gens_nf2,
    })
    print(f"  [7a/7 2-bit NF2 Col-Major W_down Control] PPL={ppl_nf2_0}", flush=True)
    save_ckpt()

    # Now test 3-bit NF3-ALS Col-Major W_down (3.50 bpw, 0 training!) on UD-IQ2_XXS Gate/Up @ 0%, 22%, 35% Dual-Skip!
    t_q3 = time.time()
    for l in range(num_layers):
        ig = gguf_iq2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        iu = gguf_iq2.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        wd_nf3 = quant_col_major(bf16_dn[l], nf3_levels, nf3_mids)
        set_layer_moe(l, ig, iu, wd_nf3)
    q3_sec = round(time.time() - t_q3, 2)
    ppl_nf3_0, _ = eval_57k("normal")
    ppl_nf3_22, sp_nf3_22 = eval_57k("uniform_skip", None, taus_22)
    ppl_nf3_35, sp_nf3_35 = eval_57k("uniform_skip", None, taus_35)
    gens_nf3_22 = gen_3("uniform_skip", None, taus_22)
    gens_nf3_35 = gen_3("uniform_skip", None, taus_35)
    nf3_stored = round((2 * bpw_iq2 + 3.50) / 3.0, 3)
    nf3_eff_22 = round((bpw_iq2 + (1.0 - sp_nf3_22 / 100.0) * (bpw_iq2 + 3.50)) / 3.0, 3)
    nf3_eff_35 = round((bpw_iq2 + (1.0 - sp_nf3_35 / 100.0) * (bpw_iq2 + 3.50)) / 3.0, 3)
    results["variants"].append({
        "id": "V3_ColWdown_3bit_NF3_DualSkip",
        "quant_sec": q3_sec,
        "stored_bpw": nf3_stored,
        "ppl_0skip": ppl_nf3_0,
        "dual_skip_22": {"actual_skip_pct": sp_nf3_22, "eff_bpw": nf3_eff_22, "ppl_57k": ppl_nf3_22, "generations": gens_nf3_22},
        "dual_skip_35": {"actual_skip_pct": sp_nf3_35, "eff_bpw": nf3_eff_35, "ppl_57k": ppl_nf3_35, "generations": gens_nf3_35},
    })
    print(f"  [7b/7 3-bit NF3 Col-Major on UD-IQ2_XXS ({nf3_stored}b, {q3_sec}s)] 0%={ppl_nf3_0} | 22%({nf3_eff_22}b)={ppl_nf3_22} | 35%({nf3_eff_35}b)={ppl_nf3_35}", flush=True)
    save_ckpt()

    # [7c/7] V3-3B-T2 on Qwen3-30B-A3B (T2 Gate/Up + 3-bit NF3-ALS Col-Major W_down @ 0%, 22%, 35% Dual-Skip!)
    t2_g_bpws, t2_u_bpws = [], []
    for l in range(num_layers):
        wg = gguf_q4.dequant_3d(f"blk.{l}.ffn_gate_exps.weight") if (l, "gate") in t2_set else gguf_iq2.dequant_3d(f"blk.{l}.ffn_gate_exps.weight")
        wu = gguf_q4.dequant_3d(f"blk.{l}.ffn_up_exps.weight")   if (l, "up")   in t2_set else gguf_iq2.dequant_3d(f"blk.{l}.ffn_up_exps.weight")
        wd_nf3 = quant_col_major(bf16_dn[l], nf3_levels, nf3_mids)
        set_layer_moe(l, wg, wu, wd_nf3)
        t2_g_bpws.append((gguf_q4 if (l, "gate") in t2_set else gguf_iq2).tensor_bpw(f"blk.{l}.ffn_gate_exps.weight"))
        t2_u_bpws.append((gguf_q4 if (l, "up")   in t2_set else gguf_iq2).tensor_bpw(f"blk.{l}.ffn_up_exps.weight"))
    g_t2_b, u_t2_b = float(np.mean(t2_g_bpws)), float(np.mean(t2_u_bpws))
    v3t2_stored = round((g_t2_b + u_t2_b + 3.50) / 3.0, 3)
    ppl_v3t2_0, _ = eval_57k("normal")
    ppl_v3t2_22, sp_v3t2_22 = eval_57k("uniform_skip", None, taus_22)
    ppl_v3t2_35, sp_v3t2_35 = eval_57k("uniform_skip", None, taus_35)
    gens_v3t2_22 = gen_3("uniform_skip", None, taus_22)
    gens_v3t2_35 = gen_3("uniform_skip", None, taus_35)
    v3t2_eff_22 = round((g_t2_b + (1.0 - sp_v3t2_22 / 100.0) * (u_t2_b + 3.50)) / 3.0, 3)
    v3t2_eff_35 = round((g_t2_b + (1.0 - sp_v3t2_35 / 100.0) * (u_t2_b + 3.50)) / 3.0, 3)
    results["variants"].append({
        "id": "V3_3B_T2_NF3_DualSkip",
        "stored_bpw": v3t2_stored,
        "ppl_0skip": ppl_v3t2_0,
        "dual_skip_22": {"actual_skip_pct": sp_v3t2_22, "eff_bpw": v3t2_eff_22, "ppl_57k": ppl_v3t2_22, "generations": gens_v3t2_22},
        "dual_skip_35": {"actual_skip_pct": sp_v3t2_35, "eff_bpw": v3t2_eff_35, "ppl_57k": ppl_v3t2_35, "generations": gens_v3t2_35},
    })
    print(f"  [7c/7 V3-3B-T2 NF3 ({v3t2_stored}b)] 0%={ppl_v3t2_0} | 22%({v3t2_eff_22}b)={ppl_v3t2_22} | 35%({v3t2_eff_35}b)={ppl_v3t2_35}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    save_ckpt()
    print(f"=== EXP 24 COMPLETE in {results['elapsed_sec']}s ===", flush=True)
    return results


@app.local_entrypoint()
def main():
    res = run_exp24.remote()
    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "qwen3_30b_exp24_generalization.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}", flush=True)
