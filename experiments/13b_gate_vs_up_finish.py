"""Fast 9-min completion of Exp 13 Part B: S_UP (Up-Skip @ 32%) & S_BOTH (Oracle PPL) on mlkklm2267 H200."""

import json
import math
import os
import time
import modal

app = modal.App("submoe-exp13b-up-skip")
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


@app.function(image=image, gpu="H200", memory=196608, timeout=1800, volumes={"/vol": vol})
def run_exp13b():
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/vol/hf_cache/hub"
    import ctypes, mmap, struct, types
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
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
            ("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64),
            ("blck_size_interleave", ctypes.c_int64), ("type_size", ctypes.c_size_t),
            ("is_quantized", ctypes.c_bool),
            ("to_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)),
            ("from_float_ref", ctypes.c_void_p),
        ]
    libggml.ggml_get_type_traits.restype = ctypes.POINTER(GgmlTypeTraits)

    class FastGGUFReader:
        SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        def __init__(self, path):
            self.f = open(path, "rb"); self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ); self.tensors = {}; self._parse()
        def _u32(self, p): return struct.unpack_from("<I", self.mm, p)[0], p + 4
        def _u64(self, p): return struct.unpack_from("<Q", self.mm, p)[0], p + 8
        def _str(self, p): n, p = self._u64(p); return self.mm[p:p+n].decode("utf-8", errors="replace"), p + n
        def _skip(self, p, vt):
            if vt == 8: _, p = self._str(p); return p
            if vt == 9:
                et, p = self._u32(p); cnt, p = self._u64(p)
                if et == 8:
                    for _ in range(cnt): _, p = self._str(p)
                else: p += cnt * self.SCALAR_SIZES[et]
                return p
            return p + self.SCALAR_SIZES[vt]
        def _parse(self):
            p = 4; _, p = self._u32(p); nt, p = self._u64(p); nkv, p = self._u64(p); align = 32
            for _ in range(nkv):
                k, p = self._str(p); vt, p = self._u32(p)
                if k == "general.alignment" and vt == 4: align, p = self._u32(p)
                else: p = self._skip(p, vt)
            for _ in range(nt):
                name, p = self._str(p); nd, p = self._u32(p); dims = []
                for _ in range(nd): d, p = self._u64(p); dims.append(d)
                tt, p = self._u32(p); off, p = self._u64(p); self.tensors[name] = (dims, tt, off)
            self.data_off = ((p + align - 1) // align) * align
        def dequantize_tensor(self, name):
            dims, tt, off = self.tensors[name]; n_elem = int(np.prod(dims))
            bs, ts = int(libggml.ggml_blck_size(tt)), int(libggml.ggml_type_size(tt))
            nb = (n_elem // bs) * ts; raw = memoryview(self.mm)[self.data_off+off:self.data_off+off+nb]
            out_np = np.empty(n_elem, dtype=np.float32); tr = libggml.ggml_get_type_traits(tt).contents
            src = (ctypes.c_char * nb).from_buffer_copy(raw)
            tr.to_float(ctypes.cast(src, ctypes.c_void_p), out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_elem)
            return torch.from_numpy(out_np.reshape(tuple(reversed(dims)))).to(torch.bfloat16)

    hr = FastGGUFReader(hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", cache_dir="/vol/gguf_cache"))
    cr = FastGGUFReader(hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", cache_dir="/vol/gguf_cache"))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id = tokenizer.eos_token_id
    model = Qwen4MoeForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto", max_memory={0: "136GiB", "cpu": "160GiB"})
    model.eval()
    layers, num_layers, num_experts, d_ff = model.model.layers, len(model.model.layers), model.config.num_experts, model.config.moe_intermediate_size

    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cal_ids = tokenizer.encode("\n\n".join([x for x in wt_val["text"] if len(x.strip()) > 30]), add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i:i+512]], dtype=torch.long) for i in range(0, 8*512, 512)]
    en_ids = tokenizer.encode("\n\n".join([x for x in wt_test["text"] if len(x.strip()) > 30]), add_special_tokens=False)[:24576]
    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    code_ids = tokenizer.encode("\n\n".join([r["output"] for r in py_ds.select(range(400)) if r.get("output") and len(r["output"]) > 120]), add_special_tokens=False)[:16384]
    th_stream = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    th_texts, th_chars = [], 0
    for art in th_stream:
        tx = art.get("text", "").strip()
        if len(tx) > 300:
            th_texts.append(tx); th_chars += len(tx)
            if th_chars >= 110000: break
    thai_ids = tokenizer.encode("\n\n".join(th_texts), add_special_tokens=False)[:16384]

    class Ctrl:
        mode = "normal"; energy = torch.zeros(num_layers, num_experts, d_ff)
        up_s = [[] for _ in range(num_layers)]; z_s = [[] for _ in range(num_layers)]
        taus = None; hm = None; sn = 0; sd = 0
    ctrl = Ctrl()

    def make_fwd(l):
        def fwd(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            with torch.no_grad():
                em = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
                eh = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
            ub, zb = [], []
            for et in eh:
                ei = int(et[0].item())
                if ei == self.num_experts: continue
                tkp, ti = torch.where(em[ei])
                g, u = F.linear(hidden_states[ti], self.gate_up_proj[ei]).chunk(2, dim=-1)
                ga = self.act_fn(g); z = ga * u
                if ctrl.mode == "calibrate":
                    ctrl.energy[l, ei] += z.detach().float().pow(2).sum(dim=0).cpu()
                    if len(ub) < 64:
                        ub.append(u.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                        zb.append(z.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode in ("up_skip", "oracle_skip"):
                    sig = u.abs() if ctrl.mode == "up_skip" else z.abs()
                    keep = ctrl.hm[l, ei].unsqueeze(0) | (sig >= ctrl.taus[l])
                    ctrl.sn += int((~keep).sum().item()); ctrl.sd += int(keep.numel())
                    z = z * keep.to(z.dtype)
                oe = F.linear(z, self.down_proj[ei]) * top_k_weights[ti, tkp, None]
                out.index_add_(0, ti, oe.to(out.dtype))
            if ctrl.mode == "calibrate" and ub:
                ctrl.up_s[l].append(torch.cat(ub)); ctrl.z_s[l].append(torch.cat(zb))
            return out
        return fwd

    for l, layer in enumerate(layers):
        layer.mlp.experts.forward = types.MethodType(make_fwd(l), layer.mlp.experts)

    ctrl.mode = "calibrate"
    with torch.no_grad():
        for ch in cal_chunks: _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    taus_up = [float(torch.quantile(torch.cat(ctrl.up_s[l]).float(), 0.45).item()) for l in range(num_layers)]
    taus_z  = [float(torch.quantile(torch.cat(ctrl.z_s[l]).float(), 0.45).item()) for l in range(num_layers)]
    m31 = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.bool)
    m31.scatter_(2, torch.topk(ctrl.energy, k=160, dim=-1).indices, True)

    def load_row(l):
        gh, uh = hr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), hr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
        gc, uc = cr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), cr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
        dc = cr.dequantize_tensor(f"blk.{l}.ffn_down_exps.weight")
        m = m31[l].unsqueeze(-1)
        return l, torch.cat([torch.where(m, gh, gc), torch.where(m, uh, uc)], dim=1), dc
    with ThreadPoolExecutor(max_workers=12) as pool:
        for l, gu, dn in pool.map(load_row, range(num_layers)):
            layers[l].mlp.experts.gate_up_proj.data.copy_(gu.to(layers[l].mlp.experts.gate_up_proj.device))
            layers[l].mlp.experts.down_proj.data.copy_(dn.to(layers[l].mlp.experts.down_proj.device))

    @torch.no_grad()
    def eval_ppl(ids):
        chunks = [ids[i:i+512] for i in range(0, len(ids)-511, 512)]
        nll, tok = 0.0, 0
        for i in range(0, len(chunks), 8):
            b = torch.tensor(chunks[i:i+8], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=b, use_cache=False).logits
            nll += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), b[:, 1:].reshape(-1), reduction="sum").item())
            tok += int(b.shape[0] * (b.shape[1] - 1))
        return round(math.exp(nll / max(tok, 1)), 3)

    ctrl.hm = m31.to("cuda:0")
    # 1) S_UP (57K PPL + full 1,885Q lm-eval)
    ctrl.mode = "up_skip"; ctrl.taus = taus_up; ctrl.sn = 0; ctrl.sd = 0
    en_up = eval_ppl(en_ids); sp_up = round(100.0 * ctrl.sn / max(ctrl.sd, 1), 2)
    py_up = eval_ppl(code_ids); th_up = eval_ppl(thai_ids)
    torch.cuda.empty_cache()

    h_s = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=32)
    h_m = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=16)
    h_l = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8)
    r_s = lm_eval.simple_evaluate(model=h_s, tasks=["arc_challenge", "winogrande"], num_fewshot=0, limit=500, batch_size=32, log_samples=True); torch.cuda.empty_cache()
    r_h = lm_eval.simple_evaluate(model=h_m, tasks=["hellaswag"], num_fewshot=0, limit=300, batch_size=16, log_samples=True); torch.cuda.empty_cache()
    r_b = lm_eval.simple_evaluate(model=h_l, tasks=["boolq"], num_fewshot=0, limit=300, batch_size=8, log_samples=True); torch.cuda.empty_cache()
    r_m = lm_eval.simple_evaluate(model=h_m, tasks=["mmlu"], num_fewshot=0, limit=5, batch_size=16, log_samples=True); torch.cuda.empty_cache()

    def gm(d, t, ks):
        for k in ks:
            if k in d["results"][t]: return round(float(d["results"][t][k]) * 100.0, 2)
    arc, wino, hella, boolq, mmlu = gm(r_s, "arc_challenge", ["acc_norm,none"]), gm(r_s, "winogrande", ["acc,none"]), gm(r_h, "hellaswag", ["acc_norm,none"]), gm(r_b, "boolq", ["acc,none"]), gm(r_m, "mmlu", ["acc,none"])
    bmap = {}
    for rd, mp in [(r_s, {"arc_challenge": "acc_norm", "winogrande": "acc"}), (r_h, {"hellaswag": "acc_norm"}), (r_b, {"boolq": "acc"}), (r_m, {})]:
        for tn, sl in rd.get("samples", {}).items():
            pf = mp.get(tn, "acc")
            for s in sl: bmap[f"{tn}::{s['doc_id']}"] = int(round(float(s.get(pf, s.get("acc", 0.0)))))
    macro_up = round((arc + wino + hella + mmlu + boolq) / 5.0, 2)
    micro_up = round(100.0 * sum(bmap.values()) / max(len(bmap), 1), 2)
    s_up_rec = {
        "id": "S_UP", "name": "Row-Splice + Hot-Prot Up-Skip (SGA crit.)", "stored_bpw": 2.88, "eff_bpw": 2.63,
        "actual_sparsity_pct": sp_up, "ppl_57k": {"en_24k": en_up, "python_16k": py_up, "thai_wiki_16k": th_up},
        "lmeval": {"arc_challenge_500": arc, "winogrande_500": wino, "hellaswag_300": hella, "mmlu_57subj_285": mmlu, "boolq_300": boolq, "macro_avg_5bench": macro_up, "micro_acc_1885": micro_up},
    }
    print(f"  [S_UP  ] Sp={sp_up:5.1f}% | EN={en_up:6.3f} Py={py_up:5.3f} Th={th_up:6.3f} | ARC={arc} Wino={wino} Hella={hella} MMLU={mmlu} BoolQ={boolq} | Macro={macro_up}% Micro={micro_up}%", flush=True)

    # 2) S_BOTH Oracle (PPL-only, ~15s)
    ctrl.mode = "oracle_skip"; ctrl.taus = taus_z; ctrl.sn = 0; ctrl.sd = 0
    en_o = eval_ppl(en_ids); sp_o = round(100.0 * ctrl.sn / max(ctrl.sd, 1), 2)
    py_o = eval_ppl(code_ids); th_o = eval_ppl(thai_ids)
    s_both_rec = {
        "id": "S_BOTH", "name": "Row-Splice + Oracle |SiLU(g)*u| (Upper)", "stored_bpw": 2.88, "eff_bpw": 2.88,
        "actual_sparsity_pct": sp_o, "ppl_57k": {"en_24k": en_o, "python_16k": py_o, "thai_wiki_16k": th_o}, "lmeval": None,
    }
    print(f"  [S_BOTH] Sp={sp_o:5.1f}% | EN={en_o:6.3f} Py={py_o:5.3f} Th={th_o:6.3f} | (Oracle upper bound)", flush=True)

    # Merge into existing /vol/results/qwen4_exp13_novelty.json
    with open("/vol/results/qwen4_exp13_novelty.json") as f:
        prev = json.load(f)
    prev["results"] = [r for r in prev["results"] if r["id"] not in ("S_UP", "S_BOTH")] + [s_up_rec, s_both_rec]
    with open("/vol/results/qwen4_exp13_novelty.json", "w") as f:
        json.dump(prev, f, indent=2)
    vol.commit()
    print(f"DONE Exp 13b in {time.time()-t_start:.1f}s!", flush=True)
    return prev


@app.local_entrypoint()
def main():
    res = run_exp13b.remote()
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_exp13_novelty.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("Merged and saved results/qwen4_exp13_novelty.json")
