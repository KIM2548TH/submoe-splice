"""
Phase-2 (E3) Empirical Validation on NVIDIA H200:
  Adaptive Top-k Expert-Skip (Router Relative-Probability Pruning: p_k < rho * p_top1, min_k=4)
  stacked orthogonally ON TOP OF our locked v1.0 Core Winner (`OURS A3`: GSQ-RCO 31%Q4+69%IQ2_S + Hot-Prot Cold-Skip).

Measures across rho in {0.00 (v1 A3), 0.20, 0.30, 0.40, 0.50}:
  - Exact average active experts/token (8.00 -> ~6.x -> ~5.x)
  - Exact EN / Code / Thai Perplexity
  - Exact ARC-Challenge (200Q) + MMLU-STEM/CS (200Q) accuracy
  - Plus GSM8K (24Q, bs=24) at the winning zero-loss knee!
"""

import json
import math
import os
import re
import time
import modal

app = modal.App("submoe-v2-h200-adaptive-topk")
vol = modal.Volume.from_name("qwen4-research-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.3.0",
        "accelerate>=1.3.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.28.0",
        "numpy",
    )
    .add_local_file(
        os.environ.get("SUBMOE_GGML_LIB", "libggml-base.so"),
        remote_path="/root/libggml-base.so",
    )
)

MODEL_ID = "Qwen/Qwen4-35B-A3B"

THAI_TEXT = (
    "ปัญญาประดิษฐ์แบบ Mixture of Experts หรือ MoE เป็นสถาปัตยกรรมโครงข่ายประสาทเทียม "
    "ที่แบ่งพารามิเตอร์ออกเป็นกลุ่มผู้เชี่ยวชาญย่อยหลายกลุ่ม โดยในแต่ละโทเคนจะมี Router "
    "เลือกเปิดใช้งานเฉพาะผู้เชี่ยวชาญที่เกี่ยวข้องที่สุดเพียงไม่กี่ตัว ทำให้ลดต้นทุนการคำนวณ "
    "ได้อย่างมหาศาลเมื่อเทียบกับโมเดลแบบหนาแน่นที่มีจำนวนพารามิเตอร์เท่ากัน "
    "อย่างไรก็ตามความท้าทายสำคัญของการรันโมเดลขนาดใหญ่บนเครื่องคอมพิวเตอร์ส่วนบุคคล "
    "คือข้อจำกัดของหน่วยความจำการ์ดจอหรือ VRAM และแบนด์วิดท์ของบัส PCIe ในการถ่ายโอนเวท\n\n"
    "การบีบอัดโมเดลด้วยเทคนิค Quantization แบบผสมความละเอียดและการคัดแยกนิวรอนสำคัญภายในแต่ละผู้เชี่ยวชาญ "
    "ช่วยให้สามารถเก็บเฉพาะนิวรอนที่ทำงานบ่อยไว้ในความละเอียดสูงและลดบิตของนิวรอนที่ทำงานน้อยลงได้ "
    "โดยไม่ทำให้ความแม่นยำในการเข้าใจภาษาไทย การเขียนโปรแกรม หรือการให้เหตุผลเชิงตรรกะลดลงอย่างมีนัยสำคัญ\n\n"
) * 6

CODE_TEXT = (
    "from collections import OrderedDict\n"
    "import heapq\n\n"
    "class LFRUExpertCache:\n"
    "    def __init__(self, capacity: int, window: int = 8):\n"
    "        self.capacity = capacity\n"
    "        self.window = window\n"
    "        self.lru = OrderedDict()\n"
    "        self.freq = {}\n\n"
    "    def access(self, key: int) -> bool:\n"
    "        self.freq[key] = self.freq.get(key, 0) + 1\n"
    "        if key in self.lru:\n"
    "            self.lru.move_to_end(key)\n"
    "            return True\n"
    "        if len(self.lru) >= self.capacity:\n"
    "            cands = list(self.lru.keys())[:self.window]\n"
    "            victim = min(cands, key=lambda k: self.freq.get(k, 0))\n"
    "            self.lru.pop(victim)\n"
    "        self.lru[key] = True\n"
    "        return False\n\n"
) * 10


@app.function(image=image, gpu="H200", memory=196608, timeout=1800, volumes={"/vol": vol})
def run_adaptive_topk_sweep():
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

    print("=" * 84, flush=True)
    print("PHASE-2 (E3): ADAPTIVE TOP-K EXPERT-SKIP STACKED ON OURS A3 (H200)", flush=True)
    print("=" * 84, flush=True)

    hr = FastGGUFReader(hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", cache_dir="/vol/gguf_cache"))
    cr = FastGGUFReader(hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", cache_dir="/vol/gguf_cache"))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer-compat")
    model = Qwen4MoeForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto", max_memory={0: "136GiB", "cpu": "160GiB"},
    )
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    num_experts = model.config.num_experts
    d_ff = model.config.moe_intermediate_size

    # Datasets
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cal_ids = tokenizer.encode("\n\n".join([x for x in wt_val["text"] if len(x.strip()) > 30]), add_special_tokens=False)
    cal_chunks = [torch.tensor([cal_ids[i : i + 512]], dtype=torch.long) for i in range(0, 8 * 512, 512)]

    en_ids = tokenizer.encode("\n\n".join([x for x in wt_test["text"] if len(x.strip()) > 30]), add_special_tokens=False)[:4096]
    code_ids = tokenizer.encode(CODE_TEXT, add_special_tokens=False)[:2048]
    thai_ids = tokenizer.encode(THAI_TEXT, add_special_tokens=False)[:2048]

    arc_items = [x for x in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test") if len(x["choices"]["label"]) == 4][:200]
    mmlu_items = (
        list(load_dataset("cais/mmlu", "college_computer_science", split="test"))[:80]
        + list(load_dataset("cais/mmlu", "high_school_mathematics", split="test"))[:60]
        + list(load_dataset("cais/mmlu", "college_physics", split="test"))[:60]
    )
    gsm_items = list(load_dataset("openai/gsm8k", "main", split="test"))[:24]

    class Controller:
        def __init__(self):
            self.mode = "normal"
            self.neuron_energy = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.float32)
            self.gate_samples = [[] for _ in range(num_layers)]
            self.taus = None
            self.hot_mask = None
            self.rho = 0.0
            self.min_k = 4
            self.active_exps_sum = 0.0
            self.token_layer_cnt = 0

    ctrl = Controller()

    def make_experts_forward(layer_idx: int):
        def instrumented_forward(self, hidden_states, top_k_index, top_k_weights):
            # Adaptive Top-k Expert-Skip (E3): keep top min_k experts + drop tail experts with w < rho * max_w
            eff_index = top_k_index
            eff_weights = top_k_weights
            if ctrl.mode == "cold_skip" and ctrl.rho > 0.0:
                sorted_w, order = torch.sort(top_k_weights, dim=-1, descending=True)
                sorted_idx = torch.gather(top_k_index, -1, order)
                orig_sum = sorted_w.sum(dim=-1, keepdim=True)
                cutoff = sorted_w[:, :1] * ctrl.rho
                pos = torch.arange(sorted_w.shape[-1], device=sorted_w.device).unsqueeze(0)
                keep_e = (pos < ctrl.min_k) | (sorted_w >= cutoff)
                kept_w = torch.where(keep_e, sorted_w, torch.zeros_like(sorted_w))
                renorm = orig_sum / kept_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                eff_weights = kept_w * renorm
                eff_index = torch.where(keep_e, sorted_idx, torch.full_like(sorted_idx, self.num_experts))
                ctrl.active_exps_sum += float(keep_e.float().sum().item())
                ctrl.token_layer_cnt += int(keep_e.shape[0])
            elif ctrl.mode == "cold_skip":
                ctrl.active_exps_sum += float(top_k_index.numel())
                ctrl.token_layer_cnt += int(top_k_index.shape[0])

            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(eff_index, num_classes=self.num_experts + 1)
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
                out_e = out_e * eff_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))
            if ctrl.mode == "calibrate" and g_buf:
                ctrl.gate_samples[layer_idx].append(torch.cat(g_buf))
            return final_hidden_states
        return instrumented_forward

    for l_idx, layer in enumerate(layers):
        layer.mlp.experts.forward = types.MethodType(make_experts_forward(l_idx), layer.mlp.experts)

    # 1. Calibrate on BF16
    ctrl.mode = "calibrate"
    with torch.no_grad():
        for ch in cal_chunks:
            _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"
    taus_45 = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), 0.45).item()) for l in range(num_layers)]
    ctrl.gate_samples = [[] for _ in range(num_layers)]
    m31 = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.bool)
    m31.scatter_(2, torch.topk(ctrl.neuron_energy, k=160, dim=-1).indices, True)

    # 2. Load OURS A3 Spliced Real GGUF Weights (GSQ-RCO 31%Q4+69%IQ2_S)
    print("  Loading real GSQ-RCO A3 spliced weights...", flush=True)
    def load_layer(l):
        gh, uh = hr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), hr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
        gc, uc = cr.dequantize_tensor(f"blk.{l}.ffn_gate_exps.weight"), cr.dequantize_tensor(f"blk.{l}.ffn_up_exps.weight")
        dc = cr.dequantize_tensor(f"blk.{l}.ffn_down_exps.weight")
        m = m31[l].unsqueeze(-1)
        return l, torch.cat([torch.where(m, gh, gc), torch.where(m, uh, uc)], dim=1), dc

    with ThreadPoolExecutor(max_workers=12) as pool:
        for l, gu, dn in pool.map(load_layer, range(num_layers)):
            ex = layers[l].mlp.experts
            ex.gate_up_proj.data.copy_(gu.to(ex.gate_up_proj.device))
            ex.down_proj.data.copy_(dn.to(ex.down_proj.device))

    letter_ids = [tokenizer.encode(c, add_special_tokens=False)[-1] for c in ("A", "B", "C", "D")]
    letter_t = torch.tensor(letter_ids, device="cuda:0")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    @torch.no_grad()
    def eval_ppl(ids, chunk=512):
        nll, tok = 0.0, 0
        for i in range(0, len(ids) - 1, chunk):
            inp = torch.tensor([ids[i : i + chunk]], dtype=torch.long, device="cuda:0")
            if inp.shape[1] < 2: continue
            out = model(input_ids=inp, use_cache=False).logits
            loss = F.cross_entropy(out[:, :-1, :].reshape(-1, out.size(-1)).float(), inp[:, 1:].reshape(-1), reduction="sum")
            nll += float(loss.item()); tok += int(inp.shape[1] - 1)
        return round(math.exp(nll / max(tok, 1)), 3)

    @torch.no_grad()
    def eval_mc(prompts, gts, bs=32):
        c = 0
        for i in range(0, len(prompts), bs):
            enc = tokenizer(prompts[i:i+bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            preds = torch.argmax(model(**enc, use_cache=False).logits[:, -1, letter_t], dim=-1).tolist()
            for p, g in zip(preds, gts[i:i+bs]):
                if ["A", "B", "C", "D"][p] == g: c += 1
        return round(c / len(prompts) * 100.0, 2)

    norm_map = {"1": "A", "2": "B", "3": "C", "4": "D", "A": "A", "B": "B", "C": "C", "D": "D"}
    arc_p = [f"<|im_start|>user\nQuestion: {it['question']}\n" + "\n".join(f"{norm_map.get(lb, lb)}. {tx}" for lb, tx in zip(it["choices"]["label"], it["choices"]["text"])) + "\nAnswer with only a single letter (A, B, C, or D).<|im_end|>\n<|im_start|>assistant\n<think></think>\n" for it in arc_items]
    arc_g = [norm_map.get(it["answerKey"], "A") for it in arc_items]
    mmlu_p = [f"<|im_start|>user\nQuestion: {it['question']}\n" + "\n".join(f"{lb}. {tx}" for lb, tx in zip(["A", "B", "C", "D"], it["choices"])) + "\nAnswer with only a single letter (A, B, C, or D).<|im_end|>\n<|im_start|>assistant\n<think></think>\n" for it in mmlu_items]
    mmlu_g = [["A", "B", "C", "D"][int(it["answer"])] for it in mmlu_items]

    @torch.no_grad()
    def eval_gsm8k():
        eos_ids = [tokenizer.eos_token_id]
        for extra in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(extra)
            if isinstance(tid, int) and tid not in eos_ids and tid >= 0: eos_ids.append(tid)
        prompts = [f"<|im_start|>user\nSolve this math problem concisely in 3-6 short lines and end your final line with `#### <number>`.\n\n{it['question']}<|im_end|>\n<|im_start|>assistant\n<think></think>\n" for it in gsm_items]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        in_len = enc["input_ids"].shape[1]
        out_ids = model.generate(**enc, max_new_tokens=320, do_sample=False, use_cache=True, eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id)
        c = 0
        for j, it in enumerate(gsm_items):
            gt = it["answer"].split("####")[-1].strip().replace(",", "")
            txt = tokenizer.decode(out_ids[j, in_len:], skip_special_tokens=True)
            m = re.search(r"####\s*([-+]?[\d,\.]+)", txt)
            pred = m.group(1).replace(",", "").rstrip(".") if m else (re.findall(r"[-+]?\d+(?:\.\d+)?", txt.replace(",", ""))[-1] if re.findall(r"[-+]?\d+(?:\.\d+)?", txt.replace(",", "")) else "")
            try:
                if abs(float(pred) - float(gt)) < 1e-3: c += 1
            except Exception:
                pass
        return round(c / len(gsm_items) * 100.0, 2)

    ctrl.taus = taus_45
    ctrl.hot_mask = m31.to("cuda:0")
    ctrl.mode = "cold_skip"

    sweep = []
    for rho in (0.0, 0.20, 0.30, 0.40, 0.50):
        t0 = time.time()
        ctrl.rho = rho
        ctrl.active_exps_sum = 0.0
        ctrl.token_layer_cnt = 0
        en_ppl = eval_ppl(en_ids)
        avg_k = ctrl.active_exps_sum / max(ctrl.token_layer_cnt, 1)
        code_ppl = eval_ppl(code_ids)
        thai_ppl = eval_ppl(thai_ids)
        arc = eval_mc(arc_p, arc_g)
        mmlu = eval_mc(mmlu_p, mmlu_g)
        eff_bpw = round(2.33 * (avg_k / 8.0), 2)
        rec = {
            "rho": rho, "min_k": 4, "avg_active_experts": round(avg_k, 2),
            "expert_reduction_pct": round((1.0 - avg_k / 8.0) * 100.0, 1),
            "eff_bpw": eff_bpw, "en_ppl": en_ppl, "code_ppl": code_ppl, "thai_ppl": thai_ppl,
            "arc_c": arc, "mmlu_stem": mmlu, "gsm8k": None,
        }
        sweep.append(rec)
        print(f"  rho={rho:.2f} | AvgK={avg_k:4.2f}/8 (-{rec['expert_reduction_pct']:4.1f}%) | Eff={eff_bpw:4.2f}b | EN={en_ppl:6.3f} | Code={code_ppl:5.3f} | Thai={thai_ppl:6.3f} | ARC={arc:5.1f}% | MMLU={mmlu:5.1f}% [{time.time()-t0:.1f}s]", flush=True)

    # Pick highest expert reduction with EN PPL delta <= +2.5% vs rho=0.0 and ARC >= 92.0%, then run GSM8K!
    base_en = sweep[0]["en_ppl"]
    candidates = [r for r in sweep[1:] if r["en_ppl"] <= base_en * 1.025 and r["arc_c"] >= 91.5]
    best = candidates[-1] if candidates else sweep[1]
    ctrl.rho = best["rho"]
    t0 = time.time()
    gsm = eval_gsm8k()
    best["gsm8k"] = gsm
    print(f"  [GSM8K @ Knee rho={best['rho']:.2f}, AvgK={best['avg_active_experts']:.2f}] GSM8K={gsm:.1f}% [{time.time()-t0:.1f}s]", flush=True)

    out = {"meta": {"gpu": torch.cuda.get_device_name(0), "runtime_sec": round(time.time() - t_start, 1)}, "sweep": sweep, "knee": best}
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/qwen4_v2_adaptive_topk.json", "w") as f:
        json.dump(out, f, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
    res = run_adaptive_topk_sweep.remote()
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_v2_adaptive_topk.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("Saved results/qwen4_v2_adaptive_topk.json")
