"""
Comprehensive All-Methods Benchmark for Qwen/Qwen4-35B-A3B on Modal H200:
  - Evaluates ALL quantization + Freq-Sorted Sub-Expert Mixed-Precision + Gate-Threshold Sparsity methods
    across WikiText-2 EN (3072 tok), Python Code (1024 tok), and Thai (1024 tok).
  - Runs an EXACT trace-driven 4GB / 6GB / 8GB VRAM Offloading, Cache & Co-Activation Prefetch Simulator
    using real 40-layer routing traces from Qwen4-35B-A3B.
  - Saves complete JSON results to /vol/results/qwen4_methods_benchmark.json and locally.
"""

import json
import math
import os
import time
import types
from collections import OrderedDict
import modal

app = modal.App("qwen4-35b-a3b-methods-bench")
vol = modal.Volume.from_name("qwen4-research-vol", create_if_missing=True)

# Reuse exact same image spec so Modal hits 100% cached image layers (0s build!)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ca-certificates")
    .pip_install(
        "torch>=2.6.0",
        "accelerate>=1.3.0",
        "safetensors>=0.5.0",
        "huggingface_hub[hf_transfer,hf_xet]>=0.30.0",
        "datasets>=3.0.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "scikit-learn>=1.5.0",
        "einops>=0.8.0",
        "sentencepiece",
        "protobuf",
    )
    .pip_install("git+https://github.com/huggingface/transformers.git")
    .pip_install("tiktoken", "blobfile")
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)

CODE_CORPUS = '''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

@dataclass
class BlockSparseConfig:
    hidden_size: int = 2048
    intermediate_size: int = 512
    num_experts: int = 256
    top_k: int = 8
    block_size: int = 64
    prefetch_layers: int = 1
    vram_cache_blocks: int = 16384

class SubBlockCacheManager:
    """Two-tier VRAM/Pinned-RAM cache manager for grouped MoE sub-blocks."""
    def __init__(self, num_layers: int, num_experts: int, num_blocks: int, capacity: int):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.num_blocks = num_blocks
        self.capacity = capacity
        self.vram_slots: Dict[Tuple[int, int, int], int] = {}
        self.access_counts: Dict[Tuple[int, int, int], int] = {}
        self.lru_clock = 0
        self.last_used: Dict[Tuple[int, int, int], int] = {}
        self.hits = 0
        self.misses = 0

    def lookup_and_prefetch(self, layer_idx: int, expert_ids: List[int], block_ids: List[List[int]]):
        self.lru_clock += 1
        missing = []
        for e_id, b_list in zip(expert_ids, block_ids):
            for b_id in b_list:
                key = (layer_idx, int(e_id), int(b_id))
                self.access_counts[key] = self.access_counts.get(key, 0) + 1
                self.last_used[key] = self.lru_clock
                if key in self.vram_slots:
                    self.hits += 1
                else:
                    self.misses += 1
                    missing.append(key)
        for key in missing:
            if len(self.vram_slots) >= self.capacity:
                victim = min(self.vram_slots.keys(), key=lambda k: (self.access_counts.get(k, 0), self.last_used.get(k, 0)))
                slot = self.vram_slots.pop(victim)
            else:
                slot = len(self.vram_slots)
            self.vram_slots[key] = slot
        return missing

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

def gated_delta_rule_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, decay: torch.Tensor):
    batch, heads, seq_len, dk = q.shape
    dv = v.shape[-1]
    state = torch.zeros(batch, heads, dk, dv, device=q.device, dtype=torch.float32)
    outputs = []
    for t in range(seq_len):
        qt = q[:, :, t].float()
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        bt = beta[:, :, t].float().unsqueeze(-1)
        gt = torch.exp(decay[:, :, t].float()).unsqueeze(-1).unsqueeze(-1)
        state = state * gt
        pred = torch.einsum("bhkd,bhk->bhd", state, kt)
        delta = vt - pred
        state = state + torch.einsum("bhk,bhd->bhkd", kt, bt * delta)
        out_t = torch.einsum("bhkd,bhk->bhd", state, qt)
        outputs.append(out_t.to(q.dtype))
    return torch.stack(outputs, dim=2), state

def compute_roofline_speedup(f_moe: float, sparsity: float, alpha: float = 1.0, overhead: float = 0.08) -> float:
    denom = (1.0 - f_moe) + f_moe * (1.0 - alpha * sparsity) + overhead
    return 1.0 / max(denom, 1e-6)
''' * 4

THAI_CORPUS = """
สถาปัตยกรรมโมเดลภาษาขนาดใหญ่แบบ Mixture-of-Experts หรือ MoE ได้กลายเป็นหัวใจสำคัญของการพัฒนาปัญญาประดิษฐ์ยุคใหม่ เพราะช่วยให้สามารถขยายจำนวนพารามิเตอร์รวมไปถึงหลายหมื่นล้านหรือหลายแสนล้านตัวได้ โดยที่การคำนวณจริงในแต่ละโทเค็นใช้เพียงส่วนน้อยเท่านั้น เช่นในรุ่น Qwen4-35B-A3B ที่มีผู้เชี่ยวชาญย่อยถึง 256 ตัวต่อเลเยอร์ และคัดเลือกเพียง 8 ตัวต่อโทเค็นผ่านตัวกำหนดเส้นทาง (Router) ร่วมกับโครงสร้างแบบผสมระหว่าง Gated DeltaNet และ Full Attention รวมถึงตาราง Engram แบบ Per-Layer Embedding

อย่างไรก็ตาม ปัญหาคอขวดหลักของการรันโมเดล MoE บนการ์ดจอระดับผู้บริโภคที่มีหน่วยความจำ VRAM จำกัดอยู่ที่ 4 ถึง 8 กิกะไบต์ ไม่ใช่พลังการประมวลผลเชิงคณิตศาสตร์ (FLOPs) แต่เป็นแบนด์วิดท์ของหน่วยความจำและบัส PCIe ในช่วงการสร้างคำทีละโทเค็น (Decode Phase) ทุกครั้งที่โมเดลต้องการสร้างคำถัดไป ระบบต้องดึงน้ำหนักของ Expert ที่ถูกเลือกจากหน่วยความจำหลัก (RAM) หรือ SSD เข้ามายัง VRAM ซึ่งหากดึง Expert เข้ามาทั้งก้อนร้อยเปอร์เซ็นต์ แม้ว่านิวรอนภายในฟังก์ชันกระตุ้น SwiGLU จำนวนมากจะมีค่าใกล้ศูนย์ก็ตาม ย่อมทำให้เกิดการสูญเสียแบนด์วิดท์และพื้นที่แคชโดยเปล่าประโยชน์

แนวคิดเรื่อง Intra-Expert Activation Sparsity ร่วมกับการจัดกลุ่มนิวรอนตามความถี่พลังงาน (Frequency-Sorted Sub-Expert Split) จึงมีเป้าหมายเพื่อแก้ปัญหานี้โดยตรงแบบไม่ต้องฝึกฝนน้ำหนักโมเดลใหม่ทั้งหมด โดยเรียงนิวรอนร้อนที่ถือพลังงานส่วนใหญ่ไว้ครึ่งแรกเพื่อคงความแม่นยำระดับ 4-bit และจัดนิวรอนเย็นไว้ครึ่งหลังเพื่อบีบอัดเป็น 1.5–2 bit หรือข้ามการคำนวณด้วย Gate-Threshold เมื่อค่ากระตุ้นต่ำกว่าเกณฑ์ วิธีนี้ช่วยลดปริมาณข้อมูลที่ต้องขนย้ายข้าม PCIe ลงได้อย่างมาก พร้อมรักษาคุณภาพภาษาและความแม่นยำในการเขียนโค้ดให้อยู่ใกล้เคียงโมเดล 4-bit เต็มรูปแบบ

ในด้านเศรษฐศาสตร์และโครงสร้างพื้นฐานทางเทคโนโลยีของประเทศไทย การทำให้โมเดลภาษาขนาดใหญ่ระดับ 35 พันล้านพารามิเตอร์สามารถทำงานได้อย่างรวดเร็วและแม่นยำบนคอมพิวเตอร์ส่วนบุคคลหรือเซิร์ฟเวอร์ระดับองค์กรขนาดกลางโดยไม่ต้องพึ่งพาการ์ดจอศูนย์ข้อมูลราคาหลายล้านบาท จะช่วยปลดล็อกการใช้งานปัญญาประดิษฐ์ในภาคธุรกิจ การศึกษา การแพทย์ และการพัฒนาซอฟต์แวร์ได้อย่างกว้างขวาง โดยเฉพาะในงานที่ต้องการความเป็นส่วนตัวของข้อมูลสูง เช่น เอกสารทางกฎหมาย บันทึกทางการแพทย์ หรือซอร์สโค้ดภายในบริษัทที่ไม่สามารถส่งออกไปประมวลผลบนคลาวด์ภายนอกได้
""" * 6


@app.function(
    image=image,
    gpu="H200",
    cpu=16.0,
    memory=196608,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_all_benchmarks():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    t_start = time.time()
    MODEL_ID = "Qwen/Qwen4-35B-A3B"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

    print("=" * 84, flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
    print("=" * 84, flush=True)

    # 1. Load cached model from /vol/hf_cache
    t0 = time.time()
    print("\n[1/5] Loading cached Qwen/Qwen4-35B-A3B (BF16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer-compat")
    model = Qwen4MoeForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "136GiB", "cpu": "160GiB"},
    )
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    num_experts = model.config.num_experts
    top_k = model.config.num_experts_per_tok
    d_ff = model.config.moe_intermediate_size
    d_model = model.config.hidden_size
    print(f"  Loaded in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # 2. Prepare datasets
    print("\n[2/5] Preparing WikiText-2 (cal + test), Python Code, and Thai corpora...", flush=True)
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_val_text = "\n\n".join([x for x in wt_val["text"] if len(x.strip()) > 30])
    wt_test_text = "\n\n".join([x for x in wt_test["text"] if len(x.strip()) > 30])

    def make_chunks(text: str, seq_len: int, max_chunks: int):
        ids = tokenizer.encode(text, add_special_tokens=False)
        out = []
        for i in range(0, len(ids) - seq_len, seq_len):
            out.append(torch.tensor([ids[i : i + seq_len]], dtype=torch.long))
            if len(out) >= max_chunks:
                break
        return out

    SEQ_LEN = 512
    cal_en = make_chunks(wt_val_text, SEQ_LEN, 8)     # 4096 tok
    cal_code = make_chunks(CODE_CORPUS, SEQ_LEN, 2)   # 1024 tok
    cal_thai = make_chunks(THAI_CORPUS, SEQ_LEN, 2)   # 1024 tok
    test_en = make_chunks(wt_test_text, SEQ_LEN, 6)   # 3072 tok
    test_code = make_chunks(CODE_CORPUS[len(CODE_CORPUS) // 2 :], SEQ_LEN, 2)  # 1024 tok
    test_thai = make_chunks(THAI_CORPUS[len(THAI_CORPUS) // 2 :], SEQ_LEN, 2)  # 1024 tok
    print(
        f"  Cal: EN={len(cal_en)*SEQ_LEN}, Code={len(cal_code)*SEQ_LEN}, Thai={len(cal_thai)*SEQ_LEN} | "
        f"Test: EN={len(test_en)*SEQ_LEN}, Code={len(test_code)*SEQ_LEN}, Thai={len(test_thai)*SEQ_LEN}",
        flush=True,
    )

    # Controller for calibration, routing trace recording, and live Gate-Threshold pruning
    class BenchController:
        def __init__(self):
            self.mode = "normal"  # "normal" | "calibrate" | "trace" | "prune"
            self.neuron_energy = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.float32)
            self.gate_samples = [[] for _ in range(num_layers)]
            self.cold_gate_samples = [[] for _ in range(num_layers)]
            self.hot_k_cal = 160  # 31.25% (~30%)
            self.cal_coact = torch.zeros(num_layers, num_experts, num_experts, dtype=torch.int32)
            self.cal_expert_cnt = torch.zeros(num_layers, num_experts, dtype=torch.int32)
            self.trace_domain = "en"
            self.traces = {d: [[] for _ in range(num_layers)] for d in ("en", "code", "thai")}
            self.prune_cfg = None
            self.actual_pruned = 0
            self.actual_total = 0

    ctrl = BenchController()

    def make_experts_forward(layer_idx: int):
        def instrumented_forward(self, hidden_states, top_k_index, top_k_weights):
            final_hidden_states = torch.zeros_like(hidden_states)

            if ctrl.mode == "calibrate":
                idx_cpu = top_k_index.detach().cpu()
                flat = idx_cpu.reshape(-1)
                ctrl.cal_expert_cnt[layer_idx].scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
                oh = F.one_hot(top_k_index, num_classes=num_experts).float().sum(dim=1)
                ctrl.cal_coact[layer_idx] += (oh.T @ oh).to(torch.int32).cpu()
            elif ctrl.mode == "trace":
                ctrl.traces[ctrl.trace_domain][layer_idx].append(top_k_index.detach().cpu())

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
                    z_sq = (z.detach().float()).pow(2).sum(dim=0).cpu()
                    ctrl.neuron_energy[layer_idx, e_idx] += z_sq
                    if len(g_buf) < 64:
                        g_buf.append(g_act.detach().abs().reshape(-1)[::4].to(torch.float16).cpu())
                elif ctrl.mode == "prune" and ctrl.prune_cfg is not None:
                    pc = ctrl.prune_cfg
                    ptype = pc["type"]
                    if ptype == "gate_threshold":
                        tau = pc["taus"][layer_idx]
                        mask = g_act.abs() >= tau
                        ctrl.actual_pruned += int((~mask).sum().item())
                        ctrl.actual_total += mask.numel()
                        z = z * mask.to(z.dtype)
                    elif ptype == "cold_only_gate_threshold":
                        k_hot = pc["k_hot"]
                        tau = pc["taus"][layer_idx]
                        cold_mask = g_act[:, k_hot:].abs() >= tau
                        ctrl.actual_pruned += int((~cold_mask).sum().item())
                        ctrl.actual_total += g_act.numel()
                        z_cold = z[:, k_hot:] * cold_mask.to(z.dtype)
                        z = torch.cat([z[:, :k_hot], z_cold], dim=-1)

                out_e = F.linear(z, self.down_proj[e_idx])
                out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))

            if ctrl.mode == "calibrate" and g_buf:
                ctrl.gate_samples[layer_idx].append(torch.cat(g_buf))
            return final_hidden_states

        return instrumented_forward

    for l_idx, layer in enumerate(layers):
        layer.mlp.experts.forward = types.MethodType(make_experts_forward(l_idx), layer.mlp.experts)

    @torch.no_grad()
    def eval_all_domains():
        out = {}
        for dname, chunks in (("en", test_en), ("code", test_code), ("thai", test_thai)):
            tot_nll, tot_tok = 0.0, 0
            for ch in chunks:
                inp = ch.to("cuda:0")
                logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
                targets = inp[:, 1:].to(logits.device)
                tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item())
                tot_tok += targets.numel()
            out[dname] = round(math.exp(tot_nll / tot_tok), 4)
        return out

    # 3. Calibration + Baseline + Routing Trace Capture
    print("\n[3/5] Running Calibration (6144 tok) + Baseline BF16 PPL + Real Routing Trace Capture...", flush=True)
    t0 = time.time()
    ctrl.mode = "calibrate"
    with torch.no_grad():
        for chunks in (cal_en, cal_code, cal_thai):
            for ch in chunks:
                _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
    ctrl.mode = "normal"

    # Compute per-layer Freq-Sorted permutations (all 40x256 experts) & gate thresholds
    freq_perms = [torch.argsort(ctrl.neuron_energy[l], dim=1, descending=True) for l in range(num_layers)]
    gate_taus = {}
    for s in (0.30, 0.40, 0.45, 0.50):
        gate_taus[s] = [float(torch.quantile(torch.cat(ctrl.gate_samples[l]).float(), s).item()) for l in range(num_layers)]
    ctrl.gate_samples = [[] for _ in range(num_layers)]
    print(f"  Calibration finished in {time.time() - t0:.1f}s", flush=True)

    # Capture real routing traces on held-out test sets + Baseline BF16 PPL simultaneously!
    t0 = time.time()
    ctrl.mode = "trace"
    baseline_ppls = {}
    with torch.no_grad():
        for dname, chunks in (("en", test_en), ("code", test_code), ("thai", test_thai)):
            ctrl.trace_domain = dname
            tot_nll, tot_tok = 0.0, 0
            for ch in chunks:
                inp = ch.to("cuda:0")
                logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
                targets = inp[:, 1:].to(logits.device)
                tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item())
                tot_tok += targets.numel()
            baseline_ppls[dname] = round(math.exp(tot_nll / tot_tok), 4)
    ctrl.mode = "normal"
    print(
        f"  [M0 BF16 Baseline] EN={baseline_ppls['en']:.4f} | Code={baseline_ppls['code']:.4f} | "
        f"Thai={baseline_ppls['thai']:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    # Backup original BF16 expert weights to CPU RAM (64.4 GB out of 196 GB RAM!)
    t0 = time.time()
    print("  Backing up clean BF16 expert weights to CPU RAM...", flush=True)
    orig_experts_cpu = []
    for l_idx in range(num_layers):
        ex = layers[l_idx].mlp.experts
        orig_experts_cpu.append(
            (ex.gate_up_proj.data.detach().cpu().clone(), ex.down_proj.data.detach().cpu().clone())
        )
    print(f"  Backed up 40 layers (64.4 GB) to CPU RAM in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # Group-Wise MSE-Optimal Quantizer (GGUF-matched group_size=32)
    # =========================================================================
    @torch.no_grad()
    def quantize_tensor_group(W_bf16: torch.Tensor, bits: float, group_size: int = 32) -> torch.Tensor:
        """Vectorized MSE-optimal group-wise quantization on H200 GPU. Last dim must be divisible by group_size."""
        if bits >= 16.0:
            return W_bf16
        orig_shape = W_bf16.shape
        W = W_bf16.float().reshape(-1, orig_shape[-1] // group_size, group_size)

        if bits == 1.58:
            # Ternary {-1, 0, +1} per-group optimal threshold & analytical scale (BitNet / IQ1_S equivalent)
            mean_abs = W.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
            best_mse = torch.full(W.shape[:-1], float("inf"), device=W.device)
            best_q = torch.zeros_like(W)
            for alpha in (0.50, 0.65, 0.80, 0.95, 1.15):
                t = alpha * mean_abs
                q = torch.where(W > t, 1.0, torch.where(W < -t, -1.0, 0.0))
                denom = (q * q).sum(dim=-1, keepdim=True).clamp_min(1.0)
                scale = (W * q).sum(dim=-1, keepdim=True) / denom
                w_hat = q * scale
                mse = (W - w_hat).pow(2).mean(dim=-1)
                better = mse < best_mse
                best_mse = torch.where(better, mse, best_mse)
                best_q = torch.where(better.unsqueeze(-1), w_hat, best_q)
            return best_q.reshape(orig_shape).to(torch.bfloat16)

        # Integer asymmetric group quantization (2-bit, 3-bit, 4-bit) with MSE-optimal range clipping
        qmax = float((1 << int(bits)) - 1)
        w_min = W.amin(dim=-1, keepdim=True)
        w_max = W.amax(dim=-1, keepdim=True)
        mid = 0.5 * (w_max + w_min)
        half = (0.5 * (w_max - w_min)).clamp_min(1e-8)

        alphas = (0.90, 0.95, 1.00) if bits >= 4 else (0.72, 0.80, 0.87, 0.94, 1.00)
        best_mse = torch.full(W.shape[:-1], float("inf"), device=W.device)
        best_q = torch.zeros_like(W)
        for a in alphas:
            lo = mid - a * half
            hi = mid + a * half
            scale = ((hi - lo) / qmax).clamp_min(1e-8)
            q = torch.round((W.clamp(lo, hi) - lo) / scale).clamp(0.0, qmax)
            w_hat = q * scale + lo
            mse = (W - w_hat).pow(2).mean(dim=-1)
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_q = torch.where(better.unsqueeze(-1), w_hat, best_q)
        return best_q.reshape(orig_shape).to(torch.bfloat16)

    @torch.no_grad()
    def apply_quant_scheme(hot_bits: float, cold_bits: float, k_hot: int, use_freq_sort: bool):
        """
        Loads clean BF16 experts from CPU, optionally applies Freq-Sorted permutation,
        applies (hot_bits to [0:k_hot], cold_bits to [k_hot:512]) with G=32 alignment,
        and writes back into GPU model.
        """
        for l_idx in range(num_layers):
            ex = layers[l_idx].mlp.experts
            dev = ex.gate_up_proj.device
            gu = orig_experts_cpu[l_idx][0].to(dev)  # [256, 1024, 2048]
            dn = orig_experts_cpu[l_idx][1].to(dev)  # [256, 2048, 512]

            if use_freq_sort:
                p = freq_perms[l_idx].to(dev)  # [256, 512]
                e_idx = torch.arange(num_experts, device=dev).unsqueeze(1)
                g_part = gu[:, :d_ff, :][e_idx, p, :]
                u_part = gu[:, d_ff:, :][e_idx, p, :]
                gu = torch.cat([g_part, u_part], dim=1)
                dn = torch.gather(dn, dim=2, index=p.unsqueeze(1).expand(-1, d_model, -1))

            if k_hot >= d_ff or hot_bits == cold_bits:
                gu_q = quantize_tensor_group(gu, hot_bits, 32)
                dn_q = quantize_tensor_group(dn, hot_bits, 32)
            else:
                # gate_up_proj: gate is [0:512], up is [512:1024]
                g_hot = quantize_tensor_group(gu[:, :k_hot, :], hot_bits, 32)
                g_cold = quantize_tensor_group(gu[:, k_hot:d_ff, :], cold_bits, 32)
                u_hot = quantize_tensor_group(gu[:, d_ff : d_ff + k_hot, :], hot_bits, 32)
                u_cold = quantize_tensor_group(gu[:, d_ff + k_hot :, :], cold_bits, 32)
                gu_q = torch.cat([g_hot, g_cold, u_hot, u_cold], dim=1)

                # down_proj: [256, 2048, 512], k_hot is multiple of 32 -> exact group boundary!
                d_hot = quantize_tensor_group(dn[:, :, :k_hot], hot_bits, 32)
                d_cold = quantize_tensor_group(dn[:, :, k_hot:], cold_bits, 32)
                dn_q = torch.cat([d_hot, d_cold], dim=2)

            ex.gate_up_proj.data.copy_(gu_q)
            ex.down_proj.data.copy_(dn_q)

    # Effective GGUF-equivalent bpw (weights + superblock scale overhead):
    # Q4 (4-bit) = 4.50 bpw | Q3 (3-bit) = 3.40 bpw | Q2 (2-bit) = 2.25 bpw | Q1.58 (ternary) = 1.68 bpw
    BPW_MAP = {16.0: 16.0, 4.0: 4.50, 3.0: 3.40, 2.0: 2.25, 1.58: 1.68}

    def calc_stored_bpw(hot_bits, cold_bits, k_hot):
        f_hot = k_hot / d_ff
        return f_hot * BPW_MAP[hot_bits] + (1.0 - f_hot) * BPW_MAP[cold_bits]

    # =========================================================================
    # 4. Run ALL 14 Methods Benchmark!
    # =========================================================================
    print("\n[4/5] Benchmarking ALL 14 Methods (Quantization + Freq-Sort Mixed + Gate-Skip)...", flush=True)

    # Group configs that share the same quantized weights so we only quantize once per weight state!
    experiments = [
        # (id, name, hot_bits, cold_bits, k_hot, use_freq_sort, prune_runs)
        # prune_runs: list of (sub_id, sub_name, prune_cfg)
        ("W_Q4", 4.0, 4.0, 512, False, [
            ("M1", "Uniform Q4 (Baseline 4-bit)", None),
            ("M10", "Uniform Q4 + Gate-Skip 40%", {"type": "gate_threshold", "taus": gate_taus[0.40]}),
        ]),
        ("W_Q3", 3.0, 3.0, 512, False, [
            ("M2", "Uniform Q3 (Baseline 3-bit)", None),
        ]),
        ("W_Q2", 2.0, 2.0, 512, False, [
            ("M3", "Uniform Q2 (IQ2_XXS-tier Baseline)", None),
            ("M11", "Uniform Q2 + Gate-Skip 40%", {"type": "gate_threshold", "taus": gate_taus[0.40]}),
        ]),
        ("W_Q158", 1.58, 1.58, 512, False, [
            ("M4", "Uniform Q1.58 Ternary (IQ1_S-tier)", None),
        ]),
        ("W_UNSORT_30Q4_70Q2", 4.0, 2.0, 160, False, [
            ("M5", "Ablation: UNSORTED 31% Q4 + 69% Q2", None),
        ]),
        ("W_FREQ_50Q4_50Q2", 4.0, 2.0, 256, True, [
            ("M6", "OURS: Freq-Sorted 50% Q4 + 50% Q2", None),
        ]),
        ("W_FREQ_31Q4_69Q2", 4.0, 2.0, 160, True, [
            ("M7", "OURS: Freq-Sorted 31% Q4 + 69% Q2", None),
            ("M12", "OURS COMBO: Freq 31%Q4+69%Q2 + Gate-Skip 40%", {"type": "gate_threshold", "taus": gate_taus[0.40]}),
            ("M14", "OURS HOT-PROTECT: Freq 31%Q4+69%Q2 + Cold-Only Skip", {"type": "cold_only_gate_threshold", "k_hot": 160, "taus": gate_taus[0.45]}),
        ]),
        ("W_FREQ_31Q4_69Q158", 4.0, 1.58, 160, True, [
            ("M8", "OURS: Freq-Sorted 31% Q4 + 69% Q1.58", None),
            ("M13", "OURS COMBO: Freq 31%Q4+69%Q1.58 + Gate-Skip 40%", {"type": "gate_threshold", "taus": gate_taus[0.40]}),
            ("M15", "OURS HOT-PROTECT: Freq 31%Q4+69%Q1.58 + Cold-Only Skip", {"type": "cold_only_gate_threshold", "k_hot": 160, "taus": gate_taus[0.45]}),
        ]),
        ("W_FREQ_31Q2_69Q158", 2.0, 1.58, 160, True, [
            ("M9", "OURS Ultra-Small: Freq-Sorted 31% Q2 + 69% Q1.58", None),
        ]),
    ]

    method_results = [
        {
            "id": "M0",
            "name": "BF16 Full Precision (Ground Truth)",
            "stored_bpw": 16.0,
            "eff_read_bpw": 16.0,
            "moe_total_gb": round(32.212 * 16.0 / 8.0, 2),
            "active_mb_per_tok": round(1006.63 * 16.0 / 8.0, 1),
            "actual_sparsity_pct": 0.0,
            "ppl": baseline_ppls,
            "en_delta_vs_bf16_pct": 0.0,
        }
    ]

    for w_tag, hb, cb, kh, use_fs, sub_runs in experiments:
        tq = time.time()
        apply_quant_scheme(hb, cb, kh, use_fs)
        q_dt = time.time() - tq
        stored_bpw = calc_stored_bpw(hb, cb, kh)
        moe_gb = 32.212 * stored_bpw / 8.0

        for mid, mname, pcfg in sub_runs:
            te = time.time()
            ctrl.actual_pruned = 0
            ctrl.actual_total = 0
            if pcfg is None:
                ctrl.mode = "normal"
                ctrl.prune_cfg = None
            else:
                ctrl.mode = "prune"
                ctrl.prune_cfg = pcfg

            ppls = eval_all_domains()
            ctrl.mode = "normal"
            act_sp = (ctrl.actual_pruned / ctrl.actual_total) if ctrl.actual_total > 0 else 0.0

            # Effective read bpw (Method A: gate is always read (1/3), up+down (2/3) skipped by act_sp)
            if pcfg is not None and pcfg["type"] == "cold_only_gate_threshold":
                # Hot neurons (k_hot/512) always read 100%; Cold neurons skipped by (act_sp / (1 - k_hot/512)) on up+down
                f_hot = kh / d_ff
                cold_sp = min(1.0, act_sp / max(1.0 - f_hot, 1e-6))
                eff_bpw = f_hot * BPW_MAP[hb] + (1.0 - f_hot) * BPW_MAP[cb] * (1.0 - (2.0 / 3.0) * cold_sp)
            else:
                eff_bpw = stored_bpw * (1.0 - (2.0 / 3.0) * act_sp)

            act_mb = 1006.63 * eff_bpw / 8.0
            en_delta = (ppls["en"] - baseline_ppls["en"]) / baseline_ppls["en"] * 100.0

            rec = {
                "id": mid,
                "name": mname,
                "hot_bits": hb,
                "cold_bits": cb,
                "k_hot": kh,
                "freq_sorted": use_fs,
                "stored_bpw": round(stored_bpw, 3),
                "eff_read_bpw": round(eff_bpw, 3),
                "moe_total_gb": round(moe_gb, 2),
                "active_mb_per_tok": round(act_mb, 1),
                "actual_sparsity_pct": round(act_sp * 100.0, 1),
                "ppl": ppls,
                "en_delta_vs_bf16_pct": round(en_delta, 2),
            }
            method_results.append(rec)
            print(
                f"  [{mid:3s}] {mname:56s} | Stored={stored_bpw:4.2f}b Eff={eff_bpw:4.2f}b ({act_mb:5.1f} MB/tok, sp={act_sp*100:4.1f}%) | "
                f"EN={ppls['en']:6.3f} ({en_delta:+6.2f}%) Code={ppls['code']:5.3f} TH={ppls['thai']:6.3f} [{time.time()-te:.1f}s]",
                flush=True,
            )

    # =========================================================================
    # 5. Real Trace-Driven 4GB / 6GB / 8GB VRAM Offloading & Prefetch Simulator
    # =========================================================================
    print("\n[5/5] Running Trace-Driven 4GB / 6GB / 8GB VRAM Offloading + Co-Activation Prefetch Simulator...", flush=True)
    # Build calibrated Inter-Expert Top-2 Partner Table from cal_coact (no test leakage!)
    partner_table = {}
    for l_idx in range(num_layers):
        cm = ctrl.cal_coact[l_idx].float().numpy()
        diag = np.maximum(np.diag(cm), 1.0)
        np.fill_diagonal(cm, 0.0)
        cond = cm / diag[:, None]
        # Store top-2 partner experts per expert with P(partner | e) >= 0.35
        l_map = {}
        for e in range(num_experts):
            top2 = np.argsort(cond[e])[::-1][:2]
            l_map[e] = [int(p) for p in top2 if cond[e, p] >= 0.35]
        partner_table[l_idx] = l_map

    # Concatenate traces per domain: shape [40, T, 8]
    domain_traces = {}
    for dname in ("en", "code", "thai"):
        domain_traces[dname] = [torch.cat(ctrl.traces[dname][l], dim=0).numpy() for l in range(num_layers)]

    params_per_expert = 3 * d_ff * d_model  # 3,145,728

    def simulate_offload(trace_40l, vram_cache_mb: float, expert_mb: float, policy: str,
                         gate_skip_frac: float = 0.0, hot_pin_frac: float = 0.0, hot_mb: float = 0.0, cold_mb: float = 0.0):
        """
        Simulates real token-by-token MoE cache across all 40 layers.
        Returns exact hit_rate, pcie_mb_per_tok, and projected decode tok/s at 8/16/24 GB/s PCIe.
        """
        T = trace_40l[0].shape[0]
        # Per-layer uniform budget (slots = number of experts that fit per layer)
        slots_per_layer = max(8, int((vram_cache_mb / num_layers) / expert_mb))
        total_requests = 0
        total_hits = 0
        total_pcie_mb = 0.0
        # Method A skip factor when fetching on miss (if gate is in VRAM or 2-stage, or full expert fetch on miss)
        # Note: On a cache MISS, if you cache whole experts in VRAM you transfer expert_mb;
        # For 2-tier Hot-Pinned + Cold-Stream: Hot portion is cached (more slots!), Cold portion streams with gate_skip!
        if policy == "two_tier_hot_vram":
            # Pin Hot portion (hot_mb per expert) in VRAM cache -> fits MUCH more experts!
            hot_slots = max(8, min(256, int((vram_cache_mb / num_layers) / hot_mb)))
            for l_idx in range(num_layers):
                cache = OrderedDict()
                tr = trace_40l[l_idx]
                for t in range(T):
                    for e in tr[t]:
                        e = int(e)
                        total_requests += 1
                        if e in cache:
                            total_hits += 1
                            cache.move_to_end(e)
                            # Hot is in VRAM! Only need Cold portion (with Cold gate-skip on up+down)
                            total_pcie_mb += cold_mb * (1.0 - (2.0 / 3.0) * gate_skip_frac)
                        else:
                            if len(cache) >= hot_slots:
                                cache.popitem(last=False)
                            cache[e] = True
                            # Miss: fetch Hot + Cold (with gate-skip)
                            total_pcie_mb += hot_mb + cold_mb * (1.0 - (2.0 / 3.0) * gate_skip_frac)
            hit_rate = total_hits / max(total_requests, 1)
            pcie_mb_tok = total_pcie_mb / T
            return hit_rate, pcie_mb_tok, hot_slots

        # Standard Expert-level LRU or LFU-CoAct-Prefetch cache
        for l_idx in range(num_layers):
            cache = OrderedDict()
            freq = {}
            tr = trace_40l[l_idx]
            ptab = partner_table[l_idx]
            for t in range(T):
                step_experts = [int(x) for x in tr[t]]
                for e in step_experts:
                    total_requests += 1
                    freq[e] = freq.get(e, 0) + 1
                    if e in cache:
                        total_hits += 1
                        cache.move_to_end(e)
                    else:
                        if len(cache) >= slots_per_layer:
                            if policy == "lfu_lru_coact":
                                # Evict least frequent among oldest 8 entries (fast LFRU)
                                cand = list(cache.keys())[:8]
                                victim = min(cand, key=lambda k: freq.get(k, 0))
                                del cache[victim]
                            else:
                                cache.popitem(last=False)
                        cache[e] = True
                        total_pcie_mb += expert_mb * (1.0 - (2.0 / 3.0) * gate_skip_frac)
                # Co-activation speculative prefetch (counts as PCIe traffic only if partner not in cache,
                # hides latency via async stream -> here we measure DEMAND miss rate + total traffic!)
                if policy == "lfu_lru_coact":
                    for e in step_experts[:2]:
                        for partner in ptab.get(e, [])[:1]:
                            if partner not in cache and slots_per_layer >= 32:
                                if len(cache) >= slots_per_layer:
                                    cand = list(cache.keys())[:8]
                                    victim = min(cand, key=lambda k: freq.get(k, 0))
                                    del cache[victim]
                                cache[partner] = True
                                # Async prefetched: overlaps with compute (we still track raw bytes honestly)
                                total_pcie_mb += expert_mb * (1.0 - (2.0 / 3.0) * gate_skip_frac)

        hit_rate = total_hits / max(total_requests, 1)
        pcie_mb_tok = total_pcie_mb / T
        return hit_rate, pcie_mb_tok, slots_per_layer

    offload_configs = [
        ("Q4_Baseline_LRU", "Q4_K_M (4.50b) + LRU", 4.50, "lru", 0.0, 0.0, 0.0),
        ("Q2_Baseline_LRU", "IQ2_XXS (2.25b) + LRU", 2.25, "lru", 0.0, 0.0, 0.0),
        ("OURS_M7_LRU", "Freq-Mixed 31%Q4+69%Q2 (2.95b) + LRU", 2.953, "lru", 0.0, 0.0, 0.0),
        ("OURS_M12_LRU_Skip", "Freq-Mixed (2.95b) + Gate-Skip 40% + LRU", 2.953, "lru", 0.40, 0.0, 0.0),
        ("OURS_M14_2Tier", "2-Tier: Hot 31% Q4 VRAM + Cold 69% Q2 (55% Skip)", 2.953, "two_tier_hot_vram", 0.55, 0.3125 * 4.50, 0.6875 * 2.25),
        ("OURS_M8_LRU", "Freq-Mixed 31%Q4+69%Q1.58 (2.56b) + LRU", 2.561, "lru", 0.0, 0.0, 0.0),
        ("OURS_M15_2Tier", "2-Tier: Hot 31% Q4 VRAM + Cold 69% Q1.58 (55% Skip)", 2.561, "two_tier_hot_vram", 0.55, 0.3125 * 4.50, 0.6875 * 1.68),
        ("OURS_M12_CoAct", "Freq-Mixed (2.95b) + Gate-Skip 40% + LFRU-CoAct", 2.953, "lfu_lru_coact", 0.40, 0.0, 0.0),
    ]

    gpu_tiers = [
        ("4GB_GPU (RTX 3050 Ti, ~1.3GB MoE cache)", 1300.0, 8.0),   # 8 GB/s PCIe Gen3x8 laptop
        ("6GB_GPU (RTX 3060/1660S, ~3.3GB MoE cache)", 3300.0, 12.0),
        ("8GB_GPU (RTX 4060/3060Ti, ~5.3GB MoE cache)", 5300.0, 16.0),
    ]

    offload_sim_results = {}
    for g_label, cache_mb, pcie_gbps in gpu_tiers:
        offload_sim_results[g_label] = {}
        print(f"\n  --- {g_label} (PCIe={pcie_gbps:.0f} GB/s) ---", flush=True)
        for dname in ("en", "code", "thai"):
            rows = []
            q4_pcie = None
            q2_pcie = None
            for cid, cname, bpw, pol, gskip, h_bpw, c_bpw in offload_configs:
                e_mb = params_per_expert * bpw / 8.0 / 1e6
                h_mb = params_per_expert * h_bpw / 8.0 / 1e6 if h_bpw > 0 else 0.0
                c_mb = params_per_expert * c_bpw / 8.0 / 1e6 if c_bpw > 0 else 0.0
                hr, pcie_mb, slots = simulate_offload(
                    domain_traces[dname], cache_mb, e_mb, pol, gskip, 0.0, h_mb, c_mb
                )
                if cid == "Q4_Baseline_LRU":
                    q4_pcie = pcie_mb
                if cid == "Q2_Baseline_LRU":
                    q2_pcie = pcie_mb
                # Projected decode time = PCIe transfer time + ~12 ms GPU compute/dense backbone overhead
                est_ms = (pcie_mb / (pcie_gbps * 1000.0)) * 1000.0 + 12.0
                est_tps = 1000.0 / est_ms
                rows.append(
                    {
                        "id": cid,
                        "name": cname,
                        "slots_per_layer": slots,
                        "vram_hit_rate_pct": round(hr * 100.0, 1),
                        "pcie_mb_per_tok": round(pcie_mb, 1),
                        "vs_q4_pcie_pct": round((pcie_mb - q4_pcie) / max(q4_pcie, 1e-6) * 100.0, 1) if q4_pcie else 0.0,
                        "vs_q2_pcie_pct": round((pcie_mb - q2_pcie) / max(q2_pcie, 1e-6) * 100.0, 1) if q2_pcie else 0.0,
                        "est_decode_tps": round(est_tps, 1),
                    }
                )
            offload_sim_results[g_label][dname] = rows
            if dname == "en":
                for r in rows:
                    print(
                        f"    [EN] {r['name']:52s} | Slots={r['slots_per_layer']:3d}/256 | Hit={r['vram_hit_rate_pct']:5.1f}% | "
                        f"PCIe={r['pcie_mb_per_tok']:5.1f} MB/tok (vs Q4:{r['vs_q4_pcie_pct']:+5.1f}%, vs Q2:{r['vs_q2_pcie_pct']:+5.1f}%) | ~{r['est_decode_tps']:4.1f} tok/s",
                        flush=True,
                    )

    final = {
        "meta": {
            "model_id": MODEL_ID,
            "gpu": torch.cuda.get_device_name(0),
            "total_runtime_sec": round(time.time() - t_start, 1),
            "group_size": 32,
            "bpw_map": BPW_MAP,
        },
        "method_results": method_results,
        "offload_sim_results": offload_sim_results,
    }

    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/qwen4_methods_benchmark.json", "w") as f:
        json.dump(final, f, indent=2)
    vol.commit()

    print("\n" + "=" * 84, flush=True)
    print(f"ALL BENCHMARKS COMPLETE in {time.time() - t_start:.1f}s!", flush=True)
    print("=" * 84, flush=True)
    return final


@app.local_entrypoint()
def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
    res = run_all_benchmarks.remote()
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_methods_benchmark.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved local results to: {out_path}")
