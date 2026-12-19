"""
Comprehensive Phase 1 + Phase 2 Profiling & Co-Activation Grouping Suite
for Qwen/Qwen4-35B-A3B (Full BF16) on Modal H200 (141 GB VRAM).

Measures:
  1. Inter-Expert Routing & Locality (256 experts, top-8, 40 layers):
     - Expert frequency skewness (Gini, Top-16/32/64 coverage)
     - Sequence Union Rate (@64, 128, 256, 512, 1024 tokens)
     - Domain Locality (WikiText-2 EN vs Python Code vs Thai)
     - Inter-Expert Co-Activation (PMI, conditional prob) & Temporal Reuse (t -> t+1, window 8/32)
  2. Intra-Expert Activation Sparsity (d_ff = 512, all 40 layers):
     - Gate |SiLU(W_gate x)| and SwiGLU |SiLU(W_gate x) * (W_up x)| distributions
     - Linear Attention vs Full Attention vs PLE (Layer 2) comparison
     - Energy concentration (Top-k% L2 energy capture) & Neuron Sequence Union Rate
  3. Exact WikiText-2 Perplexity vs Intra-Expert Sparsity Sweep (0%..80%):
     - Per-layer static threshold (TEAL/CATS style, Method A: Gate-only)
     - Per-token Top-K pruning (Gate-only Method A & SwiGLU Oracle Method B)
  4. Intra-Expert Neuron Co-Activation & Grouping Analysis (ALL 40 layers x 256 experts):
     - Pairwise neuron cosine similarity, binary Jaccard, PMI, and Spectral Gap vs Shuffled Null Baseline
     - Zero-Loss Weight Permutation unit test (max_abs_diff verification)
     - Sub-Block Grouping (B=16, 32, 64, 128):
       * Original / Random Ordering
       * Frequency-Sorted Ordering
       * Co-Activation Greedy Balanced Packing
       * Spectral Seriation Ordering
     - Exact Full-Model WikiText-2 PPL under Block-Level Sparsity (B=32 & B=64)
     - Hot Sub-Block Cache Hit Rate (VRAM top-30% / 50% sub-blocks)
  5. Cross-Layer Lookahead Predictability Preview (Phase 4):
     - Linear/Low-rank MLP probe predicting Layer L's active experts & sub-blocks from Layer L-1 / L-2 hidden state
"""

import json
import math
import os
import time
import types
from collections import defaultdict
import modal

app = modal.App("qwen4-35b-a3b-moe-profile")
vol = modal.Volume.from_name("qwen4-research-vol", create_if_missing=True)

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
    """Reference implementation of recurrent gated delta network state update."""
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

def greedy_balanced_coactivation_packing(sim_matrix: torch.Tensor, block_size: int) -> torch.Tensor:
    """Pack d_ff neurons into equal-sized contiguous blocks maximizing intra-block similarity."""
    n = sim_matrix.shape[0]
    assert n % block_size == 0
    num_blocks = n // block_size
    available = torch.ones(n, dtype=torch.bool, device=sim_matrix.device)
    sim = sim_matrix.clone()
    sim.fill_diagonal_(-1e9)
    order = []
    for _ in range(num_blocks):
        avail_idx = torch.where(available)[0]
        sub_sim = sim[avail_idx][:, avail_idx]
        seed_local = torch.argmax(sub_sim.sum(dim=1))
        seed = int(avail_idx[seed_local].item())
        available[seed] = False
        block = [seed]
        scores = sim[seed].clone()
        for _ in range(block_size - 1):
            scores_masked = torch.where(available, scores, torch.tensor(-1e9, device=sim.device))
            nxt = int(torch.argmax(scores_masked).item())
            available[nxt] = False
            block.append(nxt)
            scores = scores + sim[nxt]
        order.extend(block)
    return torch.tensor(order, dtype=torch.long)

def compute_roofline_speedup(f_moe: float, sparsity: float, alpha: float = 1.0, overhead: float = 0.08) -> float:
    """Amdahl's law memory-bandwidth roofline speedup model for decode."""
    denom = (1.0 - f_moe) + f_moe * (1.0 - alpha * sparsity) + overhead
    return 1.0 / max(denom, 1e-6)

class LowRankBlockPredictor(nn.Module):
    def __init__(self, hidden_dim: int, rank: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, rank, bias=False),
            nn.SiLU(),
            nn.Linear(rank, out_dim, bias=True),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
''' * 4

THAI_CORPUS = """
สถาปัตยกรรมโมเดลภาษาขนาดใหญ่แบบ Mixture-of-Experts หรือ MoE ได้กลายเป็นหัวใจสำคัญของการพัฒนาปัญญาประดิษฐ์ยุคใหม่ เพราะช่วยให้สามารถขยายจำนวนพารามิเตอร์รวมไปถึงหลายหมื่นล้านหรือหลายแสนล้านตัวได้ โดยที่การคำนวณจริงในแต่ละโทเค็นใช้เพียงส่วนน้อยเท่านั้น เช่นในรุ่น Qwen4-35B-A3B ที่มีผู้เชี่ยวชาญย่อยถึง 256 ตัวต่อเลเยอร์ และคัดเลือกเพียง 8 ตัวต่อโทเค็นผ่านตัวกำหนดเส้นทาง (Router) ร่วมกับโครงสร้างแบบผสมระหว่าง Gated DeltaNet และ Full Attention รวมถึงตาราง Engram แบบ Per-Layer Embedding

อย่างไรก็ตาม ปัญหาคอขวดหลักของการรันโมเดล MoE บนการ์ดจอระดับผู้บริโภคที่มีหน่วยความจำ VRAM จำกัดอยู่ที่ 4 ถึง 8 กิกะไบต์ ไม่ใช่พลังการประมวลผลเชิงคณิตศาสตร์ (FLOPs) แต่เป็นแบนด์วิดท์ของหน่วยความจำและบัส PCIe ในช่วงการสร้างคำทีละโทเค็น (Decode Phase) ทุกครั้งที่โมเดลต้องการสร้างคำถัดไป ระบบต้องดึงน้ำหนักของ Expert ที่ถูกเลือกจากหน่วยความจำหลัก (RAM) หรือ SSD เข้ามายัง VRAM ซึ่งหากดึง Expert เข้ามาทั้งก้อนร้อยเปอร์เซ็นต์ แม้ว่านิวรอนภายในฟังก์ชันกระตุ้น SwiGLU จำนวนมากจะมีค่าใกล้ศูนย์ก็ตาม ย่อมทำให้เกิดการสูญเสียแบนด์วิดท์และพื้นที่แคชโดยเปล่าประโยชน์

แนวคิดเรื่อง Intra-Expert Activation Sparsity ร่วมกับการจัดกลุ่มนิวรอนตามความสัมพันธ์ของการทำงานร่วมกัน (Co-Activation Grouping) จึงมีเป้าหมายเพื่อแก้ปัญหานี้โดยตรงแบบไม่ต้องฝึกฝนน้ำหนักโมเดลใหม่ทั้งหมด หากนิวรอนภายใน Expert เดียวกันมีรูปแบบการทำงานที่เกาะกลุ่มกันจริง เช่น กลุ่มนิวรอนที่ทำงานเฉพาะเมื่อประมวลผลภาษาไทย กลุ่มนิวรอนสำหรับไวยากรณ์โค้ดโปรแกรม หรือกลุ่มนิวรอนสำหรับความรู้เฉพาะทาง เราสามารถสลับลำดับแถวของเมทริกซ์ W_gate และ W_up คู่กับคอลัมน์ของ W_down แบบ Zero-Loss Permutation เพื่อรวมนิวรอนที่มักจะแอคติเวตพร้อมกันให้อยู่ในบล็อกหน่วยความจำที่เรียงติดกันขนาด 32 หรือ 64 นิวรอน

เมื่อจัดเรียงบล็อกเรียบร้อยแล้ว ในขั้นตอนการรันจริง ระบบสามารถใช้ตัวทำนายขนาดเล็ก (Lookahead Sub-Block Predictor) รับค่า Hidden State จากเลเยอร์ก่อนหน้าเพื่อคาดการณ์ล่วงหน้าว่าบล็อกย่อยใดในเลเยอร์ถัดไปจะถูกใช้งาน แล้วสั่งคัดลอกเฉพาะบล็อกที่จำเป็นจาก Pinned RAM ผ่าน CUDA Copy Stream แบบขนานกับสายการคำนวณหลัก วิธีนี้ไม่เพียงแต่ลดปริมาณข้อมูลที่ต้องขนย้ายข้าม PCIe ลงได้ 30 ถึง 50 เปอร์เซ็นต์ แต่ยังช่วยให้พื้นที่แคชใน VRAM สามารถเก็บ Sub-Block ยอดนิยมได้มากขึ้นกว่าเดิมอย่างมีนัยสำคัญ

ในด้านเศรษฐศาสตร์และโครงสร้างพื้นฐานทางเทคโนโลยีของประเทศไทย การทำให้โมเดลภาษาขนาดใหญ่ระดับ 35 พันล้านพารามิเตอร์สามารถทำงานได้อย่างรวดเร็วและแม่นยำบนคอมพิวเตอร์ส่วนบุคคลหรือเซิร์ฟเวอร์ระดับองค์กรขนาดกลางโดยไม่ต้องพึ่งพาการ์ดจอศูนย์ข้อมูลราคาหลายล้านบาท จะช่วยปลดล็อกการใช้งานปัญญาประดิษฐ์ในภาคธุรกิจ การศึกษา การแพทย์ และการพัฒนาซอฟต์แวร์ได้อย่างกว้างขวาง โดยเฉพาะในงานที่ต้องการความเป็นส่วนตัวของข้อมูลสูง เช่น เอกสารทางกฎหมาย บันทึกทางการแพทย์ หรือซอร์สโค้ดภายในบริษัทที่ไม่สามารถส่งออกไปประมวลผลบนคลาวด์ภายนอกได้

นอกจากนี้ การทดลองวัดพฤติกรรมการเลือก Expert และการกระจายตัวของค่า Activation ในเลเยอร์ต่างๆ ตั้งแต่เลเยอร์ต้นน้ำที่ใช้ Gated DeltaNet ไปจนถึงเลเยอร์ปลายน้ำที่มี Full Attention ยังช่วยให้เราเข้าใจกลไกภายในของโมเดล Hybrid MoE ยุคใหม่ได้ลึกซึ้งยิ่งขึ้น เช่น เลเยอร์ต้นๆ มักทำหน้าที่ประมวลผลลักษณะทางสัณฐานวิทยาและคำศัพท์พื้นฐาน ขณะที่เลเยอร์กลางและปลายทำหน้าที่ประมวลผลความหมายเชิงลึก การให้เหตุผลเชิงตรรกะ และการวางโครงสร้างประโยค ซึ่งอาจมีอัตราความเบาบาง (Sparsity) และโครงสร้างความสัมพันธ์ระหว่างนิวรอนที่แตกต่างกันอย่างชัดเจนในแต่ละระดับความลึกของเครือข่ายประสาทเทียม
""" * 5


@app.function(
    image=image,
    gpu="H200",
    cpu=16.0,
    memory=196608,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_full_profile():
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.stats import spearmanr
    from datasets import load_dataset
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration

    t_start = time.time()
    MODEL_ID = "Qwen/Qwen4-35B-A3B"

    print("=" * 80, flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
    print(f"PyTorch: {torch.__version__}", flush=True)
    import transformers
    print(f"Transformers: {transformers.__version__}", flush=True)
    print("=" * 80, flush=True)

    # 1. Load Tokenizer & Model (Full BF16 on H200 141GB)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    t0 = time.time()
    print(f"\n[1/7] Loading tokenizer & model: {MODEL_ID} (BF16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer-compat")

    # Use Qwen4MoeForCausalLM (automatically ignores mtp.* and model.visual.*)
    try:
        model = Qwen4MoeForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: "136GiB", "cpu": "160GiB"},
        )
        layers = model.model.layers
        text_cfg = model.config
        loader_used = "Qwen4MoeForCausalLM"
    except Exception as e:
        print(f"  Qwen4MoeForCausalLM fallback triggered: {e}", flush=True)
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: "136GiB", "cpu": "160GiB"},
        )
        layers = model.model.language_model.layers
        text_cfg = model.config.text_config
        loader_used = "Qwen4MoeForConditionalGeneration"

    model.eval()
    vol.commit()

    num_layers = len(layers)
    num_experts = text_cfg.num_experts
    top_k = text_cfg.num_experts_per_tok
    d_ff = text_cfg.moe_intermediate_size
    d_model = text_cfg.hidden_size
    layer_types = list(text_cfg.layer_types)

    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(
        f"  Loaded via {loader_used} in {time.time() - t0:.1f}s | "
        f"Layers={num_layers}, Experts={num_experts}, TopK={top_k}, d_ff={d_ff}, d_model={d_model} | "
        f"VRAM allocated={vram_gb:.2f} GB",
        flush=True,
    )

    # Verify parameter placement
    cpu_params = [n for n, p in model.named_parameters() if p.device.type == "cpu"]
    print(f"  Params on CPU: {len(cpu_params)} (sample: {cpu_params[:5]})", flush=True)
    # Check expert weight shapes
    e0 = layers[0].mlp.experts
    print(
        f"  Layer 0 experts: gate_up_proj={tuple(e0.gate_up_proj.shape)} ({e0.gate_up_proj.device}, {e0.gate_up_proj.dtype}), "
        f"down_proj={tuple(e0.down_proj.shape)}",
        flush=True,
    )

    # 2. Prepare Multi-Domain Corpora (WikiText-2 Calibration & Test, Code, Thai)
    print("\n[2/7] Preparing WikiText-2 (cal + held-out test), Python Code, and Thai corpora...", flush=True)
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

    wt_val_text = "\n\n".join([x for x in wt_val["text"] if len(x.strip()) > 30])
    wt_test_text = "\n\n".join([x for x in wt_test["text"] if len(x.strip()) > 30])

    def make_chunks(text: str, seq_len: int, max_chunks: int) -> list:
        ids = tokenizer.encode(text, add_special_tokens=False)
        chunks = []
        for i in range(0, len(ids) - seq_len, seq_len):
            chunks.append(torch.tensor([ids[i : i + seq_len]], dtype=torch.long))
            if len(chunks) >= max_chunks:
                break
        return chunks

    SEQ_LEN = 512
    # Calibration: 8 chunks EN (4096 tok) + 3 chunks Code (1536 tok) + 3 chunks Thai (1536 tok) = 7168 tokens
    # Held-out Test: 6 chunks WikiText-2 test (3072 tok) for fast & rock-solid PPL evaluation
    cal_en = make_chunks(wt_val_text, SEQ_LEN, 8)
    cal_code = make_chunks(CODE_CORPUS, SEQ_LEN, 3)
    cal_thai = make_chunks(THAI_CORPUS, SEQ_LEN, 3)
    test_en = make_chunks(wt_test_text, SEQ_LEN, 6)
    test_code = make_chunks(CODE_CORPUS[len(CODE_CORPUS) // 2 :], SEQ_LEN, 2)
    test_thai = make_chunks(THAI_CORPUS[len(THAI_CORPUS) // 2 :], SEQ_LEN, 2)

    print(
        f"  Chunks (seq_len={SEQ_LEN}): cal_en={len(cal_en)} ({len(cal_en)*SEQ_LEN} tok), "
        f"cal_code={len(cal_code)} ({len(cal_code)*SEQ_LEN} tok), "
        f"cal_thai={len(cal_thai)} ({len(cal_thai)*SEQ_LEN} tok) | "
        f"test_en={len(test_en)} ({len(test_en)*SEQ_LEN} tok)",
        flush=True,
    )

    # Helper to compute exact PPL on chunks
    @torch.no_grad()
    def eval_ppl(chunks: list) -> float:
        if not chunks:
            return 0.0
        total_nll = 0.0
        total_tok = 0
        for ch in chunks:
            inp = ch.to("cuda:0")
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = inp[:, 1:].to(logits.device)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_tok += targets.numel()
        return math.exp(total_nll / total_tok)

    # 3. Install Unified Instrumentation Controller on all 40 MoE layers
    # We replace each layer.mlp.experts.forward directly (bypasses @use_experts_implementation cleanly)
    class MoEController:
        def __init__(self):
            self.mode = "normal"  # "normal" | "profile" | "prune"
            self.current_domain = "en"
            # Profiling buffers
            self.expert_counts = {d: torch.zeros(num_layers, num_experts, dtype=torch.long) for d in ("en", "code", "thai")}
            self.seq_selected = {d: [[] for _ in range(num_layers)] for d in ("en", "code", "thai")}
            self.inter_expert_coact = torch.zeros(num_layers, num_experts, num_experts, dtype=torch.int32)
            # Intra-expert magnitude reservoir samples (per layer)
            self.gate_samples = [[] for _ in range(num_layers)]
            self.swiglu_samples = [[] for _ in range(num_layers)]
            # Per-layer summary accumulators
            self.layer_stats = [
                {
                    "n_calls": 0,
                    "gate_lt_001": 0,
                    "gate_lt_005": 0,
                    "gate_lt_01": 0,
                    "gate_lt_02": 0,
                    "swiglu_lt_001": 0,
                    "swiglu_lt_005": 0,
                    "swiglu_lt_01": 0,
                    "energy_topk": np.zeros(7, dtype=np.float64),  # top 10,20,30,40,50,60,70%
                    "energy_calls": 0,
                }
                for _ in range(num_layers)
            ]
            # Per-layer per-expert neuron frequency & energy (ALL 40 layers x 256 experts x 512)
            self.neuron_active_cnt = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.int32)
            self.neuron_energy_sum = torch.zeros(num_layers, num_experts, d_ff, dtype=torch.float32)
            self.neuron_hits = torch.zeros(num_layers, num_experts, dtype=torch.int32)

            # Full Co-Activation accumulators for ALL 40 layers x 256 experts (512 x 512, stored on CPU float16/float32)
            # To keep RAM small & GPU fast: store on CPU in float32? 40*256*512*512*4 = 10.7 GB (we have 196 GB RAM!)
            # Using float32 on CPU for exact numerical accuracy of cosine / correlation!
            self.coact_mag = torch.zeros(num_layers, num_experts, d_ff, d_ff, dtype=torch.float32)
            self.coact_bin = torch.zeros(num_layers, num_experts, d_ff, d_ff, dtype=torch.int32)

            # Raw activation samples on 10 deep-dive layers for Null Shuffled Baseline & Cross-Layer Predictor
            self.deep_layers = [0, 2, 3, 7, 11, 15, 19, 23, 31, 39]
            self.deep_raw_acts = {l: defaultdict(list) for l in self.deep_layers}  # (l -> expert_id -> list of [k, 512] fp16)

            # Cross-layer predictor data (hidden states entering MoE at selected layers)
            self.pred_layers = [0, 1, 2, 3, 14, 15, 16, 29, 30, 31, 38, 39]
            self.saved_h = {l: [] for l in self.pred_layers}
            self.saved_top_experts = {l: [] for l in self.pred_layers}
            self.saved_block_energy = {l: {} for l in self.pred_layers}  # filled during deep pass

            # Pruning config
            self.prune_cfg = None  # dict

    ctrl = MoEController()

    def make_experts_forward(layer_idx: int):
        def instrumented_forward(self, hidden_states, top_k_index, top_k_weights):
            # hidden_states: [T, d_model], top_k_index: [T, 8], top_k_weights: [T, 8]
            T = hidden_states.shape[0]
            dev = hidden_states.device
            final_hidden_states = torch.zeros_like(hidden_states)

            if ctrl.mode == "profile":
                idx_cpu = top_k_index.detach().cpu()
                ctrl.seq_selected[ctrl.current_domain][layer_idx].append(idx_cpu)
                flat_idx = idx_cpu.reshape(-1)
                ctrl.expert_counts[ctrl.current_domain][layer_idx].scatter_add_(
                    0, flat_idx, torch.ones_like(flat_idx)
                )
                # Inter-expert co-activation on same token: [T, 8] -> [256, 256]
                oh = F.one_hot(top_k_index, num_classes=num_experts).float()  # [T, 8, 256]
                tok_e = oh.sum(dim=1)  # [T, 256]
                ctrl.inter_expert_coact[layer_idx] += (tok_e.T @ tok_e).to(torch.int32).cpu()

                if layer_idx in ctrl.pred_layers:
                    ctrl.saved_h[layer_idx].append(hidden_states.detach().to(torch.float16).cpu())
                    ctrl.saved_top_experts[layer_idx].append(idx_cpu)

            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

            gate_sample_buf = []
            swiglu_sample_buf = []

            for e_tensor in expert_hit:
                expert_idx = int(e_tensor[0].item())
                if expert_idx == self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                current_state = hidden_states[token_idx]  # [n_tok, d_model]
                gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
                g_act = self.act_fn(gate)  # [n_tok, 512]
                z = g_act * up  # [n_tok, 512]

                if ctrl.mode == "profile":
                    g_abs = g_act.detach().float().abs()
                    z_abs = z.detach().float().abs()
                    n_tok = g_abs.shape[0]
                    st = ctrl.layer_stats[layer_idx]
                    st["n_calls"] += n_tok * d_ff
                    st["gate_lt_001"] += int((g_abs < 0.01).sum().item())
                    st["gate_lt_005"] += int((g_abs < 0.05).sum().item())
                    st["gate_lt_01"] += int((g_abs < 0.10).sum().item())
                    st["gate_lt_02"] += int((g_abs < 0.20).sum().item())
                    st["swiglu_lt_001"] += int((z_abs < 0.01).sum().item())
                    st["swiglu_lt_005"] += int((z_abs < 0.05).sum().item())
                    st["swiglu_lt_01"] += int((z_abs < 0.10).sum().item())

                    # Energy concentration (Top-k% L2 energy of z)
                    z_sq = z_abs * z_abs
                    tot_sq = z_sq.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    sorted_sq, _ = torch.sort(z_sq, dim=-1, descending=True)
                    cum_sq = torch.cumsum(sorted_sq, dim=-1) / tot_sq
                    ks = [int(d_ff * p) - 1 for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)]
                    st["energy_topk"] += cum_sq[:, ks].sum(dim=0).cpu().numpy()
                    st["energy_calls"] += n_tok

                    # Per-expert binary top-40% active mask & L2-normalized magnitude for co-activation
                    k40 = int(d_ff * 0.40)
                    thresh40 = torch.kthvalue(z_abs, d_ff - k40, dim=-1, keepdim=True).values
                    bin_act = (z_abs > thresh40).float()  # [n_tok, 512]

                    ctrl.neuron_hits[layer_idx, expert_idx] += n_tok
                    ctrl.neuron_active_cnt[layer_idx, expert_idx] += bin_act.sum(dim=0).to(torch.int32).cpu()
                    ctrl.neuron_energy_sum[layer_idx, expert_idx] += z_sq.sum(dim=0).cpu()

                    # Accumulate co-activation matrices (GPU matmul -> CPU add)
                    # Normalize each token's magnitude vector to unit L2 so high-norm outlier tokens don't dominate
                    z_norm = z_abs / z_abs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    ctrl.coact_mag[layer_idx, expert_idx] += (z_norm.T @ z_norm).cpu()
                    ctrl.coact_bin[layer_idx, expert_idx] += (bin_act.T @ bin_act).to(torch.int32).cpu()

                    if layer_idx in ctrl.deep_raw_acts and len(ctrl.deep_raw_acts[layer_idx][expert_idx]) < 40:
                        ctrl.deep_raw_acts[layer_idx][expert_idx].append(z_abs.to(torch.float16).cpu())

                    # Subsample for quantile estimation
                    if len(gate_sample_buf) < 64:
                        gate_sample_buf.append(g_abs.reshape(-1)[::4].to(torch.float16).cpu())
                        swiglu_sample_buf.append(z_abs.reshape(-1)[::4].to(torch.float16).cpu())

                elif ctrl.mode == "prune" and ctrl.prune_cfg is not None:
                    pc = ctrl.prune_cfg
                    ptype = pc["type"]
                    if ptype == "gate_threshold":
                        tau = pc["taus"][layer_idx]
                        mask = (g_act.abs() >= tau).to(z.dtype)
                        z = z * mask
                    elif ptype == "gate_topk":
                        keep_k = pc["keep_k"]
                        vals = g_act.abs()
                        if keep_k < d_ff:
                            thresh = torch.kthvalue(vals, d_ff - keep_k, dim=-1, keepdim=True).values
                            z = z * (vals > thresh).to(z.dtype)
                    elif ptype == "swiglu_topk":
                        keep_k = pc["keep_k"]
                        vals = z.abs()
                        if keep_k < d_ff:
                            thresh = torch.kthvalue(vals, d_ff - keep_k, dim=-1, keepdim=True).values
                            z = z * (vals > thresh).to(z.dtype)
                    elif ptype == "block_gate_topk":
                        B = pc["block_size"]
                        keep_b = pc["keep_blocks"]
                        n_b = d_ff // B
                        if keep_b < n_b:
                            # Score each block by L2 norm of SiLU(gate)
                            g_blk = g_act.float().view(-1, n_b, B)
                            blk_score = g_blk.pow(2).sum(dim=-1)  # [n_tok, n_b]
                            thresh = torch.kthvalue(blk_score, n_b - keep_b, dim=-1, keepdim=True).values
                            bmask = (blk_score > thresh).unsqueeze(-1).expand(-1, -1, B).reshape(-1, d_ff).to(z.dtype)
                            z = z * bmask
                    elif ptype == "block_swiglu_topk":
                        B = pc["block_size"]
                        keep_b = pc["keep_blocks"]
                        n_b = d_ff // B
                        if keep_b < n_b:
                            z_blk = z.float().view(-1, n_b, B)
                            blk_score = z_blk.pow(2).sum(dim=-1)
                            thresh = torch.kthvalue(blk_score, n_b - keep_b, dim=-1, keepdim=True).values
                            bmask = (blk_score > thresh).unsqueeze(-1).expand(-1, -1, B).reshape(-1, d_ff).to(z.dtype)
                            z = z * bmask

                out_e = F.linear(z, self.down_proj[expert_idx])
                out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))

            if ctrl.mode == "profile" and gate_sample_buf:
                ctrl.gate_samples[layer_idx].append(torch.cat(gate_sample_buf))
                ctrl.swiglu_samples[layer_idx].append(torch.cat(swiglu_sample_buf))

            return final_hidden_states

        return instrumented_forward

    for l_idx, layer in enumerate(layers):
        layer.mlp.experts.forward = types.MethodType(make_experts_forward(l_idx), layer.mlp.experts)

    # =========================================================================
    # STEP 3: Baseline WikiText-2 PPL (Sanity Check) + Multi-Domain Profiling
    # =========================================================================
    print("\n[3/7] Running Baseline PPL check & Multi-Domain Full-Throttle Profiling...", flush=True)
    t0 = time.time()
    ctrl.mode = "normal"
    baseline_ppl_en = eval_ppl(test_en)
    baseline_ppl_code = eval_ppl(test_code)
    baseline_ppl_thai = eval_ppl(test_thai)
    print(
        f"  Baseline PPL -> WikiText-2 EN: {baseline_ppl_en:.4f} | Code: {baseline_ppl_code:.4f} | Thai: {baseline_ppl_thai:.4f} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    t0 = time.time()
    ctrl.mode = "profile"
    with torch.no_grad():
        for dom_name, dom_chunks in (("en", cal_en), ("code", cal_code), ("thai", cal_thai)):
            ctrl.current_domain = dom_name
            for ci, ch in enumerate(dom_chunks):
                _ = model(input_ids=ch.to("cuda:0"), use_cache=False)
            print(f"  Profiled domain '{dom_name}' ({len(dom_chunks) * SEQ_LEN} tokens) | elapsed={time.time()-t0:.1f}s", flush=True)
    ctrl.mode = "normal"

    # Compute exact per-layer thresholds from calibration gate samples
    sparsity_targets = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    gate_taus = {s: [] for s in sparsity_targets}
    swiglu_quantiles = {s: [] for s in sparsity_targets}
    for l_idx in range(num_layers):
        gs = torch.cat(ctrl.gate_samples[l_idx]).float()
        zs = torch.cat(ctrl.swiglu_samples[l_idx]).float()
        for s in sparsity_targets:
            gate_taus[s].append(float(torch.quantile(gs, s).item()))
            swiglu_quantiles[s].append(float(torch.quantile(zs, s).item()))
        # Free raw sample lists
        ctrl.gate_samples[l_idx] = []
        ctrl.swiglu_samples[l_idx] = []

    # Analyze Step 3 metrics: Routing, Inter-Expert Locality, Intra-Expert Sparsity
    def gini(arr):
        x = np.sort(np.asarray(arr, dtype=np.float64))
        n = len(x)
        if x.sum() == 0:
            return 0.0
        idx = np.arange(1, n + 1)
        return float((2 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1) / n)

    routing_summary = []
    intra_summary = []
    for l_idx in range(num_layers):
        tot_cnt = (
            ctrl.expert_counts["en"][l_idx]
            + ctrl.expert_counts["code"][l_idx]
            + ctrl.expert_counts["thai"][l_idx]
        ).numpy()
        s_cnt = np.sort(tot_cnt)[::-1]
        tot_sum = max(s_cnt.sum(), 1)
        top16 = float(s_cnt[:16].sum() / tot_sum)
        top32 = float(s_cnt[:32].sum() / tot_sum)
        top64 = float(s_cnt[:64].sum() / tot_sum)

        # Domain overlap (cosine similarity of expert frequency vectors across EN, Code, Thai)
        v_en = ctrl.expert_counts["en"][l_idx].float().numpy()
        v_cd = ctrl.expert_counts["code"][l_idx].float().numpy()
        v_th = ctrl.expert_counts["thai"][l_idx].float().numpy()
        cos_en_cd = float(np.dot(v_en, v_cd) / (np.linalg.norm(v_en) * np.linalg.norm(v_cd) + 1e-8))
        cos_en_th = float(np.dot(v_en, v_th) / (np.linalg.norm(v_en) * np.linalg.norm(v_th) + 1e-8))
        cos_cd_th = float(np.dot(v_cd, v_th) / (np.linalg.norm(v_cd) * np.linalg.norm(v_th) + 1e-8))

        # Sequence union rate & temporal reuse on EN chunks
        seq_all = torch.cat(ctrl.seq_selected["en"][l_idx], dim=0).numpy()  # [4096, 8]
        unions = {}
        for L_win in (64, 128, 256, 512, 1024):
            u_rates = []
            for start in range(0, len(seq_all) - L_win + 1, L_win):
                u_rates.append(len(np.unique(seq_all[start : start + L_win])) / num_experts)
            unions[str(L_win)] = float(np.mean(u_rates))

        # Temporal reuse: fraction of token t's 8 experts that appeared in token t-1, or last 8 tokens, or last 32 tokens
        reuse_1, reuse_8, reuse_32 = [], [], []
        for t in range(32, min(len(seq_all), 1024)):
            cur = set(seq_all[t].tolist())
            prev1 = set(seq_all[t - 1].tolist())
            prev8 = set(seq_all[t - 8 : t].reshape(-1).tolist())
            prev32 = set(seq_all[t - 32 : t].reshape(-1).tolist())
            reuse_1.append(len(cur & prev1) / top_k)
            reuse_8.append(len(cur & prev8) / top_k)
            reuse_32.append(len(cur & prev32) / top_k)

        # Inter-expert co-activation max conditional prob P(e_j | e_i)
        cm = ctrl.inter_expert_coact[l_idx].float().numpy()
        diag = np.diag(cm).copy()
        valid = diag >= 20
        cm_off = cm.copy()
        np.fill_diagonal(cm_off, 0.0)
        cond_probs = cm_off / np.maximum(diag[:, None], 1.0)
        max_cond = float(cond_probs[valid].max()) if valid.any() else 0.0
        top1_cond_mean = float(cond_probs[valid].max(axis=1).mean()) if valid.any() else 0.0
        # Expected random conditional prob for top-8 out of 256 is 7/255 = 0.0275

        routing_summary.append(
            {
                "layer": l_idx,
                "layer_type": layer_types[l_idx],
                "gini": round(gini(tot_cnt), 4),
                "top16_cov": round(top16, 4),
                "top32_cov": round(top32, 4),
                "top64_cov": round(top64, 4),
                "cos_en_code": round(cos_en_cd, 4),
                "cos_en_thai": round(cos_en_th, 4),
                "cos_code_thai": round(cos_cd_th, 4),
                "seq_union": {k: round(v, 4) for k, v in unions.items()},
                "reuse_t1": round(float(np.mean(reuse_1)), 4),
                "reuse_w8": round(float(np.mean(reuse_8)), 4),
                "reuse_w32": round(float(np.mean(reuse_32)), 4),
                "inter_expert_top1_cond_mean": round(top1_cond_mean, 4),
                "inter_expert_max_cond": round(max_cond, 4),
            }
        )

        # Intra-expert sparsity stats
        st = ctrl.layer_stats[l_idx]
        nc = max(st["n_calls"], 1)
        ec = max(st["energy_calls"], 1)
        etk = (st["energy_topk"] / ec).tolist()
        # Neuron-level static skew: across experts with >= 30 hits, what fraction of energy is in top 30% / 50% neurons?
        hits_l = ctrl.neuron_hits[l_idx].numpy()
        valid_e = np.where(hits_l >= 30)[0]
        if len(valid_e) > 0:
            en_e = ctrl.neuron_energy_sum[l_idx, valid_e].numpy()
            en_sorted = np.sort(en_e, axis=1)[:, ::-1]
            en_tot = np.maximum(en_sorted.sum(axis=1, keepdims=True), 1e-12)
            static_top30_energy = float((en_sorted[:, : int(d_ff * 0.30)].sum(axis=1) / en_tot[:, 0]).mean())
            static_top50_energy = float((en_sorted[:, : int(d_ff * 0.50)].sum(axis=1) / en_tot[:, 0]).mean())
            # Neuron Gini
            n_gini = float(np.mean([gini(en_e[i]) for i in range(len(valid_e))]))
            # Fraction of neurons ever active across all hits of an expert
            act_cnt = ctrl.neuron_active_cnt[l_idx, valid_e].numpy()
            ever_active = float((act_cnt > 0).mean())
            rare_neurons_lt5pct = float((act_cnt < 0.05 * hits_l[valid_e, None]).mean())
        else:
            static_top30_energy = static_top50_energy = n_gini = ever_active = rare_neurons_lt5pct = 0.0

        intra_summary.append(
            {
                "layer": l_idx,
                "layer_type": layer_types[l_idx],
                "gate_lt_001": round(st["gate_lt_001"] / nc, 4),
                "gate_lt_005": round(st["gate_lt_005"] / nc, 4),
                "gate_lt_01": round(st["gate_lt_01"] / nc, 4),
                "gate_lt_02": round(st["gate_lt_02"] / nc, 4),
                "swiglu_lt_001": round(st["swiglu_lt_001"] / nc, 4),
                "swiglu_lt_005": round(st["swiglu_lt_005"] / nc, 4),
                "swiglu_lt_01": round(st["swiglu_lt_01"] / nc, 4),
                "tau_gate_40": round(gate_taus[0.40][l_idx], 4),
                "tau_gate_60": round(gate_taus[0.60][l_idx], 4),
                "energy_top10": round(etk[0], 4),
                "energy_top20": round(etk[1], 4),
                "energy_top30": round(etk[2], 4),
                "energy_top40": round(etk[3], 4),
                "energy_top50": round(etk[4], 4),
                "energy_top60": round(etk[5], 4),
                "energy_top70": round(etk[6], 4),
                "static_top30_energy": round(static_top30_energy, 4),
                "static_top50_energy": round(static_top50_energy, 4),
                "neuron_gini": round(n_gini, 4),
                "ever_active_frac": round(ever_active, 4),
                "rare_neurons_lt5pct": round(rare_neurons_lt5pct, 4),
            }
        )

    # Print quick Phase 1 summary to stdout
    print("\n--- QUICK SUMMARY: INTER-EXPERT & INTRA-EXPERT (Mean across 40 layers) ---", flush=True)
    print(
        f"  Routing Gini={np.mean([x['gini'] for x in routing_summary]):.3f} | "
        f"Top32 cov={np.mean([x['top32_cov'] for x in routing_summary])*100:.1f}% | "
        f"Top64 cov={np.mean([x['top64_cov'] for x in routing_summary])*100:.1f}% | "
        f"SeqUnion@512={np.mean([x['seq_union']['512'] for x in routing_summary])*100:.1f}%",
        flush=True,
    )
    print(
        f"  Domain Cosine: EN-Code={np.mean([x['cos_en_code'] for x in routing_summary]):.3f} | "
        f"EN-Thai={np.mean([x['cos_en_thai'] for x in routing_summary]):.3f} | "
        f"Reuse t-1={np.mean([x['reuse_t1'] for x in routing_summary])*100:.1f}%, w8={np.mean([x['reuse_w8'] for x in routing_summary])*100:.1f}%, w32={np.mean([x['reuse_w32'] for x in routing_summary])*100:.1f}%",
        flush=True,
    )
    print(
        f"  Intra-Expert Energy: Top30%={np.mean([x['energy_top30'] for x in intra_summary])*100:.1f}% | "
        f"Top40%={np.mean([x['energy_top40'] for x in intra_summary])*100:.1f}% | "
        f"Top50%={np.mean([x['energy_top50'] for x in intra_summary])*100:.1f}% | "
        f"Static Top30%={np.mean([x['static_top30_energy'] for x in intra_summary])*100:.1f}% | "
        f"Neuron Gini={np.mean([x['neuron_gini'] for x in intra_summary]):.3f}",
        flush=True,
    )

    # =========================================================================
    # STEP 4: Exact WikiText-2 PPL vs Element-Wise Intra-Expert Sparsity Sweep
    # =========================================================================
    print("\n[4/7] Running Element-Wise Sparsity vs WikiText-2 PPL Sweep (0% -> 80%)...", flush=True)
    elem_ppl_results = {"baseline_en": baseline_ppl_en, "gate_threshold": [], "gate_topk": [], "swiglu_topk": []}

    ctrl.mode = "prune"
    for s in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        t1 = time.time()
        # 1) Gate static threshold (Method A - TEAL/CATS style)
        ctrl.prune_cfg = {"type": "gate_threshold", "taus": gate_taus[s]}
        ppl_gt = eval_ppl(test_en)
        delta_gt = (ppl_gt - baseline_ppl_en) / baseline_ppl_en * 100.0
        elem_ppl_results["gate_threshold"].append(
            {"sparsity": s, "ppl": round(ppl_gt, 4), "delta_pct": round(delta_gt, 3)}
        )

        # 2) Gate per-token Top-K (Method A - exact sparsity per token)
        keep_k = int(round(d_ff * (1.0 - s)))
        ctrl.prune_cfg = {"type": "gate_topk", "keep_k": keep_k}
        ppl_gk = eval_ppl(test_en)
        delta_gk = (ppl_gk - baseline_ppl_en) / baseline_ppl_en * 100.0
        elem_ppl_results["gate_topk"].append(
            {"sparsity": s, "keep_k": keep_k, "ppl": round(ppl_gk, 4), "delta_pct": round(delta_gk, 3)}
        )

        # 3) SwiGLU per-token Top-K (Method B oracle upper bound)
        ctrl.prune_cfg = {"type": "swiglu_topk", "keep_k": keep_k}
        ppl_zk = eval_ppl(test_en)
        delta_zk = (ppl_zk - baseline_ppl_en) / baseline_ppl_en * 100.0
        elem_ppl_results["swiglu_topk"].append(
            {"sparsity": s, "keep_k": keep_k, "ppl": round(ppl_zk, 4), "delta_pct": round(delta_zk, 3)}
        )

        print(
            f"  Sparsity {int(s*100):2d}% | Gate-Thresh PPL={ppl_gt:7.3f} ({delta_gt:+6.2f}%) | "
            f"Gate-TopK PPL={ppl_gk:7.3f} ({delta_gk:+6.2f}%) | "
            f"SwiGLU-TopK PPL={ppl_zk:7.3f} ({delta_zk:+6.2f}%) [{time.time()-t1:.1f}s]",
            flush=True,
        )
    ctrl.mode = "normal"

    # =========================================================================
    # STEP 5: Intra-Expert Co-Activation Structure & Null Baseline Comparison
    # =========================================================================
    print("\n[5/7] Analyzing Intra-Expert Neuron Co-Activation Correlations vs Shuffled Null Baseline...", flush=True)
    t0 = time.time()
    coact_analysis = []

    for l_idx in ctrl.deep_layers:
        # Pick top-24 most active experts in this layer
        hits_l = ctrl.neuron_hits[l_idx].numpy()
        top_e_ids = np.argsort(hits_l)[::-1][:24]

        real_off_cos, null_off_cos = [], []
        real_top10_cos, null_top10_cos = [], []
        real_spec_ratio, null_spec_ratio = [], []  # top-16 eigenvalues energy / total (effective concentration)
        real_eff_rank, null_eff_rank = [], []
        real_jaccard_top10, null_jaccard_top10 = [], []

        for e_id in top_e_ids:
            chunks_e = ctrl.deep_raw_acts[l_idx].get(int(e_id), [])
            if not chunks_e:
                continue
            M = torch.cat(chunks_e, dim=0).float()  # [N, 512]
            if M.shape[0] < 40:
                continue
            M = M.to("cuda:0")
            N = M.shape[0]

            # Normalize columns (each neuron vector across tokens) -> Cosine similarity between neurons
            # Subtract mean across tokens for Pearson correlation, and also raw cosine
            M_c = M - M.mean(dim=0, keepdim=True)
            col_norm = M_c.norm(dim=0, keepdim=True).clamp_min(1e-8)
            M_u = M_c / col_norm
            corr_real = (M_u.T @ M_u).clamp(-1.0, 1.0)
            corr_real.fill_diagonal_(0.0)

            # Null baseline: independently shuffle token order for each neuron (preserves marginal distribution!)
            rand_perm = torch.argsort(torch.rand(N, d_ff, device="cuda:0"), dim=0)
            M_null = torch.gather(M, 0, rand_perm)
            M_nc = M_null - M_null.mean(dim=0, keepdim=True)
            M_nu = M_nc / M_nc.norm(dim=0, keepdim=True).clamp_min(1e-8)
            corr_null = (M_nu.T @ M_nu).clamp(-1.0, 1.0)
            corr_null.fill_diagonal_(0.0)

            # Metrics on |Pearson corr| and top-10 neighbors per neuron
            real_off_cos.append(float(corr_real.abs().mean().item()))
            null_off_cos.append(float(corr_null.abs().mean().item()))

            top10_r = torch.topk(corr_real, k=10, dim=1).values.mean().item()
            top10_n = torch.topk(corr_null, k=10, dim=1).values.mean().item()
            real_top10_cos.append(float(top10_r))
            null_top10_cos.append(float(top10_n))

            # Spectral analysis of correlation matrix (with 1s on diagonal)
            C_r = corr_real + torch.eye(d_ff, device="cuda:0")
            C_n = corr_null + torch.eye(d_ff, device="cuda:0")
            eig_r = torch.linalg.eigvalsh(C_r).clamp_min(1e-8).flip(0)
            eig_n = torch.linalg.eigvalsh(C_n).clamp_min(1e-8).flip(0)
            p_r = eig_r / eig_r.sum()
            p_n = eig_n / eig_n.sum()
            real_spec_ratio.append(float(p_r[:16].sum().item()))
            null_spec_ratio.append(float(p_n[:16].sum().item()))
            real_eff_rank.append(float(torch.exp(-(p_r * torch.log(p_r)).sum()).item()))
            null_eff_rank.append(float(torch.exp(-(p_n * torch.log(p_n)).sum()).item()))

            # Binary Jaccard (top-40% active per token)
            k40 = int(d_ff * 0.40)
            th_r = torch.kthvalue(M, d_ff - k40, dim=-1, keepdim=True).values
            B_r = (M > th_r).float()
            inter_r = B_r.T @ B_r
            cnt_r = B_r.sum(dim=0)
            union_r = cnt_r[:, None] + cnt_r[None, :] - inter_r
            jac_r = (inter_r / union_r.clamp_min(1.0))
            jac_r.fill_diagonal_(0.0)

            th_n = torch.kthvalue(M_null, d_ff - k40, dim=-1, keepdim=True).values
            B_n = (M_null > th_n).float()
            inter_n = B_n.T @ B_n
            cnt_n = B_n.sum(dim=0)
            union_n = cnt_n[:, None] + cnt_n[None, :] - inter_n
            jac_n = (inter_n / union_n.clamp_min(1.0))
            jac_n.fill_diagonal_(0.0)

            real_jaccard_top10.append(float(torch.topk(jac_r, k=10, dim=1).values.mean().item()))
            null_jaccard_top10.append(float(torch.topk(jac_n, k=10, dim=1).values.mean().item()))

        entry = {
            "layer": l_idx,
            "layer_type": layer_types[l_idx],
            "n_experts_tested": len(real_off_cos),
            "mean_abs_pearson_real": round(float(np.mean(real_off_cos)), 4),
            "mean_abs_pearson_null": round(float(np.mean(null_off_cos)), 4),
            "top10_neighbor_pearson_real": round(float(np.mean(real_top10_cos)), 4),
            "top10_neighbor_pearson_null": round(float(np.mean(null_top10_cos)), 4),
            "top16_eig_energy_real": round(float(np.mean(real_spec_ratio)), 4),
            "top16_eig_energy_null": round(float(np.mean(null_spec_ratio)), 4),
            "effective_rank_real": round(float(np.mean(real_eff_rank)), 2),
            "effective_rank_null": round(float(np.mean(null_eff_rank)), 2),
            "top10_jaccard_real": round(float(np.mean(real_jaccard_top10)), 4),
            "top10_jaccard_null": round(float(np.mean(null_jaccard_top10)), 4),
        }
        coact_analysis.append(entry)
        print(
            f"  L{l_idx:02d} ({layer_types[l_idx][:6]}): Top10-Pearson Real={entry['top10_neighbor_pearson_real']:.3f} vs Null={entry['top10_neighbor_pearson_null']:.3f} | "
            f"Top16-Eig Real={entry['top16_eig_energy_real']*100:.1f}% vs Null={entry['top16_eig_energy_null']*100:.1f}% | "
            f"EffRank Real={entry['effective_rank_real']:.1f} vs Null={entry['effective_rank_null']:.1f} | "
            f"Top10-Jaccard Real={entry['top10_jaccard_real']:.3f} vs Null={entry['top10_jaccard_null']:.3f}",
            flush=True,
        )

    # =========================================================================
    # STEP 6: Phase 2 — Zero-Loss Permutation + Block-Level Grouping & PPL Test
    # =========================================================================
    print("\n[6/7] Building Co-Activation Groupings for ALL 40x256 Experts & Testing Block-Level Sparsity PPL...", flush=True)
    t0 = time.time()

    # First: measure block-level sparsity BEFORE any permutation (= Original / Random Ordering Baseline!)
    block_ppl_results = {}
    for B in (32, 64):
        n_b = d_ff // B
        block_ppl_results[f"B{B}_original"] = []
        ctrl.mode = "prune"
        for s in [0.25, 0.375, 0.50, 0.625]:
            keep_b = int(round(n_b * (1.0 - s)))
            ctrl.prune_cfg = {"type": "block_gate_topk", "block_size": B, "keep_blocks": keep_b}
            ppl_g = eval_ppl(test_en)
            ctrl.prune_cfg = {"type": "block_swiglu_topk", "block_size": B, "keep_blocks": keep_b}
            ppl_z = eval_ppl(test_en)
            block_ppl_results[f"B{B}_original"].append(
                {
                    "sparsity": s,
                    "keep_blocks": keep_b,
                    "total_blocks": n_b,
                    "gate_ppl": round(ppl_g, 4),
                    "gate_delta_pct": round((ppl_g - baseline_ppl_en) / baseline_ppl_en * 100.0, 3),
                    "swiglu_ppl": round(ppl_z, 4),
                    "swiglu_delta_pct": round((ppl_z - baseline_ppl_en) / baseline_ppl_en * 100.0, 3),
                }
            )
            print(
                f"  [ORIGINAL B={B:2d}] Sparsity {s*100:4.1f}% ({keep_b:2d}/{n_b:2d} blks) | "
                f"Gate PPL={ppl_g:7.3f} ({(ppl_g-baseline_ppl_en)/baseline_ppl_en*100:+6.2f}%) | "
                f"SwiGLU PPL={ppl_z:7.3f} ({(ppl_z-baseline_ppl_en)/baseline_ppl_en*100:+6.2f}%)",
                flush=True,
            )
    ctrl.mode = "normal"

    # Helper: compute greedy balanced co-activation permutation on GPU for a batch of experts
    @torch.no_grad()
    def compute_permutations_for_layer(l_idx: int, block_size: int):
        # Returns (freq_perms [256, 512], coact_perms [256, 512], spectral_perms [256, 512])
        C_m = ctrl.coact_mag[l_idx].to("cuda:0")  # [256, 512, 512]
        en_sum = ctrl.neuron_energy_sum[l_idx].to("cuda:0")  # [256, 512]

        # 1) Frequency/Energy sorted ordering (hot neurons first, cold neurons last)
        freq_perms = torch.argsort(en_sum, dim=1, descending=True)

        # Normalize C_m into cosine similarity matrix per expert
        diag = torch.diagonal(C_m, dim1=1, dim2=2).clamp_min(1e-8)  # [256, 512]
        denom = torch.sqrt(diag.unsqueeze(2) * diag.unsqueeze(1)).clamp_min(1e-8)
        sim_batch = (C_m / denom).clamp(-1.0, 1.0)  # [256, 512, 512]

        # 2) Spectral seriation (Fiedler vector of normalized Laplacian) - vectorized across all 256 experts!
        W_pos = sim_batch.clamp_min(0.0)
        W_pos[:, torch.arange(d_ff), torch.arange(d_ff)] = 0.0
        deg = W_pos.sum(dim=-1).clamp_min(1e-6)
        inv_sqrt_d = deg.rsqrt()
        L_sym = torch.eye(d_ff, device="cuda:0").unsqueeze(0) - (inv_sqrt_d.unsqueeze(2) * W_pos * inv_sqrt_d.unsqueeze(1))
        # eigh on [256, 512, 512] -> super fast on H200!
        _, eigvecs = torch.linalg.eigh(L_sym)
        fiedler = eigvecs[:, :, 1]  # second smallest eigenvector [256, 512]
        spectral_perms = torch.argsort(fiedler, dim=1)

        # 3) Greedy Balanced Co-Activation Packing (vectorized across all 256 experts simultaneously!)
        # Combines co-activation cosine similarity + energy priority for seed selection
        num_blocks = d_ff // block_size
        sim_work = sim_batch.clone()
        sim_work[:, torch.arange(d_ff), torch.arange(d_ff)] = -1e9
        avail = torch.ones(num_experts, d_ff, dtype=torch.bool, device="cuda:0")
        e_arange = torch.arange(num_experts, device="cuda:0")
        packed_cols = []
        # Seed priority: neuron energy (so hottest coherent modules pack into earliest blocks!)
        en_norm = en_sum / en_sum.max(dim=1, keepdim=True).values.clamp_min(1e-8)

        for _ in range(num_blocks):
            # Pick highest-energy available neuron as block seed
            seed_score = torch.where(avail, en_norm, torch.tensor(-1e9, device="cuda:0"))
            seed = torch.argmax(seed_score, dim=1)  # [256]
            avail[e_arange, seed] = False
            packed_cols.append(seed)
            # Accumulate similarity to current block members
            blk_sim = sim_work[e_arange, seed, :].clone()  # [256, 512]
            for _ in range(block_size - 1):
                masked_s = torch.where(avail, blk_sim, torch.tensor(-1e9, device="cuda:0"))
                nxt = torch.argmax(masked_s, dim=1)
                avail[e_arange, nxt] = False
                packed_cols.append(nxt)
                blk_sim = blk_sim + sim_work[e_arange, nxt, :]

        coact_perms = torch.stack(packed_cols, dim=1)  # [256, 512]
        return freq_perms.cpu(), coact_perms.cpu(), spectral_perms.cpu()

    # Measure intra-block energy concentration & hot-block cache hit rate across all 4 ordering methods on deep_layers
    grouping_quality = {}
    for B in (16, 32, 64, 128):
        n_b = d_ff // B
        metrics = {m: {"intra_sim": [], "top30_blk_energy": [], "top50_blk_energy": [], "dyn_top50_blk_energy": []} for m in ("original", "freq", "spectral", "coact_greedy")}
        for l_idx in ctrl.deep_layers:
            fp, cp, sp = compute_permutations_for_layer(l_idx, B)
            orig_p = torch.arange(d_ff).unsqueeze(0).expand(num_experts, -1)
            C_m = ctrl.coact_mag[l_idx].to("cuda:0")
            diag = torch.diagonal(C_m, dim1=1, dim2=2).clamp_min(1e-8)
            sim_b = (C_m / torch.sqrt(diag.unsqueeze(2) * diag.unsqueeze(1)).clamp_min(1e-8)).clamp(-1.0, 1.0)
            hits_l = ctrl.neuron_hits[l_idx].numpy()
            top_e = np.argsort(hits_l)[::-1][:24]

            for m_name, perm_mat in (("original", orig_p), ("freq", fp), ("spectral", sp), ("coact_greedy", cp)):
                for e_id in top_e:
                    chunks_e = ctrl.deep_raw_acts[l_idx].get(int(e_id), [])
                    if not chunks_e:
                        continue
                    M = torch.cat(chunks_e, dim=0).float().to("cuda:0")
                    if M.shape[0] < 40:
                        continue
                    p = perm_mat[e_id].to("cuda:0")
                    # 1) Mean intra-block pairwise cosine similarity
                    S_p = sim_b[e_id][p][:, p]
                    blk_sims = []
                    for b in range(n_b):
                        sub = S_p[b * B : (b + 1) * B, b * B : (b + 1) * B]
                        blk_sims.append((sub.sum().item() - B) / (B * (B - 1)))
                    metrics[m_name]["intra_sim"].append(float(np.mean(blk_sims)))

                    # 2) Static Hot-Block Cache Coverage (top 30% & 50% fixed blocks per expert)
                    M_sq = M[:, p].pow(2).view(-1, n_b, B).sum(dim=-1)  # [N, n_b]
                    blk_tot = M_sq.sum(dim=0)
                    blk_tot_s, _ = torch.sort(blk_tot, descending=True)
                    tot_e = blk_tot_s.sum().clamp_min(1e-12)
                    k30 = max(1, int(round(n_b * 0.30)))
                    k50 = max(1, int(round(n_b * 0.50)))
                    metrics[m_name]["top30_blk_energy"].append(float(blk_tot_s[:k30].sum().item() / tot_e.item()))
                    metrics[m_name]["top50_blk_energy"].append(float(blk_tot_s[:k50].sum().item() / tot_e.item()))

                    # 3) Dynamic per-token Top-50% blocks energy capture
                    tok_tot = M_sq.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    tok_s, _ = torch.sort(M_sq, dim=-1, descending=True)
                    metrics[m_name]["dyn_top50_blk_energy"].append(float((tok_s[:, :k50].sum(dim=-1) / tok_tot[:, 0]).mean().item()))

        grouping_quality[f"B{B}"] = {
            m: {k: round(float(np.mean(v)), 4) for k, v in d.items()} for m, d in metrics.items()
        }
        print(f"  [Grouping Quality B={B:3d}]", flush=True)
        for m in ("original", "freq", "spectral", "coact_greedy"):
            q = grouping_quality[f"B{B}"][m]
            print(
                f"    {m:13s} | IntraBlockCos={q['intra_sim']:.4f} | "
                f"StaticTop30%={q['top30_blk_energy']*100:5.1f}% | "
                f"StaticTop50%={q['top50_blk_energy']*100:5.1f}% | "
                f"DynTop50%={q['dyn_top50_blk_energy']*100:5.1f}%",
                flush=True,
            )

    # Helper to apply permutation & inverse permutation to ALL 40 layers in-place
    @torch.no_grad()
    def apply_layer_perms(perms_per_layer: list):
        for l_idx, layer in enumerate(layers):
            ex = layer.mlp.experts
            dev = ex.gate_up_proj.device
            p = perms_per_layer[l_idx].to(dev)  # [256, 512]
            e_idx = torch.arange(num_experts, device=dev).unsqueeze(1)
            # Permute gate rows [0..511], up rows [512..1023], and down cols [0..511]
            g_part = ex.gate_up_proj.data[:, :d_ff, :]
            u_part = ex.gate_up_proj.data[:, d_ff:, :]
            ex.gate_up_proj.data[:, :d_ff, :] = g_part[e_idx, p, :]
            ex.gate_up_proj.data[:, d_ff:, :] = u_part[e_idx, p, :]
            # down_proj: [256, 2048, 512]
            p_exp = p.unsqueeze(1).expand(-1, d_model, -1)
            ex.down_proj.data = torch.gather(ex.down_proj.data, dim=2, index=p_exp)

    def invert_perms(perms_per_layer: list):
        inv_list = []
        for p in perms_per_layer:
            inv = torch.argsort(p, dim=1)
            inv_list.append(inv)
        return inv_list

    # Compute permutations for ALL 40 layers (for B=64 and B=32)
    print("  Computing permutations across ALL 40 layers x 256 experts...", flush=True)
    t_perm = time.time()
    all_freq_perms = []
    all_coact64_perms = []
    all_coact32_perms = []
    for l_idx in range(num_layers):
        fp, cp64, _ = compute_permutations_for_layer(l_idx, 64)
        _, cp32, _ = compute_permutations_for_layer(l_idx, 32)
        all_freq_perms.append(fp)
        all_coact64_perms.append(cp64)
        all_coact32_perms.append(cp32)
    print(f"  Computed all 10,240 expert permutations in {time.time() - t_perm:.1f}s", flush=True)

    # ZERO-LOSS UNIT TEST on actual forward pass before & after permutation!
    with torch.no_grad():
        test_in = test_en[0][:, :64].to("cuda:0")
        logits_before = model(input_ids=test_in, use_cache=False).logits.float()

    # Apply Co-Activation B=64 Permutation to ENTIRE 40-layer model!
    apply_layer_perms(all_coact64_perms)

    with torch.no_grad():
        logits_after = model(input_ids=test_in, use_cache=False).logits.float()
        max_abs_diff = float((logits_before - logits_after).abs().max().item())
        mean_abs_diff = float((logits_before - logits_after).abs().mean().item())
    ppl_permuted_zero_prune = eval_ppl(test_en)
    print(
        f"  [ZERO-LOSS UNIT TEST] MaxAbsDiff={max_abs_diff:.6f} | MeanAbsDiff={mean_abs_diff:.6f} | "
        f"PPL before={baseline_ppl_en:.4f} vs after={ppl_permuted_zero_prune:.4f}",
        flush=True,
    )

    # Evaluate Block-Level Sparsity with Co-Activation B=64 Grouping!
    B = 64
    n_b = d_ff // B
    block_ppl_results["B64_coact_greedy"] = []
    ctrl.mode = "prune"
    for s in [0.25, 0.375, 0.50, 0.625]:
        keep_b = int(round(n_b * (1.0 - s)))
        ctrl.prune_cfg = {"type": "block_gate_topk", "block_size": B, "keep_blocks": keep_b}
        ppl_g = eval_ppl(test_en)
        ctrl.prune_cfg = {"type": "block_swiglu_topk", "block_size": B, "keep_blocks": keep_b}
        ppl_z = eval_ppl(test_en)
        block_ppl_results["B64_coact_greedy"].append(
            {
                "sparsity": s,
                "keep_blocks": keep_b,
                "total_blocks": n_b,
                "gate_ppl": round(ppl_g, 4),
                "gate_delta_pct": round((ppl_g - baseline_ppl_en) / baseline_ppl_en * 100.0, 3),
                "swiglu_ppl": round(ppl_z, 4),
                "swiglu_delta_pct": round((ppl_z - baseline_ppl_en) / baseline_ppl_en * 100.0, 3),
            }
        )
        print(
            f"  [COACT-GROUPED B=64] Sparsity {s*100:4.1f}% ({keep_b:2d}/{n_b:2d} blks) | "
            f"Gate PPL={ppl_g:7.3f} ({(ppl_g-baseline_ppl_en)/baseline_ppl_en*100:+6.2f}%) | "
            f"SwiGLU PPL={ppl_z:7.3f} ({(ppl_z-baseline_ppl_en)/baseline_ppl_en*100:+6.2f}%)",
            flush=True,
        )
    ctrl.mode = "normal"

    # Restore original ordering, then test Frequency-Sorted B=64 AND Co-Activation B=32!
    apply_layer_perms(invert_perms(all_coact64_perms))

    # Test Frequency-Sorted (works cleanly for both B=64 and B=32)
    apply_layer_perms(all_freq_perms)
    ctrl.mode = "prune"
    for B in (32, 64):
        n_b = d_ff // B
        block_ppl_results[f"B{B}_freq_sorted"] = []
        for s in [0.25, 0.375, 0.50, 0.625]:
            keep_b = int(round(n_b * (1.0 - s)))
            ctrl.prune_cfg = {"type": "block_gate_topk", "block_size": B, "keep_blocks": keep_b}
            ppl_g = eval_ppl(test_en)
            ctrl.prune_cfg = {"type": "block_swiglu_topk", "block_size": B, "keep_blocks": keep_b}
            ppl_z = eval_ppl(test_en)
            block_ppl_results[f"B{B}_freq_sorted"].append(
                {
                    "sparsity": s,
                    "keep_blocks": keep_b,
                    "total_blocks": n_b,
                    "gate_ppl": round(ppl_g, 4),
                    "gate_delta_pct": round((ppl_g - baseline_ppl_en) / baseline_ppl_en * 100.0, 3),
                    "swiglu_ppl": round(ppl_z, 4),
                    "swiglu_delta_pct": round((ppl_z - baseline_ppl_en) / baseline_ppl_en * 100.0, 3),
                }
            )
            print(
                f"  [FREQ-SORTED B={B:2d}] Sparsity {s*100:4.1f}% ({keep_b:2d}/{n_b:2d} blks) | "
                f"Gate PPL={ppl_g:7.3f} ({(ppl_g-baseline_ppl_en)/baseline_ppl_en*100:+6.2f}%) | "
                f"SwiGLU PPL={ppl_z:7.3f} ({(ppl_z-baseline_ppl_en)/baseline_ppl_en*100:+6.2f}%)",
                flush=True,
            )
    ctrl.mode = "normal"
    apply_layer_perms(invert_perms(all_freq_perms))

    # Test Co-Activation B=32 Grouping!
    apply_layer_perms(all_coact32_perms)
    B = 32
    n_b = d_ff // B
    block_ppl_results["B32_coact_greedy"] = []
    ctrl.mode = "prune"
    for s in [0.25, 0.375, 0.50, 0.625]:
        keep_b = int(round(n_b * (1.0 - s)))
        ctrl.prune_cfg = {"type": "block_gate_topk", "block_size": B, "keep_blocks": keep_b}
        ppl_g = eval_ppl(test_en)
        ctrl.prune_cfg = {"type": "block_swiglu_topk", "block_size": B, "keep_blocks": keep_b}
        ppl_z = eval_ppl(test_en)
        block_ppl_results["B32_coact_greedy"].append(
            {
                "sparsity": s,
                "keep_blocks": keep_b,
                "total_blocks": n_b,
                "gate_ppl": round(ppl_g, 4),
                "gate_delta_pct": round((ppl_g - baseline_ppl_en) / baseline_ppl_en * 100.0, 3),
                "swiglu_ppl": round(ppl_z, 4),
                "swiglu_delta_pct": round((ppl_z - baseline_ppl_en) / baseline_ppl_en * 100.0, 3),
            }
        )
        print(
            f"  [COACT-GROUPED B=32] Sparsity {s*100:4.1f}% ({keep_b:2d}/{n_b:2d} blks) | "
            f"Gate PPL={ppl_g:7.3f} ({(ppl_g-baseline_ppl_en)/baseline_ppl_en*100:+6.2f}%) | "
            f"SwiGLU PPL={ppl_z:7.3f} ({(ppl_z-baseline_ppl_en)/baseline_ppl_en*100:+6.2f}%)",
            flush=True,
        )
    ctrl.mode = "normal"
    apply_layer_perms(invert_perms(all_coact32_perms))

    # =========================================================================
    # STEP 7: Cross-Layer Lookahead Predictability Preview (Phase 4 Check)
    # =========================================================================
    print("\n[7/7] Measuring Cross-Layer Lookahead Predictability (h^{L-1} -> Layer L experts)...", flush=True)
    lookahead_results = []
    # Pairs: (0->1), (1->2), (2->3), (14->15), (15->16), (29->30), (30->31), (38->39)
    # Also 2-layer lookahead: (0->2), (1->3), (14->16), (29->31)
    pairs = [(0, 1), (1, 2), (2, 3), (14, 15), (15, 16), (29, 30), (30, 31), (38, 39), (14, 16), (29, 31)]

    for src_l, dst_l in pairs:
        X = torch.cat(ctrl.saved_h[src_l], dim=0).float()  # [7168, 2048]
        Y_idx = torch.cat(ctrl.saved_top_experts[dst_l], dim=0)  # [7168, 8]
        Y = F.one_hot(Y_idx, num_classes=num_experts).sum(dim=1).float().clamp(0, 1)  # [7168, 256]

        # Train/Test split (first 75% train, last 25% test — contiguous split to prevent leakage)
        n_tot = X.shape[0]
        n_tr = int(n_tot * 0.75)
        X_tr, X_te = X[:n_tr].to("cuda:0"), X[n_tr:].to("cuda:0")
        Y_tr, Y_te = Y[:n_tr].to("cuda:0"), Y[n_tr:].to("cuda:0")
        Y_idx_te = Y_idx[n_tr:].to("cuda:0")

        # Tiny Low-Rank MLP predictor (2048 -> 128 -> 256, ~295K params = <0.6 MB!)
        torch.manual_seed(42)
        probe = nn.Sequential(
            nn.Linear(d_model, 128, bias=False),
            nn.SiLU(),
            nn.Linear(128, num_experts, bias=True),
        ).to("cuda:0")
        opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-2)
        pos_w = torch.full((num_experts,), 12.0, device="cuda:0")
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        bs = 256
        probe.train()
        for ep in range(12):
            perm = torch.randperm(n_tr, device="cuda:0")
            for i in range(0, n_tr, bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss = loss_fn(probe(X_tr[idx]), Y_tr[idx])
                loss.backward()
                opt.step()

        probe.eval()
        with torch.no_grad():
            logits_te = probe(X_te)
            recalls = {}
            for K in (8, 16, 24, 32):
                pred_k = torch.topk(logits_te, k=K, dim=-1).indices  # [N_te, K]
                # Count how many of the 8 true experts are in pred_k
                hits = (pred_k.unsqueeze(2) == Y_idx_te.unsqueeze(1)).any(dim=1).float().mean().item()
                recalls[f"recall@{K}"] = round(hits, 4)

        res_p = {
            "src_layer": src_l,
            "dst_layer": dst_l,
            "gap": dst_l - src_l,
            "dst_type": layer_types[dst_l],
            **recalls,
        }
        lookahead_results.append(res_p)
        print(
            f"  L{src_l:02d} -> L{dst_l:02d} (gap={dst_l-src_l}, {layer_types[dst_l][:6]}): "
            f"R@8={recalls['recall@8']*100:5.1f}% | R@16={recalls['recall@16']*100:5.1f}% | "
            f"R@24={recalls['recall@24']*100:5.1f}% | R@32={recalls['recall@32']*100:5.1f}%",
            flush=True,
        )

    # Also test Cross-Layer Sub-Block Predictability (B=64, 8 blocks) on top active experts of L15, L30, L39!
    print("  Testing Cross-Layer Sub-Block Predictability (h^{L-1} -> Top-50% CoAct Blocks of Layer L)...", flush=True)
    subblock_pred_results = []
    for src_l, dst_l in ((14, 15), (29, 30), (38, 39)):
        X_prev = torch.cat(ctrl.saved_h[src_l], dim=0).float()  # [N_tot, 2048]
        X_cur = torch.cat(ctrl.saved_h[dst_l], dim=0).float()
        Y_idx_cur = torch.cat(ctrl.saved_top_experts[dst_l], dim=0)  # [N_tot, 8]
        ex = layers[dst_l].mlp.experts
        perm64 = all_coact64_perms[dst_l].to("cuda:0")
        hits_l = ctrl.neuron_hits[dst_l].numpy()
        top_e_list = np.argsort(hits_l)[::-1][:8]  # top 8 most active experts
        r4_list, r5_list, rand_r4 = [], [], 0.50
        for e_id in top_e_list:
            e_id = int(e_id)
            tok_mask = (Y_idx_cur == e_id).any(dim=1)
            idx_e = torch.where(tok_mask)[0]
            if len(idx_e) < 80:
                continue
            x_in_prev = X_prev[idx_e].to("cuda:0")
            x_in_cur = X_cur[idx_e].to("cuda:0", dtype=ex.gate_up_proj.dtype)
            with torch.no_grad():
                g, u = F.linear(x_in_cur, ex.gate_up_proj[e_id]).chunk(2, dim=-1)
                z = (ex.act_fn(g) * u).float()
                z_p = z[:, perm64[e_id]].pow(2).view(-1, 8, 64).sum(dim=-1)  # [M, 8]
                # Ground truth: top 4 of 8 blocks (50% sparsity)
                top4_gt = torch.topk(z_p, k=4, dim=-1).indices
                y_bin = torch.zeros_like(z_p)
                y_bin.scatter_(1, top4_gt, 1.0)
            m_tr = int(len(idx_e) * 0.75)
            torch.manual_seed(42)
            sb_probe = nn.Sequential(nn.Linear(d_model, 64, bias=False), nn.SiLU(), nn.Linear(64, 8)).to("cuda:0")
            opt_sb = torch.optim.AdamW(sb_probe.parameters(), lr=3e-3, weight_decay=1e-2)
            for _ in range(30):
                opt_sb.zero_grad()
                F.binary_cross_entropy_with_logits(sb_probe(x_in_prev[:m_tr]), y_bin[:m_tr]).backward()
                opt_sb.step()
            with torch.no_grad():
                pred_te = sb_probe(x_in_prev[m_tr:])
                gt_te = top4_gt[m_tr:]
                p4 = torch.topk(pred_te, k=4, dim=-1).indices
                p5 = torch.topk(pred_te, k=5, dim=-1).indices
                r4 = (p4.unsqueeze(2) == gt_te.unsqueeze(1)).any(dim=1).float().mean().item()
                r5 = (p5.unsqueeze(2) == gt_te.unsqueeze(1)).any(dim=1).float().mean().item()
                r4_list.append(r4)
                r5_list.append(r5)
        if r4_list:
            sb_res = {
                "src_layer": src_l,
                "dst_layer": dst_l,
                "n_experts": len(r4_list),
                "top4_block_recall@4": round(float(np.mean(r4_list)), 4),
                "top4_block_recall@5": round(float(np.mean(r5_list)), 4),
                "random_baseline_r@4": 0.50,
            }
            subblock_pred_results.append(sb_res)
            print(
                f"    SubBlock L{src_l:02d}->L{dst_l:02d} (B=64, 8 blks, {len(r4_list)} experts): "
                f"Recall@4={sb_res['top4_block_recall@4']*100:.1f}% (rand 50.0%) | Recall@5={sb_res['top4_block_recall@5']*100:.1f}%",
                flush=True,
            )

    # Save complete results JSON to Modal Volume and return it
    final_results = {
        "meta": {
            "model_id": MODEL_ID,
            "loader": loader_used,
            "gpu": torch.cuda.get_device_name(0),
            "vram_allocated_gb": round(vram_gb, 2),
            "num_layers": num_layers,
            "num_experts": num_experts,
            "top_k": top_k,
            "d_ff": d_ff,
            "d_model": d_model,
            "layer_types": layer_types,
            "cal_tokens": {"en": len(cal_en) * SEQ_LEN, "code": len(cal_code) * SEQ_LEN, "thai": len(cal_thai) * SEQ_LEN},
            "test_tokens": {"en": len(test_en) * SEQ_LEN, "code": len(test_code) * SEQ_LEN, "thai": len(test_thai) * SEQ_LEN},
            "total_runtime_sec": round(time.time() - t_start, 1),
        },
        "baseline_ppl": {
            "wikitext2_en": round(baseline_ppl_en, 4),
            "code": round(baseline_ppl_code, 4),
            "thai": round(baseline_ppl_thai, 4),
        },
        "zero_loss_permutation_test": {
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "ppl_before": round(baseline_ppl_en, 4),
            "ppl_after": round(ppl_permuted_zero_prune, 4),
        },
        "routing_summary": routing_summary,
        "intra_summary": intra_summary,
        "elementwise_sparsity_ppl": elem_ppl_results,
        "coactivation_vs_null": coact_analysis,
        "grouping_quality": grouping_quality,
        "block_sparsity_ppl": block_ppl_results,
        "lookahead_predictability": lookahead_results,
        "subblock_lookahead_predictability": subblock_pred_results,
    }

    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/qwen4_profile_results.json", "w") as f:
        json.dump(final_results, f, indent=2)
    vol.commit()

    print("\n" + "=" * 80, flush=True)
    print(f"COMPLETE! Total runtime: {time.time() - t_start:.1f}s. Saved to /vol/results/qwen4_profile_results.json", flush=True)
    print("=" * 80, flush=True)
    return final_results


@app.local_entrypoint()
def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
    res = run_full_profile.remote()
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_profile_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved full local copy to: {out_path}")
