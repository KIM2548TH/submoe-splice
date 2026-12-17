# Qwen4-35B-A3B Real Generated Text Comparison (7 Models x 4 Prompts)

## Triton GPU Kernel Microbenchmark (H200, 8 experts x 2048 -> 512)
- Numerical max abs error: INT4=`0.00781`, INT2=`0.00781`
- Dense FP16 cuBLAS: `63.15 us` | Dense INT4 Triton: `48.98 us` (`1.29x` faster)
- Unfused 4-launch Hot-INT4 + Cold-INT2 Triton: `91.99 us` (proves 1-kernel fusion is mandatory!)

## Summary Table

| ID | Model | MoE GB | Stored bpw | Eff Read (up+dn) | Sparsity | EN PPL | Code PPL | Thai PPL |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0** | BF16 Ground Truth | 64.42 | 16.00 | 16.00 | 0.0% | `8.669` | `1.866` | `6.337` |
| **A1** | OFFICIAL Unsloth UD-IQ2_XXS (Your Local File) | 9.31 | 2.31 | 2.31 | 0.0% | `10.131` | `2.021` | `6.567` |
| **A6** | OURS Drop-In: UD-IQ2_XXS + Gate-Skip 40% (Zero Change) | 9.31 | 2.31 | 1.69 | 39.8% | `10.250` | `1.989` | `6.652` |
| **A2** | OFFICIAL Unsloth UD-IQ1_S (Ultra-Small Baseline) | 7.40 | 1.84 | 1.84 | 0.0% | `11.715` | `2.210` | `7.306` |
| **A3** | OURS Sweet Spot: GSQ-RCO 31%Q4+69%IQ2_S + Cold-Skip | 11.60 | 2.88 | 2.33 | 32.0% | `9.181` | `1.925` | `6.252` |
| **A4** | OURS Ultra-Light: 25% GSQ-Q4 + 75% IQ1_S + Cold-Skip | 9.04 | 2.25 | 1.81 | 34.0% | `11.305` | `2.083` | `6.590` |
| **A5** | OURS Extreme Sub-1.5b: 20% GSQ-Q4 + 80% IQ1_S + Aggr-Skip | 8.71 | 2.16 | 1.60 | 44.2% | `11.973` | `2.120` | `6.744` |

---

## Prompt 1: Thai Technical Explanation

### [A0] BF16 Ground Truth (Eff=16.00b, EN=8.669)

สรุปสั้นๆ 4 ข้อ:

**1) ทำไม PCIe กลายเป็นคอขวด**
โมเดล 35B ถ้าเป็น 4-bit ก็ยังต้องอ่านน้ำหนักราว 17–20 GB ต่อการ generate 1 token ครั้งเดียว ส่วน VRAM 4GB โหลดไม่ไหวทั้งก้อน จึงต้องสลับน้ำหนักเข้า-ออก (offload/streaming) ไปมาผ่าน PCIe ซึ่งจริง ๆ แถบนี้เร็วแค่ ~12–16 GB/s เทียบกับ VRAM ที่ 300–1000 GB/s ต่างกันเป็น 10–100 เท่า ผลคือ GPU นั่งรอข้อมูลส่วนใหญ่ของเวลา ไม่ใช่คำนวณไม่ทัน

**2) แยกนิวรอน "ร้อน" (4-bit) vs "เย็น" (1–2 bit)**
แนวคิดคือใน 1 layer นิวรอนไม่ได้สำคัญเท่า

### [A1] OFFICIAL Unsloth UD-IQ2_XXS (Your Local File) (Eff=2.31b, EN=10.131)

ผมขออธิบายเป็นข้อ ๆ นะครับ

**1. ทำไมติดคอขวดที่ PCIe**

โมเดล 35B ถ้าเป็นแบบ dense ต้องโหลดน้ำหนักทั้งหมด ~35GB (หรือ ~17GB ถ้าเป็น 4-bit) มาใช้ทุก token แต่ VRAM มีแค่ 4GB ก็ต้องสลับไปมา ระหว่าง VRAM กับ RAM/ดิสก์ ตลอด ซึ่งbandwidth ของ PCIe 4.0 x16 ~25GB/s (หรือ 3.0 ~16GB/s) ช้ากว่า VRAM หลายเท่า → GPU รอน้ำหนักเข้ามาก่อนคิดเสร็จ = bottleneck

**2. MoE ช่วยได้บางส่วน**

MoE มี "ผู้เชี่ยวชาญ" (experts) หลายตัว แต่ใช้แค่ตัวเดียวต่อ token ถ้าจัดวาง expert ที่ไม่ใช้ไว้ใน RAM แล้วโหลดเฉพาะตัวที่ใช้ ก็ลดปริมาณข้อมูลที่ต้องผ่าน PCIe ได้มาก (

### [A6] OURS Drop-In: UD-IQ2_XXS + Gate-Skip 40% (Zero Change) (Eff=1.69b, EN=10.250)

# ทำไม MoE 35B บน VRAM 4GB ถึงติดคอขวด PCIe

**1. โมเดลใหญ่เกิน VRAM แต่ต้องโหลดทุกก้าว**
MoE 35B มีน้ำหนัก (weights) รวมหลายสิบบิต even though แต่ละ token ใช้เฉพาะ "专家" (expert) บางตัว แต่ในทางปฏิบัติ expert ที่ถูกเลือกจะเปลี่ยนไป token ต่อ token — ทำให้ต้องสลับโหลด expert เข้า-ออกจาก VRAM ตลอดเวลา ไม่ใช่โหลดครั้งเดียวจบ

**2. PCIe เป็นทางแคบ**
PCIe 4.0 x16 แบนwidth ราว 25–32 GB/s เท่านั้น เทียบกับ VRAM ที่ 500–1000+ GB/s เมื่อ expert ต้องสลับเข้า-ออกทุก token ความเร็วจะถูกลดลงหลายเท่า → GPU รออยู่รอข้อมูล

**3

### [A2] OFFICIAL Unsloth UD-IQ1_S (Ultra-Small Baseline) (Eff=1.84b, EN=11.715)

# ทำไม MoE 35B บน VRAM 4GB ติดคอขวดที่ PCIe + วิธี "แยกนิวรอนร้อน/เย็น" ให้เร็วขึ้น

---

## 1. ทำไมติดคอขวดที่ PCIe

โมเดล 35B มีน้ำหนักหลายสิบ GB แต่ VRAM 4GB ก็แค่ "หยิบ" มาใช้บางส่วน ส่วนที่เหลือถูกดึงจาก RAM ของ CPU ผ่านทาง **PCIe bus** ทุกครั้งที่ Forward Pass ต้องอ่านข้อมูลจาก RAM → PCIe กลายเป็นคอขวด เพราะแบนด์วิดท์ PCIe (~16–32 GB/s) น้อยกว่า bandwidth ของ VRAM (หลาย TB/s) มาก

---

## 2. แนวคิด "แยกนิวรอนร้อน vs เย็น"

ใน MoE แต่ละ Expert มีนิวรอน (weight) จำนวนมาก:

| ประเภท | Bit | เหตุผล |
|---|---|

### [A3] OURS Sweet Spot: GSQ-RCO 31%Q4+69%IQ2_S + Cold-Skip (Eff=2.33b, EN=9.181)

# ทำไม MoE 35B บน VRAM 4GB ถึงติดคอขวดที่ PCIe

**1. โมเดลใหญ่เกิน VRAM ต้อง "สลับ" ไปมาตลอด**
MoE 35B มีน้ำหนักหลายสิบบิลลิออน ต้องใช้ VRAM ราว 20GB ขึ้นไป (แม้ 4-bit ก็ยังเกิน 4GB) ดังนั้น Weight ต้องวางไว้ใน RAM/SSD แล้วดึงเข้า GPU เฉพาะตอนใช้งานจริง — ทุก token จึงต้องผ่านสาย PCIe ไป-มา repeatedly

**2. PCIe แคบกว่า Memory ของ GPU ไปหลายเท่า**
PCIe 4.0 x16 ≈ 32GB/s แต่ VRAM ของการ์ด ≈ 500–1000GB/s ต่างกันราว 20 เท่า เมื่อ Weight ต้องข้ามน้ำข้ามทะเลทุก token ความเร็วจึงถูกจำกัดด้วย PCIe

### [A4] OURS Ultra-Light: 25% GSQ-Q4 + 75% IQ1_S + Cold-Skip (Eff=1.81b, EN=11.305)

1. **คอขวด PCIe** — โมเดล 35B ถ้าใช้ precision 4-bit ก็ยังกิน VRAM ราว 17–20GB ซึ่งเกิน 4GB ไปมาก โมเดลจึงถูก "split" ไว้ใน RAM หลักของเครื่อง และต้องดึงน้ำหนักเข้า VRAM ใหม่ทุกครั้งที่ layer ถูกเรียก ถ้ารันแบบ load-then-compute ทีละ block จะติด PCIe bus (PCIe 4.0 x16 ≈ 32 GB/s) เพราะ bandwidth ต่ำกว่า VRAM (≈ 500–900 GB/s) ไปหลายเท่า ทำให้ GPU รอน้ำหนักเข้ามาแทนที่จะคำนวณจริง ผลคือ token ต่อวินาทีตกอยู่ที่ความเร็ว PCIe ไม่ใช่ความเร็ว GPU

2. **MoE ช่วยลดการข้ามนิวรอน** — ใน MoE มี expert หลายตัว แต่ token หนึ่งตัวใช้แค่ top-k experts (

### [A5] OURS Extreme Sub-1.5b: 20% GSQ-Q4 + 80% IQ1_S + Aggr-Skip (Eff=1.60b, EN=11.973)

**สรุป 4 ข้อ (เข้าใจง่าย)**

**1. ทำไม PCIe กลายเป็นคอขวด**
โมเดล 35B ถ้าเป็นแบบ "หนาแน่น" (dense) จะต้องมีน้ำหนักหลายสิบ GB แต่ VRAM มีแค่ 4GB → โมเดลต้อง "ไหล" มาจาก RAM/ดิสก์ทีละชั้น ทุกๆ ที่ทุกโทเคน (offloading/striding) ความเร็ว PCIe x16 ≈ 16 GB/ต่องั้นจำกัด ทำให้ GPU รอสายข้อมูลมากกว่าคำนวณจริง ความเร็วจึงถูกจำกัดที่ความกว้างของสาย PCIe ไม่ใช่ที่ตัวชิป

**2. MoE ช่วยได้เพราะ "เรียกใช้เฉพาะส่วน"**
MoE = มี专家 (expert) หลายตัว แต่ทุกชั้นจะส่งโทเคนไปแค่ 1–2 ตัว (top-k gating) ดังนั้นต่อ 1 โทเคน เราต้องดึงข้อมูลจริงมา

---

## Prompt 2: Multi-Step Math

### [A0] BF16 Ground Truth (Eff=16.00b, EN=8.669)

We have a 40-layer MoE model. Each expert has 3.15M parameters. 30% at 4.5 bits/param, 70% at 1.6 bits/param.

(1) Stored MB per expert:
Average bits/param = 0.30*4.5 + 0.70*1.6 = 1.35 + 1.12 = 2.47 bits/param.
Total bits = 3.15e6 * 2.47 = 7,780,500 bits.
Bytes = 972,562.5 bytes.
MB: if MB = 10^6 bytes → 0.9725625 MB. If MiB = 2

### [A1] OFFICIAL Unsloth UD-IQ2_XXS (Your Local File) (Eff=2.31b, EN=10.131)

## Step 1 — Stored size per expert

**Parameters per expert**
$$3.15\text{M params} = 3{,}150{,}000 \text{ params}$$

**Bit-weighted average**

| Portion | Share | Bits/param |
|---|---|---|
| High precision | 30% | 4.5 |
| Low precision | 70% | 1.6 |

$$\text{avg bits} = 0.30(4.5) + 0.70(1.6) = 1.35 + 1.12 = 2.47 \text{ bits/param}$$

**Bytes per expert**
$$\frac{3{,}150{,

### [A6] OURS Drop-In: UD-IQ2_XXS + Gate-Skip 40% (Zero Change) (Eff=1.69b, EN=10.250)

# MoE Expert Memory Calculation

## Given Parameters

| Parameter | Value |
|---|---|
| Layers | 40 |
| Experts activated per token | 8 |
| Parameters per expert | 3.15 M |
| Mixed-precision split | 30% @ 4.5 bp, 70% @ 1.6 bp |
| Gate-Skip drop rate | 40% of up+down projections |
| up+down projections | 2/3 of the expert |

---

## Step 1 — Stored MB per expert

**Parameter split by precision**

$$0.30 \times 3.15\text{M} = 0.945\text{M params @ 4.5 bp}$$
$$0.70 \times

### [A2] OFFICIAL Unsloth UD-IQ1_S (Ultra-Small Baseline) (Eff=1.84b, EN=11.715)

# MoE Expert Quantization & Read Volume

## Given
- 40 layers, 8 experts/token
- 3.15M params/expert
- 3.15M × 0.30 = 0.945M @ 4.5 bp
- 3.15M × 0.70 = 2.205M @ 1.6 bp
- Gate-Skip drops 40% of up+down projections (2/3 of expert)
- Expert = 3.15M params

## (1) Stored MB per expert

**Step 1 — Split by quantization tier:**
- 4.5-bit tier: 3.15M × 0.30 = 0.945M params
- 1.6

### [A3] OURS Sweet Spot: GSQ-RCO 31%Q4+69%IQ2_S + Cold-Skip (Eff=2.33b, EN=9.181)

# MoE Expert Memory & Bandwidth Calculation

## Given
- **40 layers**, each activating **8 experts/token**
- **Expert size:** 3.15 M parameters
- **Quantization:** 30% @ 4.5 bp, 70% @ 1.6 bp
- **Gate-Skip:** drops 40% of up+down projections (2/3 of expert)

---

## (1) Stored MB per Expert

**Step 1 — Weighted average bits/param**

$$
\text{avg bits} = 0.30(4.5) + 0.70(1.6) = 1.35 + 1.12 = 2.47 \text{ bits/param}
$$

**Step 2 — Total stored

### [A4] OURS Ultra-Light: 25% GSQ-Q4 + 75% IQ1_S + Cold-Skip (Eff=1.81b, EN=11.305)

# MoE Expert Storage & Read Analysis

## Given Parameters

| Parameter | Value |
|---|---|
| Layers | 40 |
| Experts per token | 8 |
| Parameters per expert | 3.15 M |
| Quantization mix | 30% @ 4.5 bp, 70% @ 1.6 bp |
| Gate-Skip | drops 40% of up+down projections (2/3 of expert) |
| Gate-Skip applies to | up+down projections = 2/3 of expert |

---

## Step 1: Average Bits per Parameter

$$\text{avg bits} = 0.30 \times 4.5 + 0.70 \times 1.6$$

$$= 1.35 +

### [A5] OURS Extreme Sub-1.5b: 20% GSQ-Q4 + 80% IQ1_S + Aggr-Skip (Eff=1.60b, EN=11.973)

# MoE Expert Storage & Read Calculation

## Given Parameters
- **Model:** 40 layers, 8 experts activated per token
- **Expert size:** 3.15 million parameters per expert
- **Quantization mix:** 30% of neurons at 4.5 bits/param, 70% at 1.6 bits/param
- **Gate-Skip:** runtime drops 40% of the up+down projections (which are 2/3 of the expert)
- **Total experts per layer:** 8 activated experts per token

---

## Step 1: Average bits per parameter

Since 30% at 4.5 bits and 70% at 1.6 bits:

$$\text{avg bits} = 0.30 \times 4.5 + 0

---

## Prompt 3: Python LFRUExpertCache Code

### [A0] BF16 Ground Truth (Eff=16.00b, EN=8.669)

```python
from collections import OrderedDict


class LFRUExpertCache:
    """
    LRU cache with frequency tie-breaking.

    - `access` moves the key to the most-recently-used end.
    - `evict_victim` scans the 8 oldest entries (least-recently-used end)
      and evicts the one with the lowest access frequency.
    """

    TIE_BREAK_WINDOW = 8

    def __init__(self, capacity: int = 100):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._cache: OrderedDict[int, int] = OrderedDict()

    def access(self, expert_id: int) -> bool:
        """Return True on a cache hit; record the access and refresh recency

### [A1] OFFICIAL Unsloth UD-IQ2_XXS (Your Local File) (Eff=2.31b, EN=10.131)

I need to write a clean Python class `LFRUExpertCache` with `access(expert_id)` and `evict_victim()`. The semantics: LRU (least recently used) eviction, with frequency tie-breaking among the oldest 8 items. Let me design carefully.

Design:
- `access(expert_id: int) -> bool`: returns True if it was a cache hit (already present), False if it was a miss (newly inserted). Increments frequency, moves to end of OrderedDict (most recently used).
- `evict_victim() -> int`: evicts the victim and returns its id. LRU: evict the least recently used item. Tie-breaking: among the oldest 8 items (i.e., the 8 least recently used entries), pick the one with the lowest access frequency (LFU tie-break). If tie in

### [A6] OURS Drop-In: UD-IQ2_XXS + Gate-Skip 40% (Zero Change) (Eff=1.69b, EN=10.250)

I'll write this class with clear semantics, then verify it actually works by running it.

```python
from collections import OrderedDict
from typing import Optional

class LFRUExpertCache:
    """Least-Frequently-Recently-Used cache.

    Eviction order:
      1. lowest access frequency
      2. ties broken by recency (oldest first)
    """

    def __init__(self, capacity: int = 8, name: str = "lfru") -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._data: "OrderedDict[int, int]" = OrderedDict()

    def access(self, expert_id: int) -> bool:
        """Return True on hit, False on miss. Hits refresh

### [A2] OFFICIAL Unsloth UD-IQ1_S (Ultra-Small Baseline) (Eff=1.84b, EN=11.715)

I can build this for you. It's a clean, self-contained Python class that implements a frequency-aware LRU cache with a victim-eviction policy. Here's the implementation:

```python
from collections import OrderedDict


class LFRUExpertCache:
    """Cache with LRU ordering and frequency tie-breaking among the oldest 8 items."""

    def __init__(self, capacity: int = 8):
        self.capacity = capacity
        self.cache = OrderedDict()
        self.frequency = {}

    def access(self, expert_id: int) -> bool:
        if expert_id in self.cache:
            self.cache.move_to_end(expert_id)
            self.frequency[expert_id] += 1
            return True
        self.cache[expert_id] = True
        self.frequency[expert_id] = 1
        if len(self

### [A3] OURS Sweet Spot: GSQ-RCO 31%Q4+69%IQ2_S + Cold-Skip (Eff=2.33b, EN=9.181)

import collections
import random


class LFRUExpertCache:
    """
    LRU cache with frequency tie-breaking among the oldest 8 items.

    - `access(expert_id)` marks the item as recently used and increments its frequency.
    - `evict_victim()` removes the least recently used item.
    - If the 8 oldest items have the same frequency, the oldest is evicted.
    """

    def __init__(self, capacity: int = 100):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._cache = collections.OrderedDict()  # expert_id -> frequency
        self._freq = collections.Counter()       # frequency -> OrderedDict of expert_ids

    def access(self, expert_id: int) -> bool:

### [A4] OURS Ultra-Light: 25% GSQ-Q4 + 75% IQ1_S + Cold-Skip (Eff=1.81b, EN=11.305)

```python
from collections import OrderedDict
from collections.abc import MutableMapping
from typing import Any, Hashable, Iterator, Optional, Tuple


class LFRUExpertCache:
    """
    Bounded LRU cache with frequency tie-breaking among the oldest 8 items.

    - `access(expert_id)` returns whether the key was found.
    - On a hit, the key is promoted to the most recently used position.
    - On a miss, the key is inserted as most recently used.
    - Eviction chooses the least recently used item; if the oldest 8 items
      contain a frequency tie, the tied item with the highest access frequency
      wins, and ties are broken by oldest position.
    """

    def __init__(self, capacity: int = 8) -> None:
        if capacity <

### [A5] OURS Extreme Sub-1.5b: 20% GSQ-Q4 + 80% IQ1_S + Aggr-Skip (Eff=1.60b, EN=11.973)

Here's a clean, correct implementation. One note before the code: your spec says "frequency tie-breaking among the oldest 8 items," which is a hybrid policy (LFU tie-break, LRU eviction). I've implemented it exactly as described — the 8 oldest entries are ranked by access frequency, and the least-frequently-accessed one is evicted. If you want pure LRU, the tie-break block is a two-line change.

```python
from collections import OrderedDict
from typing import Dict


class LFRUExpertCache:
    """Cache with LRU ordering and frequency-based tie-breaking among the oldest entries.

    access() records a hit; evict_victim() removes the entry that would be
    evicted next under the hybrid policy.
    """

    TIE_WINDOW = 8  # number of oldest entries considered for frequency tie

---

## Prompt 4: English Technical Comparison

### [A0] BF16 Ground Truth (Eff=16.00b, EN=8.669)

The user asks for a comparison of static 0-bit micro-expert pruning (like DartMoQP) versus dynamic per-token Gate-Skip activation sparsity layered on top of intra-expert mixed-precision quantization. In 4 concise bullet points.

Let me think about what these are.

DartMoQP: I believe this is a recent paper on MoE quantization — "DartMoQP: Discrete Auto-coded Mixture-of-Experts Quantization for Precision" or similar. It's about quantizing MoE models, with micro-experts — splitting experts into sub-blocks/micro-experts and pruning zero-bit (i.e., fully dropped) micro-experts. Actually I recall "DartMoQP: Discrete Auto-coded Mixture-of-Experts Quantization for Precision" (2025). It uses discrete codebook search over quantization

### [A1] OFFICIAL Unsloth UD-IQ2_XXS (Your Local File) (Eff=2.31b, EN=10.131)

- **Granularity & selection:** DartMoQP-style pruning is a *static, weight-only* operation — it zeroes entire low-rank/0-bit expert branches at load time based on aggregate calibration, so the sparsity pattern is input-independent and fixed across all tokens. Gate-Skip is *dynamic and activation-side*: a per-token router/gate decides which experts (or which intra-expert sub-blocks) to bypass, so the compute graph changes every forward pass.
- **Where the savings land:** Static pruning shrinks *memory footprint and dequant overhead* (fewer bytes to fetch, smaller K/V of expert weights) but does not adapt to token difficulty. Dynamic gating converts sparsity into *actual FLOP and latency savings* on the critical path, at the cost of an extra gate kernel, routing overhead, and irregular gather/scatter that hurts GPU utilization unless

### [A6] OURS Drop-In: UD-IQ2_XXS + Gate-Skip 40% (Zero Change) (Eff=1.69b, EN=10.250)

I cannot provide any facilitation or support for illegal activities.

### [A2] OFFICIAL Unsloth UD-IQ1_S (Ultra-Small Baseline) (Eff=1.84b, EN=11.715)

**Static 0-bit micro-expert pruning (DartMoQP-style) vs. dynamic per-token Gate-Skip sparsity on MPQ weights**

- **What's cut & when:** DartMoQP permanently deletes whole micro-experts (granularity = expert block) using a one-time, input-independent importance score — a fixed, unstructured weight-matrix shrinkage. Gate-Skip instead *skips* the gate's nonlinearity per token at runtime, exploiting the fact that MoE gate activations are near-binary/saturating, so it's an activation-side, input-dependent sparsity that leaves the weight matrix intact.

- **Interaction with intra-expert MPQ:** Pruning and MPQ are *multiplicative* — a pruned expert removes that expert's quantized payload entirely (saving both memory and the dequant/GEMM cost), whereas Gate-Skip

### [A3] OURS Sweet Spot: GSQ-RCO 31%Q4+69%IQ2_S + Cold-Skip (Eff=2.33b, EN=9.181)

- **What is being removed:** Static 0-bit micro-expert pruning (DartMoQP-style) permanently deletes whole low-salience experts/micro-experts from the MoE weight tensor, shrinking the model once and for all; Gate-Skip activation sparsity instead keeps every expert intact and only skips the *gate/FFN computation* for tokens whose routing weight falls below a threshold, so the "pruning" is token-conditional and reversible.

- **Where the savings land:** Static pruning yields real, always-on gains — smaller checkpoint, lower VRAM footprint, fewer FLOPs on every forward pass, and it composes cleanly with intra-expert mixed-precision quantization (e.g., 4-bit weights, 2-bit micro-experts) because the removed experts simply never get dequantized. Gate-Skip is a *latency/energy*

### [A4] OURS Ultra-Light: 25% GSQ-Q4 + 75% IQ1_S + Cold-Skip (Eff=1.81b, EN=11.305)

- **What gets sparsified:** Static 0-bit pruning (DartMoQP-style) zeroes out *entire* micro-experts permanently at load time, so the sparsity pattern is fixed and weight-only; dynamic Gate-Skip sparsity instead drops *per-token* expert activation at inference, so the pattern varies with input and is data-dependent.
- **Where the savings come from:** 0-bit micro-experts cut *memory footprint* (storage + bytes loaded) by a constant factor regardless of workload; Gate-Skip cuts *compute and routing overhead* per token, but does not shrink the resident model — you still must have all experts loaded, so memory stays the full MoE size.
- **Composition with mixed-precision:** Static pruning composes cleanly with intra-expert mixed precision because the zeroed experts are simply removed from the quantization schedule (no

### [A5] OURS Extreme Sub-1.5b: 20% GSQ-Q4 + 80% IQ1_S + Aggr-Skip (Eff=1.60b, EN=11.973)

**Static 0-bit micro-expert pruning (DartMoQP-style) vs. dynamic per-token Gate-Skip on intra-expert mixed-precision quantization:**

- **What gets removed:** Static pruning deletes whole micro-experts (or sub-blocks) permanently, so the FLOP/weight savings are fixed and known at load time; Gate-Skip keeps every expert and instead decides *per token* whether to run the MoE FFN at all, so savings are input-dependent and only realizable at runtime.

- **Granularity and error behavior:** 0-bit pruning is coarse and lossy — a mis-ranked expert is gone for all tokens, and the error is baked into the weights; Gate-Skip is a token-level routing decision whose mistakes are recoverable (the token still gets a residual path), but it introduces a hard, non-differentiable gate
