"""SubMoE-Splice: Zero-Requantize Intra-Expert Row-Splicing & Hot-Protected Dynamic Gate-Skip."""

from .calibrator import build_coactivation_partners, compute_hot_cold_indices, verify_zero_loss_permutation
from .gguf_splicer import GGUFReader, TensorInfo, ZeroRequantRowSplicer
from .offload_engine import (
    HybridOffloadScheduler,
    HybridStepPlan,
    LFRUCoActCache,
    OffloadBudget,
    adaptive_topk_select,
    amdahl_roofline_speedup,
)

__all__ = [
    "TensorInfo",
    "GGUFReader",
    "ZeroRequantRowSplicer",
    "OffloadBudget",
    "LFRUCoActCache",
    "HybridOffloadScheduler",
    "HybridStepPlan",
    "adaptive_topk_select",
    "amdahl_roofline_speedup",
    "compute_hot_cold_indices",
    "verify_zero_loss_permutation",
    "build_coactivation_partners",
]
