"""SubMoE-Splice: Zero-Requantize Intra-Expert Row-Splicing & Hot-Protected Dynamic Gate-Skip."""

from .calibrator import build_coactivation_partners, compute_hot_cold_indices, verify_zero_loss_permutation
from .gguf_splicer import GGUFReader, TensorInfo, ZeroRequantRowSplicer
from .gguf_tensor_splicer import ZeroRequantTensorSplicer, select_boundary_moe_tensors
from .offload_engine import (
    HybridOffloadScheduler,
    HybridStepPlan,
    LFRUCoActCache,
    OffloadBudget,
    adaptive_topk_select,
    amdahl_roofline_speedup,
)
from .spliced_loader import SplicedLayerRunner, compute_effective_read_bpw

__all__ = [
    "TensorInfo",
    "GGUFReader",
    "ZeroRequantRowSplicer",
    "ZeroRequantTensorSplicer",
    "select_boundary_moe_tensors",
    "SplicedLayerRunner",
    "compute_effective_read_bpw",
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
