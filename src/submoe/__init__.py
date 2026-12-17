"""SubMoE-Splice: Zero-Requantize Intra-Expert Row-Splicing & Hot-Protected Dynamic Gate-Skip for MoE LLMs."""

__version__ = "0.1.0"

from .gguf_splicer import GGUFReader, ZeroRequantRowSplicer
from .offload_engine import LFRUCoActCache, OffloadBudget

__all__ = [
    "GGUFReader",
    "ZeroRequantRowSplicer",
    "LFRUCoActCache",
    "OffloadBudget",
]
