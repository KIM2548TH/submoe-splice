"""
End-to-End Spliced Artifact Loader & Exact `z_unperm` Execution Bridge.

Directly consumes the binary artifacts written by `ZeroRequantRowSplicer.splice_layer()`:
  - `L{l:02d}_gate_hot.bin`, `L{l:02d}_up_hot.bin`   (raw high-precision GGUF rows, e.g. Q4_K)
  - `L{l:02d}_gate_cold.bin`, `L{l:02d}_up_cold.bin` (raw compact GGUF rows, e.g. IQ2_S / IQ2_XXS)
  - `L{l:02d}_indices.npz`                           (hot_indices [E, K_hot], cold_indices [E, K_cold])
plus the 100% untouched `blk.{l}.ffn_down_exps.weight` from the cold GGUF.

Why `z_unperm` Scatter Solves the `W_down` Block-Quantization Constraint:
  In GGUF, `ffn_down_exps.weight` has shape `(ne[0]=d_ff=512, ne[1]=d_model=2048, ne[2]=E)`
  quantized in blocks of 256 along `ne[0]` (the neuron axis). Therefore, individual neurons in
  `W_down` CANNOT be permuted or skipped in raw GGUF bytes without re-quantizing `W_down`.
  Instead, after computing `z_hot` (dense) and `z_cold` (with Cold-Only Gate-Skip skipping `W_up_cold`
  row reads), we scatter into original neuron order (`z_unperm[hot_idx] = z_hot`,
  `z_unperm[cold_idx] = z_cold`) in 1 KB of registers/shared memory and multiply against the
  100% untouched `W_down` super-blocks — zero re-quantization, zero double-quant error!
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import numpy as np

from .gguf_splicer import GGUFReader


def _silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return x / (1.0 + np.exp(-x_clip))


def compute_effective_read_bpw(
    gate_bpw: float,
    up_bpw: float,
    down_bpw: float,
    hot_frac: float,
    hot_bpw: float,
    cold_bpw: float,
    cold_skip_frac: float,
) -> Dict[str, float]:
    """
    Transparent runtime bandwidth accounting distinguishing:
      - `stored_bpw`: total stored bits/weight across (W_gate, W_up, W_down)
      - `eff_bpw_wup_skip`: ACTUAL read bandwidth of our kept straight-line W_down kernel
        (only skipped Cold W_up rows save reads; W_gate and W_down are read dense)
      - `eff_bpw_theoretical_up_down`: theoretical lower bound ONLY if W_down were also
        repacked column-major and zero-skipped.
    """
    stored = (gate_bpw + up_bpw + down_bpw) / 3.0
    cold_frac = 1.0 - hot_frac
    saved_up_bpw = cold_frac * cold_skip_frac * cold_bpw
    eff_up_only = (gate_bpw + (up_bpw - saved_up_bpw) + down_bpw) / 3.0
    # Theoretical lower bound if W_down (in cold_bpw) also skipped the exact same fraction of columns
    saved_down_bpw = cold_frac * cold_skip_frac * down_bpw
    eff_up_and_down = (gate_bpw + (up_bpw - saved_up_bpw) + (down_bpw - saved_down_bpw)) / 3.0
    return {
        "stored_bpw": round(stored, 3),
        "eff_bpw_wup_skip": round(eff_up_only, 3),
        "eff_bpw_theoretical_up_down": round(eff_up_and_down, 3),
        "total_sparsity_frac": round(cold_frac * cold_skip_frac, 4),
    }


class SplicedLayerRunner:
    """
    Reference CPU/NumPy executor that runs directly from `ZeroRequantRowSplicer` `.bin` + `.npz`
    artifacts and untouched `ffn_down_exps.weight` via native `libggml-base.so`.
    """

    def __init__(
        self,
        spliced_dir: str,
        layer_idx: int,
        cold_gguf_path: str,
        hot_type: str,
        cold_type: str,
        hot_row_bytes: int,
        cold_row_bytes: int,
        d_model: int,
        libggml_path: Optional[str] = None,
    ):
        self.spliced_dir = spliced_dir
        self.layer_idx = layer_idx
        self.hot_type = hot_type
        self.cold_type = cold_type
        self.hot_row_bytes = hot_row_bytes
        self.cold_row_bytes = cold_row_bytes
        self.d_model = d_model

        self.cold_reader = GGUFReader(cold_gguf_path, libggml_path=libggml_path)
        idx_data = np.load(os.path.join(spliced_dir, f"L{layer_idx:02d}_indices.npz"))
        self.hot_indices = idx_data["hot_indices"].astype(np.int64)    # [E, K_hot]
        self.cold_indices = idx_data["cold_indices"].astype(np.int64)  # [E, K_cold]
        self.num_experts, self.k_hot = self.hot_indices.shape
        self.k_cold = self.cold_indices.shape[1]
        self.d_ff = self.k_hot + self.k_cold

        self._gate_hot_path = os.path.join(spliced_dir, f"L{layer_idx:02d}_gate_hot.bin")
        self._up_hot_path = os.path.join(spliced_dir, f"L{layer_idx:02d}_up_hot.bin")
        self._gate_cold_path = os.path.join(spliced_dir, f"L{layer_idx:02d}_gate_cold.bin")
        self._up_cold_path = os.path.join(spliced_dir, f"L{layer_idx:02d}_up_cold.bin")

    def _read_slice(self, path: str, expert_idx: int, n_rows: int, row_bytes: int) -> bytes:
        exp_bytes = n_rows * row_bytes
        with open(path, "rb") as f:
            f.seek(expert_idx * exp_bytes)
            return f.read(exp_bytes)

    def forward_expert(self, x: np.ndarray, expert_idx: int, tau: float = 0.0) -> Tuple[np.ndarray, float]:
        """
        Executes one spliced expert on input vector `x` [d_model] directly from spliced `.bin` files:
          1. Hot rows (protected dense): reads & dequantizes `gate_hot` and `up_hot`.
          2. Cold rows: reads `gate_cold`, applies `|SiLU(g_cold)| >= tau`, and ONLY dequantizes
             the active `up_cold` rows (actually skipping byte reads of gated-off cold rows!).
          3. Scatters `z_hot` & `z_cold` into `z_unperm` [d_ff] via saved indices.
          4. Multiplies untouched `ffn_down_exps.weight[expert_idx]` @ `z_unperm`.
        Returns: (y [d_model], skipped_cold_rows_frac_of_total_dff)
        """
        x_f32 = np.asarray(x, dtype=np.float32).reshape(self.d_model)

        # 1. Hot rows (unconditionally protected dense)
        gh_raw = self._read_slice(self._gate_hot_path, expert_idx, self.k_hot, self.hot_row_bytes)
        uh_raw = self._read_slice(self._up_hot_path, expert_idx, self.k_hot, self.hot_row_bytes)
        w_gh = self.cold_reader.dequantize_row_bytes(gh_raw, self.hot_type, self.k_hot * self.d_model).reshape(self.k_hot, self.d_model)
        w_uh = self.cold_reader.dequantize_row_bytes(uh_raw, self.hot_type, self.k_hot * self.d_model).reshape(self.k_hot, self.d_model)
        z_hot = _silu(w_gh @ x_f32) * (w_uh @ x_f32)

        # 2. Cold rows with true Cold-Only Gate-Skip on W_up_cold
        gc_raw = self._read_slice(self._gate_cold_path, expert_idx, self.k_cold, self.cold_row_bytes)
        w_gc = self.cold_reader.dequantize_row_bytes(gc_raw, self.cold_type, self.k_cold * self.d_model).reshape(self.k_cold, self.d_model)
        g_cold = _silu(w_gc @ x_f32)

        keep_mask = np.abs(g_cold) >= tau
        active_pos = np.nonzero(keep_mask)[0]
        z_cold = np.zeros(self.k_cold, dtype=np.float32)

        if len(active_pos) > 0:
            # Read ONLY the surviving cold up rows from the spliced binary!
            exp_offset = expert_idx * self.k_cold * self.cold_row_bytes
            active_chunks = []
            with open(self._up_cold_path, "rb") as f:
                for pos in active_pos:
                    f.seek(exp_offset + int(pos) * self.cold_row_bytes)
                    active_chunks.append(f.read(self.cold_row_bytes))
            uc_active_raw = b"".join(active_chunks)
            w_uc_active = self.cold_reader.dequantize_row_bytes(
                uc_active_raw, self.cold_type, len(active_pos) * self.d_model
            ).reshape(len(active_pos), self.d_model)
            z_cold[active_pos] = g_cold[active_pos] * (w_uc_active @ x_f32)

        # 3. 1 KB index-scatter back into original neuron order (preserves untouched W_down super-blocks!)
        z_unperm = np.zeros(self.d_ff, dtype=np.float32)
        z_unperm[self.hot_indices[expert_idx]] = z_hot
        z_unperm[self.cold_indices[expert_idx]] = z_cold

        # 4. Multiply untouched W_down [d_model, d_ff] from cold GGUF (zero W_down re-quantization!)
        d_name = f"blk.{self.layer_idx}.ffn_down_exps.weight"
        d_info = self.cold_reader.tensors[d_name]
        # Note: for W_down, dims_ggml = (d_ff=512, d_model=2048, num_experts=256)
        wd_raw = self.cold_reader.read_expert_rows_raw(d_name, expert_idx, np.arange(self.d_model, dtype=np.int64))
        w_down = self.cold_reader.dequantize_row_bytes(wd_raw, d_info.tname, self.d_model * self.d_ff).reshape(self.d_model, self.d_ff)
        y = w_down @ z_unperm

        skipped_total_frac = float((self.k_cold - len(active_pos)) / self.d_ff)
        return y, skipped_total_frac
