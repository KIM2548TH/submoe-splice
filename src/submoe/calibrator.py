"""
Offline Calibrator for SubMoE-Splice:
  1. Frequency/Energy Hot-Cold Neuron Classifier (`hot_indices [L, E, K_hot]`)
  2. Per-Layer Gate-Threshold Quantiles (`gate_taus [L]`) for Cold-Only Dynamic Gate-Skip
  3. Inter-Expert Co-Activation Partner Table (`P(e_j | e_i) >= threshold`)
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


def compute_hot_cold_indices(neuron_energy: np.ndarray, hot_frac: float = 160 / 512) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given accumulated per-neuron squared activation energy [L, E, d_ff], returns:
      hot_indices  : [L, E, k_hot] sorted descending by energy
      cold_indices : [L, E, d_ff - k_hot] remaining neurons
    """
    L, E, d_ff = neuron_energy.shape
    k_hot = int(round(d_ff * hot_frac))
    order = np.argsort(-neuron_energy, axis=-1)
    return order[:, :, :k_hot].astype(np.int64), order[:, :, k_hot:].astype(np.int64)


def verify_zero_loss_permutation(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    x: np.ndarray,
    perm: np.ndarray,
) -> float:
    """
    Unit-testable mathematical verification that permuting SwiGLU rows (W_gate, W_up)
    and columns (W_down) is 100% lossless: returns max absolute difference.
    """
    def silu(v: np.ndarray) -> np.ndarray:
        return v / (1.0 + np.exp(-np.clip(v, -60.0, 60.0)))

    y_orig = (silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T
    y_perm = (silu(x @ w_gate[perm].T) * (x @ w_up[perm].T)) @ w_down[:, perm].T
    return float(np.max(np.abs(y_orig - y_perm)))


def build_coactivation_partners(
    coact_counts: np.ndarray,
    min_prob: float = 0.35,
    top_m: int = 2,
) -> Dict[int, Dict[int, List[int]]]:
    """
    Builds per-layer partner map {layer: {expert_i: [top partner_j with P(e_j|e_i) >= min_prob]}}.
    coact_counts: [L, E, E] integer token co-occurrence matrix.
    """
    L, E, _ = coact_counts.shape
    result: Dict[int, Dict[int, List[int]]] = {}
    for l in range(L):
        cm = coact_counts[l].astype(np.float64).copy()
        diag = np.maximum(np.diag(cm), 1.0)
        np.fill_diagonal(cm, 0.0)
        cond = cm / diag[:, None]
        l_map: Dict[int, List[int]] = {}
        for e in range(E):
            top = np.argsort(-cond[e])[:top_m]
            partners = [int(p) for p in top if cond[e, p] >= min_prob]
            if partners:
                l_map[e] = partners
        result[l] = l_map
    return result
