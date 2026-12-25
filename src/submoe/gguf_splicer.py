"""
Zero-Requantize Intra-Expert Row-Splicer for GGUF MoE Checkpoints.

Exploits the fact that GGUF stores `ffn_gate_exps` and `ffn_up_exps` with shape
(d_model, d_ff, num_experts) where ne[0] = d_model (e.g., 2048) is the contiguous
quantization axis. Each of the d_ff = 512 neurons is an independent byte slice!

Therefore, we can splice:
  - Hot rows (e.g., top 31.25% = 160/512 neurons by activation energy) bit-for-bit
    from a high-precision GGUF (e.g., GSQ-RCO-Q4_K_S or Unsloth UD-Q4_K_M)
  - Cold rows (remaining 68.75% = 352/512 neurons) bit-for-bit
    from an ultra-compact GGUF (e.g., GSQ-RCO-IQ2_S, Unsloth UD-IQ2_XXS, or UD-IQ1_S)
  - `ffn_down_exps` kept 100% untouched from the cold GGUF (zero double-quantization error!)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

# Exact GGML quantization type metadata: id -> (name, block_size, type_size_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("f32", 1, 4),
    1: ("f16", 1, 2),
    2: ("q4_0", 32, 18),
    3: ("q4_1", 32, 20),
    6: ("q5_0", 32, 22),
    7: ("q5_1", 32, 24),
    8: ("q8_0", 32, 34),
    9: ("q8_1", 32, 36),
    10: ("q2_K", 256, 84),
    11: ("q3_K", 256, 110),
    12: ("q4_K", 256, 144),
    13: ("q5_K", 256, 176),
    14: ("q6_K", 256, 210),
    15: ("q8_K", 256, 292),
    16: ("iq2_xxs", 256, 66),
    17: ("iq2_xs", 256, 74),
    18: ("iq3_xxs", 256, 98),
    19: ("iq1_s", 256, 50),
    20: ("iq4_nl", 32, 18),
    21: ("iq3_s", 256, 110),
    22: ("iq2_s", 256, 82),
    23: ("iq4_xs", 256, 136),
    24: ("i8", 1, 1),
    25: ("i16", 1, 2),
    26: ("i32", 1, 4),
    27: ("i64", 1, 8),
    28: ("f64", 1, 8),
    29: ("iq1_m", 256, 56),
    30: ("bf16", 1, 2),
    34: ("tq1_0", 256, 54),
    35: ("tq2_0", 256, 66),
    39: ("mxfp4", 32, 17),
    40: ("nvfp4", 64, 36),
    41: ("q1_0", 128, 18),
    42: ("q2_0", 32, 9),
    43: ("f8_e4m3", 1, 1),
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims_ggml: Tuple[int, ...]  # (ne0, ne1, ne2) where ne0 is innermost contiguous
    ttype: int
    tname: str
    block_size: int
    type_size: int
    abs_offset: int
    nbytes: int

    @property
    def row_bytes(self) -> int:
        """Exact quantized byte length of one contiguous row along ne[0]."""
        ne0 = self.dims_ggml[0]
        if ne0 % self.block_size != 0:
            raise ValueError(f"ne0={ne0} not divisible by block_size={self.block_size} for {self.name}")
        return (ne0 // self.block_size) * self.type_size

    @property
    def bpw(self) -> float:
        return self.type_size * 8.0 / self.block_size


class GGUFReader:
    """Zero-dependency GGUF v2/v3 header parser + raw quantized row reader."""

    def __init__(self, path: str, libggml_path: Optional[str] = None):
        self.path = path
        self.lib = ctypes.CDLL(libggml_path) if (libggml_path and os.path.exists(libggml_path)) else None
        self.tensors: Dict[str, TensorInfo] = {}
        self.alignment: int = 32
        self._parse_header()

    def _parse_header(self) -> None:
        with open(self.path, "rb") as f:
            magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF":
                raise ValueError(f"Invalid GGUF magic {magic!r} in {self.path}")

            def read_str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", errors="replace")

            def skip_val(t: int) -> None:
                sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if t in sizes:
                    f.seek(sizes[t], 1)
                elif t == 8:
                    read_str()
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in sizes:
                        f.seek(sizes[et] * cnt, 1)
                    else:
                        for _ in range(cnt):
                            skip_val(et)
                else:
                    raise ValueError(f"Unsupported GGUF metadata type id={t}")

            align = 32
            for _ in range(n_kv):
                k = read_str()
                t = struct.unpack("<I", f.read(4))[0]
                if k == "general.alignment" and t == 4:
                    align = struct.unpack("<I", f.read(4))[0]
                else:
                    skip_val(t)
            self.alignment = align

            entries = []
            for _ in range(n_tensors):
                name = read_str()
                ndim = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
                ttype, rel_off = struct.unpack("<IQ", f.read(12))
                entries.append((name, dims, ttype, rel_off))

            data_start = ((f.tell() + align - 1) // align) * align
            for name, dims, ttype, rel_off in entries:
                if ttype in GGML_TYPES:
                    tname, bs, ts = GGML_TYPES[ttype]
                elif self.lib is not None:
                    self.lib.ggml_type_name.restype = ctypes.c_char_p
                    tname = self.lib.ggml_type_name(ttype).decode()
                    bs = int(self.lib.ggml_blck_size(ttype))
                    ts = int(self.lib.ggml_type_size(ttype))
                else:
                    raise ValueError(f"Unknown GGML type id={ttype} for {name}")
                nelem = 1
                for d in dims:
                    nelem *= d
                nbytes = (nelem // bs) * ts
                self.tensors[name] = TensorInfo(
                    name=name,
                    dims_ggml=dims,
                    ttype=ttype,
                    tname=tname,
                    block_size=bs,
                    type_size=ts,
                    abs_offset=data_start + rel_off,
                    nbytes=nbytes,
                )

    def read_expert_rows_raw(self, tensor_name: str, expert_idx: int, row_indices: np.ndarray) -> bytes:
        """
        Reads exact raw quantized bytes for specific neuron rows of one expert.
        Zero dequantization, zero precision loss!
        """
        info = self.tensors[tensor_name]
        if len(info.dims_ggml) != 3:
            raise ValueError(f"Expected 3D expert tensor, got {info.dims_ggml}")
        _, d_ff, num_experts = info.dims_ggml
        if not (0 <= expert_idx < num_experts):
            raise IndexError(f"expert_idx={expert_idx} out of range [0, {num_experts})")

        row_b = info.row_bytes
        exp_bytes = d_ff * row_b
        exp_start = info.abs_offset + expert_idx * exp_bytes

        with open(self.path, "rb") as f:
            f.seek(exp_start)
            exp_raw = f.read(exp_bytes)

        arr = np.frombuffer(exp_raw, dtype=np.uint8).reshape(d_ff, row_b)
        return arr[row_indices].tobytes()

    def dequantize_row_bytes(self, raw: bytes, tname: str, num_elements: int) -> np.ndarray:
        """Bit-exact dequantization (native NumPy for f32/f16/q8_0, libggml-base.so for K/IQ quants)."""
        if tname == "f32":
            return np.frombuffer(raw, dtype=np.float32)[:num_elements].copy()
        if tname == "f16":
            return np.frombuffer(raw, dtype=np.float16)[:num_elements].astype(np.float32)
        if tname == "q8_0":
            n_blocks = num_elements // 32
            blk = np.frombuffer(raw, dtype=np.uint8)[: n_blocks * 34].reshape(n_blocks, 34)
            scales = blk[:, :2].copy().view(np.float16).astype(np.float32)  # (n_blocks, 1)
            qs = blk[:, 2:].view(np.int8).astype(np.float32)  # (n_blocks, 32)
            return (scales * qs).reshape(-1)
        if self.lib is None:
            raise RuntimeError(
                f"libggml-base.so path required for dequantizing '{tname}' "
                "(set SUBMOE_GGML_LIB or pass libggml_path)"
            )
        fn = getattr(self.lib, f"dequantize_row_{tname}")
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        out = np.empty(num_elements, dtype=np.float32)
        fn(raw, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), num_elements)
        return out


class ZeroRequantRowSplicer:
    """
    Bit-exact row-splicer combining Hot rows from `hot_gguf` and Cold rows from `cold_gguf`
    into a compact spliced binary package (`spliced_manifest.json` + contiguous layer shards).
    """

    def __init__(self, hot_gguf: str, cold_gguf: str, libggml_path: Optional[str] = None):
        self.hot = GGUFReader(hot_gguf, libggml_path=libggml_path)
        self.cold = GGUFReader(cold_gguf, libggml_path=libggml_path)

    def estimate_spliced_size(self, num_layers: int, hot_frac: float) -> Dict[str, float]:
        """Exact byte-level footprint calculation before writing any output files."""
        gate_b = up_b = down_b = 0.0
        tot_params = 0
        for l in range(num_layers):
            hg = self.hot.tensors[f"blk.{l}.ffn_gate_exps.weight"]
            hu = self.hot.tensors[f"blk.{l}.ffn_up_exps.weight"]
            cg = self.cold.tensors[f"blk.{l}.ffn_gate_exps.weight"]
            cu = self.cold.tensors[f"blk.{l}.ffn_up_exps.weight"]
            cd = self.cold.tensors[f"blk.{l}.ffn_down_exps.weight"]
            gate_b += hot_frac * hg.nbytes + (1.0 - hot_frac) * cg.nbytes
            up_b += hot_frac * hu.nbytes + (1.0 - hot_frac) * cu.nbytes
            down_b += cd.nbytes
            ne0, ne1, ne2 = cg.dims_ggml
            tot_params += 3 * ne0 * ne1 * ne2
        tot_b = gate_b + up_b + down_b
        return {
            "total_moe_gb": round(tot_b / 1e9, 3),
            "stored_bpw": round(tot_b * 8.0 / tot_params, 3),
            "gate_bpw": round(gate_b * 8.0 / (tot_params / 3.0), 3),
            "up_bpw": round(up_b * 8.0 / (tot_params / 3.0), 3),
            "down_bpw": round(down_b * 8.0 / (tot_params / 3.0), 3),
        }

    def splice_layer(
        self,
        layer_idx: int,
        hot_indices: np.ndarray,
        cold_indices: np.ndarray,
        out_dir: str,
    ) -> Dict[str, object]:
        """
        Writes bit-exact spliced buffers for one MoE layer:
          - `gate_hot.bin` / `up_hot.bin` (raw bytes from hot_gguf)
          - `gate_cold.bin` / `up_cold.bin` (raw bytes from cold_gguf)
          - `indices.npz` (hot_indices [E, K_hot], cold_indices [E, K_cold])
        """
        os.makedirs(out_dir, exist_ok=True)
        g_name = f"blk.{layer_idx}.ffn_gate_exps.weight"
        u_name = f"blk.{layer_idx}.ffn_up_exps.weight"
        num_experts = hot_indices.shape[0]

        g_hot_chunks, u_hot_chunks = [], []
        g_cold_chunks, u_cold_chunks = [], []
        for e in range(num_experts):
            g_hot_chunks.append(self.hot.read_expert_rows_raw(g_name, e, hot_indices[e]))
            u_hot_chunks.append(self.hot.read_expert_rows_raw(u_name, e, hot_indices[e]))
            g_cold_chunks.append(self.cold.read_expert_rows_raw(g_name, e, cold_indices[e]))
            u_cold_chunks.append(self.cold.read_expert_rows_raw(u_name, e, cold_indices[e]))

        with open(os.path.join(out_dir, f"L{layer_idx:02d}_gate_hot.bin"), "wb") as f:
            f.write(b"".join(g_hot_chunks))
        with open(os.path.join(out_dir, f"L{layer_idx:02d}_up_hot.bin"), "wb") as f:
            f.write(b"".join(u_hot_chunks))
        with open(os.path.join(out_dir, f"L{layer_idx:02d}_gate_cold.bin"), "wb") as f:
            f.write(b"".join(g_cold_chunks))
        with open(os.path.join(out_dir, f"L{layer_idx:02d}_up_cold.bin"), "wb") as f:
            f.write(b"".join(u_cold_chunks))
        np.savez_compressed(
            os.path.join(out_dir, f"L{layer_idx:02d}_indices.npz"),
            hot_indices=hot_indices.astype(np.uint16),
            cold_indices=cold_indices.astype(np.uint16),
        )

        return {
            "layer": layer_idx,
            "hot_type": self.hot.tensors[g_name].tname,
            "cold_type": self.cold.tensors[g_name].tname,
            "down_type_untouched": self.cold.tensors[f"blk.{layer_idx}.ffn_down_exps.weight"].tname,
            "hot_rows": int(hot_indices.shape[1]),
            "cold_rows": int(cold_indices.shape[1]),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="SubMoE-Splice: Zero-Requantize Intra-Expert GGUF Row-Splicer")
    parser.add_argument("--hot-gguf", required=True, help="High-precision GGUF (e.g., GSQ-RCO-Q4_K_S or UD-Q4_K_M)")
    parser.add_argument("--cold-gguf", required=True, help="Low-precision GGUF (e.g., GSQ-RCO-IQ2_S or UD-IQ2_XXS)")
    parser.add_argument("--hot-mask", required=False, help="Path to calibrated hot_indices.npy [L, E, K_hot]")
    parser.add_argument("--num-layers", type=int, default=40)
    parser.add_argument("--hot-frac", type=float, default=160 / 512)
    parser.add_argument("--out-dir", default="./spliced_moe")
    parser.add_argument("--dry-run", action="store_true", help="Print exact spliced byte/bpw stats without writing")
    args = parser.parse_args()

    splicer = ZeroRequantRowSplicer(args.hot_gguf, args.cold_gguf)
    stats = splicer.estimate_spliced_size(args.num_layers, args.hot_frac)
    print(json.dumps(stats, indent=2))
    if args.dry_run:
        return
    if not args.hot_mask:
        raise ValueError("--hot-mask is required when not using --dry-run")

    hot_idx = np.load(args.hot_mask)  # [L, E, K_hot]
    d_ff = splicer.cold.tensors["blk.0.ffn_gate_exps.weight"].dims_ggml[1]
    manifest = {"stats": stats, "layers": []}
    for l in range(args.num_layers):
        E, k_hot = hot_idx[l].shape
        cold_l = np.zeros((E, d_ff - k_hot), dtype=np.int64)
        all_idx = np.arange(d_ff)
        for e in range(E):
            mask = np.ones(d_ff, dtype=bool)
            mask[hot_idx[l, e]] = False
            cold_l[e] = all_idx[mask]
        manifest["layers"].append(splicer.splice_layer(l, hot_idx[l], cold_l, args.out_dir))

    with open(os.path.join(args.out_dir, "spliced_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote spliced layers + manifest to {args.out_dir}")


if __name__ == "__main__":
    main()
