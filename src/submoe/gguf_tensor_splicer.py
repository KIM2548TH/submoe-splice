"""
Zero-Requantize Whole-Tensor GGUF Splicer (`T1` / `T2` Drop-In Standard GGUF v3).

Directly constructs a 100% standard, llama.cpp / Ollama / LM Studio / Hugging Face
compatible `.gguf` checkpoint by copying raw quantized tensor bytes bit-for-bit:
  - Base tensors from a compact GGUF (e.g., `GSQ-RCO-IQ2_S` or `UD-IQ2_XXS`)
  - Selected high-sensitivity tensors (e.g., 25/80 `ffn_gate_exps` / `ffn_up_exps`
    tensors = 31.25% of Gate+Up -> 2.88 bpw, 11.60 GB MoE on Qwen4-35B-A3B)
    copied verbatim from a high-precision GGUF (e.g., `GSQ-RCO-Q4_K_S` or `UD-Q4_K_M`)

Key properties:
  1. Zero training, zero dequantization, zero re-quantization (100% bit-exact raw bytes).
  2. Preserves the base GGUF's exact raw metadata KV section verbatim (tokenizer,
     chat template, architecture keys, alignment) while updating tensor types & offsets.
  3. Streams tensor payloads in 8 MiB chunks (<32 MB RAM even on 20 GB+ checkpoints).
  4. Runs unmodified in stock `llama.cpp` / `llama-server` / Ollama / LM Studio
     (including 4 GB VRAM `-cmoe` + lossless MTP `n_max=1`, or 16 GB 100% VRAM residency).

Empirical motivation (Exp 15, `results/qwen4_exp15_paired_and_sweeps.json`):
  On Hessian-compensated `GSQ-RCO` checkpoints at matched 2.88 stored / 2.62 eff bpw,
  whole-tensor splicing (`T2`, EN 8.667 / `T_SKIP` with 22% uniform skip, EN 8.645,
  Macro 74.31%) outperforms intra-expert row-splicing (`A3`, EN 8.872, Macro 74.33%)
  on perplexity while requiring zero custom row-permutation or `z_unperm` kernels.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .gguf_splicer import GGML_TYPES, GGUFReader, TensorInfo

CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB streaming copy buffer


@dataclass(frozen=True)
class RawGGUFHeader:
    """Exact raw header layout of a GGUF v2/v3 file for lossless metadata cloning."""

    version: int
    n_tensors: int
    n_kv: int
    alignment: int
    kv_raw_bytes: bytes  # Exact raw KV payload [24 : kv_end_offset]
    tensor_order: Tuple[str, ...]
    tensors: Dict[str, TensorInfo]


def parse_gguf_header_raw(path: str) -> RawGGUFHeader:
    """Parses GGUF v2/v3 header and captures the raw metadata KV block verbatim."""
    with open(path, "rb") as f:
        hdr = f.read(24)
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", hdr)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver} in {path} (expected 2 or 3)")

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
        kv_start = f.tell()
        for _ in range(n_kv):
            k = read_str()
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and t == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(t)
        kv_end = f.tell()

        f.seek(kv_start)
        kv_raw_bytes = f.read(kv_end - kv_start)

        entries: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = read_str()
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
            ttype, rel_off = struct.unpack("<IQ", f.read(12))
            entries.append((name, dims, ttype, rel_off))

        data_start = ((f.tell() + align - 1) // align) * align
        tensors: Dict[str, TensorInfo] = {}
        order: List[str] = []
        for name, dims, ttype, rel_off in entries:
            if ttype not in GGML_TYPES:
                raise ValueError(f"Unknown GGML type id={ttype} for tensor '{name}'")
            tname, bs, ts = GGML_TYPES[ttype]
            nelem = 1
            for d in dims:
                nelem *= d
            if nelem % bs != 0:
                raise ValueError(f"Tensor '{name}' nelem={nelem} not divisible by block_size={bs}")
            nbytes = (nelem // bs) * ts
            tensors[name] = TensorInfo(
                name=name,
                dims_ggml=dims,
                ttype=ttype,
                tname=tname,
                block_size=bs,
                type_size=ts,
                abs_offset=data_start + rel_off,
                nbytes=nbytes,
            )
            order.append(name)

    return RawGGUFHeader(
        version=ver,
        n_tensors=n_tensors,
        n_kv=n_kv,
        alignment=align,
        kv_raw_bytes=kv_raw_bytes,
        tensor_order=tuple(order),
        tensors=tensors,
    )


def select_boundary_moe_tensors(
    tensor_names: Iterable[str],
    num_layers: int = 40,
    target_count: int = 25,
    projections: Tuple[str, ...] = ("up", "gate"),
) -> List[str]:
    """
    Deterministic zero-calibration `T1` boundary selection (Exp 13: EN 8.693, Thai 17.445,
    Macro 73.58% @ 2.88 bpw). Prioritizes early (L0, L1, ...) and late (L{N-1}, L{N-2}, ...)
    MoE layers symmetrically, preferring `ffn_up_exps` then `ffn_gate_exps` until `target_count`.
    """
    available = set(tensor_names)
    layer_priority: List[int] = []
    lo, hi = 0, num_layers - 1
    while lo <= hi:
        layer_priority.append(lo)
        if hi != lo:
            layer_priority.append(hi)
        lo += 1
        hi -= 1

    selected: List[str] = []
    for l_idx in layer_priority:
        for proj in projections:
            cand = f"blk.{l_idx}.ffn_{proj}_exps.weight"
            if cand in available:
                selected.append(cand)
                if len(selected) >= target_count:
                    return selected
    return selected


def _copy_exact_range(src_file, dst_file, offset: int, nbytes: int) -> None:
    """Streams exactly `nbytes` starting at `offset` from `src_file` into `dst_file`."""
    src_file.seek(offset)
    remaining = nbytes
    while remaining > 0:
        chunk = src_file.read(min(CHUNK_BYTES, remaining))
        if not chunk:
            raise EOFError(f"Unexpected EOF while copying {nbytes} bytes (missing {remaining} bytes)")
        dst_file.write(chunk)
        remaining -= len(chunk)


class ZeroRequantTensorSplicer:
    """
    Creates a 100% standard GGUF v2/v3 file by replacing selected whole tensors in
    `cold_gguf` (base) with bit-exact quantized bytes from `hot_gguf` (donor).
    """

    def __init__(self, hot_gguf: str, cold_gguf: str):
        self.hot_path = hot_gguf
        self.cold_path = cold_gguf
        self.hot = parse_gguf_header_raw(hot_gguf)
        self.cold = parse_gguf_header_raw(cold_gguf)

    def check_weight_compatibility(
        self,
        sample_q8_tensors: int = 16,
        sample_f32_tensors: int = 16,
        min_q8_match_ratio: float = 0.5,
        max_f32_abs_diff: float = 1e-4,
    ) -> Dict[str, object]:
        """
        Checks whether `cold_gguf` and `hot_gguf` share byte-compatible common weights
        (F32 norms/biases and Q8_0 shared layers) before zero-requant splicing.
        Independently co-adapted per-quant releases (e.g., Unsloth Dynamic v3.1 `UD-*`
        where 0/232 Q8_0 tensors match, vs 280/280 on GSQ-RCO) degrade quality when spliced.
        """
        def _even_sample(items: List[str], limit: int) -> List[str]:
            if limit <= 0 or len(items) <= limit:
                return items
            step = (len(items) - 1) / float(limit - 1) if limit > 1 else 0.0
            idxs = sorted({round(i * step) for i in range(limit)})
            return [items[i] for i in idxs]

        common_f32: List[str] = []
        common_q8: List[str] = []
        for name in self.cold.tensor_order:
            if name not in self.hot.tensors:
                continue
            ci = self.cold.tensors[name]
            hi = self.hot.tensors[name]
            if ci.dims_ggml != hi.dims_ggml or ci.nbytes != hi.nbytes or ci.ttype != hi.ttype:
                continue
            if ci.ttype == 0:
                common_f32.append(name)
            elif ci.ttype == 8:
                common_q8.append(name)

        f32_sample = _even_sample(common_f32, sample_f32_tensors)
        q8_sample = _even_sample(common_q8, sample_q8_tensors)

        f32_identical = 0
        f32_diverged = 0
        f32_max_abs_diff = 0.0
        q8_identical = 0

        with open(self.cold_path, "rb") as f_cold, open(self.hot_path, "rb") as f_hot:
            for name in f32_sample:
                ci = self.cold.tensors[name]
                hi = self.hot.tensors[name]
                f_cold.seek(ci.abs_offset)
                bc = f_cold.read(ci.nbytes)
                f_hot.seek(hi.abs_offset)
                bh = f_hot.read(hi.nbytes)
                if bc == bh:
                    f32_identical += 1
                else:
                    ac = np.frombuffer(bc, dtype=np.float32)
                    ah = np.frombuffer(bh, dtype=np.float32)
                    md = float(np.max(np.abs(ac - ah))) if ac.size else 0.0
                    if md > f32_max_abs_diff:
                        f32_max_abs_diff = md
                    if md > max_f32_abs_diff:
                        f32_diverged += 1

            for name in q8_sample:
                ci = self.cold.tensors[name]
                hi = self.hot.tensors[name]
                f_cold.seek(ci.abs_offset)
                bc = f_cold.read(ci.nbytes)
                f_hot.seek(hi.abs_offset)
                bh = f_hot.read(hi.nbytes)
                if bc == bh:
                    q8_identical += 1

        f32_checked = len(f32_sample)
        q8_checked = len(q8_sample)
        q8_match_ratio = round(q8_identical / q8_checked, 4) if q8_checked > 0 else None
        compatible = (f32_diverged == 0) and (
            q8_checked == 0 or (q8_identical / q8_checked) >= min_q8_match_ratio
        )

        result: Dict[str, object] = {
            "compatible": compatible,
            "f32_checked": f32_checked,
            "f32_identical": f32_identical,
            "f32_diverged": f32_diverged,
            "f32_max_abs_diff": round(f32_max_abs_diff, 8),
            "q8_checked": q8_checked,
            "q8_identical": q8_identical,
            "q8_match_ratio": q8_match_ratio,
        }
        if not compatible:
            result["warning"] = (
                f"Incompatible shared weights between '{os.path.basename(self.cold_path)}' and "
                f"'{os.path.basename(self.hot_path)}' "
                f"(Q8_0 identical: {q8_identical}/{q8_checked}, "
                f"F32 diverged >{max_f32_abs_diff}: {f32_diverged}/{f32_checked}, "
                f"max_f32_diff={f32_max_abs_diff:.6g}). "
                "Independently co-adapted per-quant weights (such as Unsloth Dynamic v3.1 UD-* "
                "where 0/232 Q8_0 tensors match, vs 280/280 on GSQ-RCO) will degrade quality under "
                "zero-requant splicing. Pass --allow-incompatible (allow_incompatible=True) to override."
            )
        return result

    def resolve_upgrade_set(
        self,
        tensor_names: Optional[Sequence[str]] = None,
        patterns: Optional[Sequence[str]] = None,
        preset: Optional[str] = None,
        num_layers: int = 40,
        target_count: int = 25,
    ) -> List[str]:
        """Resolves and validates the exact list of tensor names to upgrade from `hot_gguf`."""
        chosen: List[str] = []
        seen: Set[str] = set()

        def add_name(name: str) -> None:
            if name not in seen:
                if name not in self.cold.tensors:
                    raise KeyError(f"Tensor '{name}' not found in base (cold) GGUF: {self.cold_path}")
                if name not in self.hot.tensors:
                    raise KeyError(f"Tensor '{name}' not found in donor (hot) GGUF: {self.hot_path}")
                if self.cold.tensors[name].dims_ggml != self.hot.tensors[name].dims_ggml:
                    raise ValueError(
                        f"Shape mismatch for '{name}': cold={self.cold.tensors[name].dims_ggml} "
                        f"vs hot={self.hot.tensors[name].dims_ggml}"
                    )
                seen.add(name)
                chosen.append(name)

        if preset is not None:
            if preset == "boundary":
                for name in select_boundary_moe_tensors(
                    self.cold.tensor_order, num_layers=num_layers, target_count=target_count
                ):
                    add_name(name)
            else:
                raise ValueError(f"Unknown preset '{preset}' (supported: 'boundary')")

        if tensor_names:
            for name in tensor_names:
                add_name(name)

        if patterns:
            for pat in patterns:
                for name in self.cold.tensor_order:
                    if fnmatch.fnmatch(name, pat):
                        add_name(name)

        return chosen

    def estimate_plan(self, upgrade_tensors: Sequence[str]) -> Dict[str, object]:
        """Computes exact output file size, MoE footprint, and bpw without writing disk."""
        up_set = set(upgrade_tensors)
        align = self.cold.alignment
        total_data_bytes = 0
        moe_bytes = 0
        moe_params = 0
        upgraded_summary = []

        for name in self.cold.tensor_order:
            info = self.hot.tensors[name] if name in up_set else self.cold.tensors[name]
            pad = (-info.nbytes) % align
            total_data_bytes += info.nbytes + pad
            if "_exps.weight" in name:
                moe_bytes += info.nbytes
                nelem = 1
                for d in info.dims_ggml:
                    nelem *= d
                moe_params += nelem
            if name in up_set:
                upgraded_summary.append(
                    {
                        "name": name,
                        "from": self.cold.tensors[name].tname,
                        "to": self.hot.tensors[name].tname,
                        "delta_mb": round((self.hot.tensors[name].nbytes - self.cold.tensors[name].nbytes) / 1e6, 2),
                    }
                )

        # Estimate header size
        hdr_bytes = 24 + len(self.cold.kv_raw_bytes)
        for name in self.cold.tensor_order:
            info = self.cold.tensors[name]
            hdr_bytes += 8 + len(name.encode("utf-8")) + 4 + 8 * len(info.dims_ggml) + 12
        hdr_aligned = ((hdr_bytes + align - 1) // align) * align

        return {
            "base_gguf": os.path.basename(self.cold_path),
            "donor_gguf": os.path.basename(self.hot_path),
            "total_tensors": len(self.cold.tensor_order),
            "upgraded_tensors": len(up_set),
            "estimated_file_gb": round((hdr_aligned + total_data_bytes) / 1e9, 3),
            "moe_bytes_gb": round(moe_bytes / 1e9, 3),
            "moe_stored_bpw": round(moe_bytes * 8.0 / moe_params, 3) if moe_params > 0 else 0.0,
            "compatibility": self.check_weight_compatibility(),
            "upgraded_preview": upgraded_summary[:10],
        }

    def splice_to_gguf(
        self,
        out_path: str,
        upgrade_tensors: Sequence[str],
        allow_incompatible: bool = False,
    ) -> Dict[str, object]:
        """
        Writes a complete, alignment-compliant standard GGUF v2/v3 file to `out_path`
        using streaming 8 MiB chunk copies (bit-for-bit raw tensor preservation).
        """
        # Validate compatibility and every requested tensor before opening output file
        compat = self.check_weight_compatibility()
        if not compat["compatible"] and not allow_incompatible:
            raise ValueError(str(compat["warning"]))
        valid_list = self.resolve_upgrade_set(tensor_names=upgrade_tensors)
        up_set = set(valid_list)
        align = self.cold.alignment

        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # Build exact tensor table with newly aligned relative offsets
        write_plan: List[Tuple[str, bool, TensorInfo, int, int]] = []
        rel_off = 0
        for name in self.cold.tensor_order:
            use_hot = name in up_set
            info = self.hot.tensors[name] if use_hot else self.cold.tensors[name]
            pad = (-info.nbytes) % align
            write_plan.append((name, use_hot, info, rel_off, pad))
            rel_off += info.nbytes + pad

        with open(self.cold_path, "rb") as f_cold, open(self.hot_path, "rb") as f_hot, open(out_path, "wb") as f_out:
            # 1. Standard GGUF header + verbatim metadata KV section
            f_out.write(struct.pack("<4sIQQ", b"GGUF", self.cold.version, self.cold.n_tensors, self.cold.n_kv))
            f_out.write(self.cold.kv_raw_bytes)

            # 2. Tensor info descriptors (with updated ttype and rel_off)
            for name, _, info, r_off, _ in write_plan:
                nb = name.encode("utf-8")
                f_out.write(struct.pack("<Q", len(nb)) + nb)
                f_out.write(struct.pack("<I", len(info.dims_ggml)))
                f_out.write(struct.pack(f"<{len(info.dims_ggml)}Q", *info.dims_ggml))
                f_out.write(struct.pack("<IQ", info.ttype, r_off))

            # 3. Pad header to `general.alignment`
            hdr_pad = (-f_out.tell()) % align
            if hdr_pad:
                f_out.write(b"\x00" * hdr_pad)

            # 4. Stream raw quantized tensor payloads bit-for-bit
            for _, use_hot, info, _, pad in write_plan:
                src_f = f_hot if use_hot else f_cold
                _copy_exact_range(src_f, f_out, info.abs_offset, info.nbytes)
                if pad:
                    f_out.write(b"\x00" * pad)

        summary = self.estimate_plan(valid_list)
        summary["output_path"] = out_path
        summary["actual_file_bytes"] = os.path.getsize(out_path)
        return summary


def _load_tensor_list_file(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read().strip()
    if path.endswith(".json"):
        data = json.loads(txt)
        if isinstance(data, list):
            return [str(x) for x in data]
        if isinstance(data, dict) and "tensors" in data:
            return [str(x) for x in data["tensors"]]
        raise ValueError(f"JSON tensor list must be a list or {{'tensors': [...]}}: {path}")
    return [line.strip() for line in txt.splitlines() if line.strip() and not line.strip().startswith("#")]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SubMoE-Splice: Zero-Requantize Drop-In Standard GGUF Whole-Tensor Splicer (T1/T2)"
    )
    parser.add_argument("--hot-gguf", required=True, help="High-precision donor GGUF (e.g., GSQ-RCO-Q4_K_S)")
    parser.add_argument("--cold-gguf", required=True, help="Compact base GGUF (e.g., GSQ-RCO-IQ2_S)")
    parser.add_argument("--out-gguf", default=None, help="Output standard .gguf path (llama.cpp/Ollama ready)")
    parser.add_argument("--preset", choices=["boundary"], default=None, help="Zero-calibration T1 boundary preset")
    parser.add_argument("--target-count", type=int, default=25, help="Number of MoE tensors for --preset boundary")
    parser.add_argument("--num-layers", type=int, default=40, help="Number of transformer layers for --preset")
    parser.add_argument("--tensor-list", default=None, help="Path to JSON or newline-delimited list of tensor names")
    parser.add_argument("--pattern", action="append", default=None, help="Glob pattern(s), e.g. 'blk.0.ffn_*_exps.weight'")
    parser.add_argument("--dry-run", action="store_true", help="Print exact spliced GGUF plan without writing")
    parser.add_argument(
        "--allow-incompatible",
        action="store_true",
        help="Override the shared-weight compatibility guard (not recommended for co-adapted UD-* builds)",
    )
    args = parser.parse_args()

    splicer = ZeroRequantTensorSplicer(hot_gguf=args.hot_gguf, cold_gguf=args.cold_gguf)
    explicit = _load_tensor_list_file(args.tensor_list) if args.tensor_list else None
    upgrade_list = splicer.resolve_upgrade_set(
        tensor_names=explicit,
        patterns=args.pattern,
        preset=args.preset,
        num_layers=args.num_layers,
        target_count=args.target_count,
    )
    plan = splicer.estimate_plan(upgrade_list)
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return
    if not args.out_gguf:
        raise ValueError("--out-gguf is required when not using --dry-run")

    result = splicer.splice_to_gguf(
        args.out_gguf,
        upgrade_list,
        allow_incompatible=args.allow_incompatible,
    )
    # Sanity-check output with GGUFReader
    verify = GGUFReader(args.out_gguf)
    assert len(verify.tensors) == len(splicer.cold.tensors)
    print(f"Verified standard GGUF written: {args.out_gguf} ({result['actual_file_bytes'] / 1e9:.3f} GB)")


if __name__ == "__main__":
    main()
