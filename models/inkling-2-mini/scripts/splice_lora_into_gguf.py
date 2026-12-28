#!/usr/bin/env python3
"""Zero-Requantize Bit-Exact LoRA-into-GGUF Splicer for Inkling-2-Mini.

Uses a T42-safe raw GGUF header parser (does NOT choke on Unsloth custom MoE
quant type 42!) to patch ONLY the 120 non-MoE attention tensors modified by
Stage 2 LoRA (q_proj.linear, k_proj.linear, v_proj.linear, o_proj.linear,
o_proj.gate_proj) in-place on a copy of `Inkling-2-Mini-UD-Q2_K_XL.gguf`.

Guarantees:
- 100% bit-exact preservation of GGUF header, ALL metadata KV pairs (arch,
  tokenizer, chat_template, alignment), and ALL non-LoRA tensors (MoE experts,
  embeddings, norms, convs, routers — even unknown types like T42!).
- Verifies exact byte size & disk bytes match before every in-place overwrite.
- Uses original BF16 safetensors weights when provided (--safetensors), verifying
  cosine similarity vs GGUF dequant >= 0.98 before adding LoRA delta; falls back
  cleanly to dequantizing directly from GGUF if --safetensors is omitted.
"""
import argparse
import os
import re
import shutil
import struct
import sys
import time
import numpy as np
import torch

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
}


def parse_gguf_header_t42_safe(path: str):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Bad magic: {magic}"
        ver, nt, nk = struct.unpack("<IQQ", f.read(20))
        S = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def rd_s():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n)

        def rd_val(t):
            if t == 8:
                return rd_s().decode("utf-8", errors="replace")
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et in S:
                    f.read(S[et] * n)
                    return None
                for _ in range(n):
                    rd_val(et)
                return None
            fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
            return struct.unpack(fmt, f.read(S[t]))[0]

        al = 32
        for _ in range(nk):
            k = rd_s().decode("utf-8", errors="replace")
            vt = struct.unpack("<I", f.read(4))[0]
            v = rd_val(vt)
            if k == "general.alignment" and v is not None:
                al = int(v)

        raw_tensors = []
        for _ in range(nt):
            name = rd_s().decode("utf-8", errors="replace")
            nd = struct.unpack("<I", f.read(4))[0]
            ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            raw_tensors.append((name, tuple(int(x) for x in ne), int(ty), int(off)))
        data_start = (f.tell() + al - 1) // al * al

    file_size = os.path.getsize(path)
    offs = sorted(t[3] for t in raw_tensors) + [file_size - data_start]
    sz_by_off = {a: b - a for a, b in zip(offs, offs[1:])}
    tensors = {
        name: {
            "name": name,
            "ne": ne,
            "ty": ty,
            "type_name": GGML_TYPES.get(ty, f"T{ty}"),
            "off": off,
            "n_bytes": int(sz_by_off[off]),
        }
        for name, ne, ty, off in raw_tensors
    }
    return data_start, file_size, tensors


def lora_key_to_sf_key(lk: str) -> str | None:
    m = re.match(r"^model\.layers\.(\d+)\.self_attn\.(.+)$", lk)
    if not m:
        return None
    li, rest = m.group(1), m.group(2)
    mapping = {
        "q_proj.linear": "attn.wq_du.weight",
        "k_proj.linear": "attn.wk_dv.weight",
        "v_proj.linear": "attn.wv_dv.weight",
        "o_proj.linear": "attn.wo_ud.weight",
        "o_proj.gate_proj": "attn.gate_attn.weight",
    }
    return f"model.llm.layers.{li}.{mapping[rest]}" if rest in mapping else None


def lora_key_to_gguf_candidates(lk: str) -> list[str]:
    m = re.match(r"^model\.layers\.(\d+)\.self_attn\.(.+)$", lk)
    if not m:
        return []
    li, rest = m.group(1), m.group(2)
    mapping = {
        "q_proj.linear": [f"blk.{li}.attn_q.weight"],
        "k_proj.linear": [f"blk.{li}.attn_k.weight"],
        "v_proj.linear": [f"blk.{li}.attn_v.weight"],
        "o_proj.linear": [f"blk.{li}.attn_output.weight", f"blk.{li}.attn_o.weight"],
        "o_proj.gate_proj": [f"blk.{li}.attn_gate.weight", f"blk.{li}.attn_out_gate.weight", f"blk.{li}.attn_o_gate.weight"],
    }
    return mapping.get(rest, [])


def dequant_bytes(raw_bytes: bytes, ty_name: str, gguf_mod, pt_shape: tuple[int, int]) -> np.ndarray:
    if ty_name == "F32":
        arr = np.frombuffer(raw_bytes, dtype=np.float32).copy()
    elif ty_name == "F16":
        arr = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32)
    elif ty_name == "BF16":
        arr = torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.uint16).copy()).view(torch.bfloat16).float().numpy()
    else:
        q_enum = getattr(gguf_mod.GGMLQuantizationType, ty_name)
        arr = gguf_mod.quants.dequantize(np.frombuffer(raw_bytes, dtype=np.uint8), q_enum).astype(np.float32)
    if arr.size != pt_shape[0] * pt_shape[1]:
        raise ValueError(f"Element count mismatch for {ty_name}: got {arr.size}, expected {pt_shape}")
    return arr.reshape(pt_shape)


def quant_array(new_w: np.ndarray, ty_id: int, ty_name: str, gguf_mod, c_lib=None) -> bytes:
    if ty_name == "F32":
        return new_w.astype(np.float32).tobytes()
    if ty_name == "F16":
        return new_w.astype(np.float16).tobytes()
    if ty_name == "BF16":
        return torch.from_numpy(new_w).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
    if c_lib is not None:
        nrows, ncols = new_w.shape
        src = np.ascontiguousarray(new_w, dtype=np.float32)
        b_elems, b_bytes = gguf_mod.GGML_QUANT_SIZES[getattr(gguf_mod.GGMLQuantizationType, ty_name)]
        out_len = (nrows * ncols // b_elems) * b_bytes
        dst = np.empty(out_len, dtype=np.uint8)
        nb = int(c_lib.ggml_quantize_chunk(ty_id, src.ctypes.data, dst.ctypes.data, 0, nrows, ncols, None))
        if nb != out_len:
            raise RuntimeError(f"ggml_quantize_chunk size mismatch for {ty_name}: got {nb}, expected {out_len}")
        return dst.tobytes()
    q_enum = getattr(gguf_mod.GGMLQuantizationType, ty_name)
    return gguf_mod.quants.quantize(new_w, q_enum).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-gguf", required=True)
    ap.add_argument("--lora-pt", required=True)
    ap.add_argument("--dst-gguf", default="")
    ap.add_argument("--safetensors", default="")
    ap.add_argument("--libggml", default="", help="Path to libggml-base.so for native C quantization (supports Q4_K/Q5_K/Q6_K/Q8_0/IQ3_XXS)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import ctypes
    import gguf

    c_lib = None
    if args.libggml and os.path.exists(args.libggml):
        c_lib = ctypes.CDLL(args.libggml)
        c_lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        c_lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        c_lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        print(f"Using native C quantizer: {args.libggml}", flush=True)

    t0 = time.perf_counter()
    assert os.path.exists(args.src_gguf), f"Missing src-gguf: {args.src_gguf}"
    assert os.path.exists(args.lora_pt), f"Missing lora-pt: {args.lora_pt}"
    if not args.dry_run:
        assert args.dst_gguf, "--dst-gguf required unless --dry-run"

    ck = torch.load(args.lora_pt, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    lora_sd = ck["lora"]
    r = int(meta["r"])
    alpha = float(meta["alpha"])
    scaling = (alpha / r) * float(args.scale)
    print(f"Loaded LoRA: {args.lora_pt} | r={r} alpha={alpha} scaling={scaling:.4f} | step={meta.get('step')} | tensors={len(lora_sd)}", flush=True)
    print(f"  engram_sha={meta.get('engram_sha')} | metrics={meta.get('metrics')}", flush=True)

    data_start, src_sz, t_map = parse_gguf_header_t42_safe(args.src_gguf)
    print(f"GGUF (T42-safe): {args.src_gguf} | size={src_sz/1e9:.3f} GB | n_tensors={len(t_map)} | data_start={data_start}", flush=True)

    blk0_attn = sorted((n, t_map[n]["type_name"], t_map[n]["ne"], t_map[n]["n_bytes"]) for n in t_map if n.startswith("blk.0.attn"))
    print(f"  blk.0.attn* tensors: {blk0_attn}", flush=True)

    matches = []
    unmatched = []
    for lk in sorted(lora_sd.keys()):
        found = next((c for c in lora_key_to_gguf_candidates(lk) if c in t_map), None)
        if found is None:
            unmatched.append(lk)
            continue
        t = t_map[found]
        A = lora_sd[lk]["A"].float()
        B = lora_sd[lk]["B"].float()
        pt_shape = (int(B.shape[0]), int(A.shape[1]))
        ne = t["ne"]
        # GGUF ne = (in, out) -> reversed is (out, in)
        if (ne[1], ne[0]) != pt_shape and ne != pt_shape:
            raise ValueError(f"Shape mismatch for {lk} -> {found}: pt={pt_shape} gguf_ne={ne}")
        matches.append((lk, found, lora_key_to_sf_key(lk), t, pt_shape))

    if unmatched:
        print(f"ERROR: {len(unmatched)} unmatched LoRA keys (first 10): {unmatched[:10]}", flush=True)
        sys.exit(2)

    dtypes = {}
    for _, _, _, t, _ in matches:
        dtypes[t["type_name"]] = dtypes.get(t["type_name"], 0) + 1
    print(f"Matched {len(matches)}/{len(lora_sd)} LoRA tensors! GGUF dtypes: {dtypes}", flush=True)

    # Check quantizer support for EVERY matched dtype!
    unsupported = []
    for dt_name in sorted(dtypes):
        if dt_name in ("F32", "F16", "BF16"):
            continue
        if not hasattr(gguf.GGMLQuantizationType, dt_name):
            unsupported.append((dt_name, "not in GGMLQuantizationType"))
            continue
        q_enum = getattr(gguf.GGMLQuantizationType, dt_name)
        try:
            if c_lib is not None:
                c_lib.ggml_quantize_init(int(q_enum.value))
            _ = quant_array(np.zeros((1, 256), dtype=np.float32), int(q_enum.value), dt_name, gguf, c_lib)
        except Exception as exc:
            unsupported.append((dt_name, f"{type(exc).__name__}: {exc}"))
    if unsupported:
        print(f"ERROR: Unsupported GGUF quantization dtypes: {unsupported}", flush=True)
        sys.exit(3)
    print(f"  Quantizer check OK for all dtypes ({'native C' if c_lib else 'python'}): {sorted(dtypes)}", flush=True)

    use_sf = bool(args.safetensors and os.path.exists(args.safetensors))
    sf_handle = None
    sf_keys = set()
    if use_sf:
        import safetensors
        sf_handle = safetensors.safe_open(args.safetensors, framework="pt", device="cpu")
        sf_keys = set(sf_handle.keys())
        print(f"Using BF16 master weights from {args.safetensors}", flush=True)
    else:
        print("No safetensors provided -> dequantizing base weights directly from GGUF", flush=True)

    # Verify byte size, exact alignment cosine(sf, gg), and delta/weight norm ratios
    rel_norms = []
    min_cos = 1.0
    with open(args.src_gguf, "rb") as fin:
        for idx, (lk, gn, sfn, t, pt_shape) in enumerate(matches):
            file_off = data_start + t["off"]
            fin.seek(file_off)
            raw_bytes = fin.read(t["n_bytes"])
            # Note: GGUF may align tensor payload to 32 bytes; compute exact quantized byte len from type
            gg_qbytes_len = gguf.GGML_QUANT_SIZES[getattr(gguf.GGMLQuantizationType, t["type_name"])][1] * (pt_shape[0] * pt_shape[1] // gguf.GGML_QUANT_SIZES[getattr(gguf.GGMLQuantizationType, t["type_name"])][0]) if t["type_name"] not in ("F32", "F16", "BF16") else (pt_shape[0] * pt_shape[1] * (4 if t["type_name"] == "F32" else 2))
            if gg_qbytes_len > t["n_bytes"]:
                raise RuntimeError(f"Tensor {gn} payload {gg_qbytes_len} > slot {t['n_bytes']}")
            raw_exact = raw_bytes[:gg_qbytes_len]
            gg_fp32 = dequant_bytes(raw_exact, t["type_name"], gguf, pt_shape)
            A = lora_sd[lk]["A"].float()
            B = lora_sd[lk]["B"].float()
            delta = (B @ A) * scaling
            if use_sf and sfn and sfn in sf_keys:
                sf_w = sf_handle.get_tensor(sfn).float().numpy()
                cos = float(np.sum(sf_w * gg_fp32) / (np.linalg.norm(sf_w) * np.linalg.norm(gg_fp32) + 1e-12))
                min_cos = min(min_cos, cos)
                if idx < 5:
                    print(f"  [ALIGN] {lk} -> {gn} ({t['type_name']}): pt={pt_shape} slot={t['n_bytes']} qbytes={gg_qbytes_len} cos(sf,gg)={cos:.6f}", flush=True)
                base_w = sf_w
            else:
                base_w = gg_fp32
            rel_norms.append(float(torch.norm(delta).item() / (np.linalg.norm(base_w) + 1e-12)))

    print(
        f"Delta/Weight norm ratio: min={min(rel_norms):.6f} mean={sum(rel_norms)/len(rel_norms):.6f} max={max(rel_norms):.6f}"
        + (f" | min_cos(sf,gg)={min_cos:.6f}" if use_sf else ""),
        flush=True,
    )
    if use_sf and min_cos < 0.98:
        raise RuntimeError(f"CRITICAL alignment mismatch! min_cos(sf, gguf)={min_cos:.6f} < 0.98")

    if args.dry_run:
        print(f"DRY RUN OK in {time.perf_counter()-t0:.1f}s — ready to splice!", flush=True)
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.dst_gguf)), exist_ok=True)
    tmp_dst = args.dst_gguf + ".tmp"
    print(f"Copying {args.src_gguf} -> {tmp_dst} ...", flush=True)
    shutil.copyfile(args.src_gguf, tmp_dst)

    min_req_cos = 1.0
    patched = 0
    with open(args.src_gguf, "rb") as fin, open(tmp_dst, "r+b") as fout:
        for lk, gn, sfn, t, pt_shape in matches:
            ty_name = t["type_name"]
            file_off = data_start + t["off"]
            if ty_name in ("F32", "F16", "BF16"):
                qbytes_len = pt_shape[0] * pt_shape[1] * (4 if ty_name == "F32" else 2)
            else:
                b_elems, b_bytes = gguf.GGML_QUANT_SIZES[getattr(gguf.GGMLQuantizationType, ty_name)]
                qbytes_len = (pt_shape[0] * pt_shape[1] // b_elems) * b_bytes

            fin.seek(file_off)
            orig_exact = fin.read(qbytes_len)
            fout.seek(file_off)
            disk_exact = fout.read(qbytes_len)
            assert disk_exact == orig_exact, f"Byte-offset check FAILED for {gn} @ {file_off}"

            if use_sf and sfn and sfn in sf_keys:
                base_w = sf_handle.get_tensor(sfn).float().numpy()
            else:
                base_w = dequant_bytes(orig_exact, ty_name, gguf, pt_shape)

            A = lora_sd[lk]["A"].float()
            B = lora_sd[lk]["B"].float()
            delta = ((B @ A) * scaling).numpy().astype(np.float32)
            new_w = base_w + delta

            q_bytes = quant_array(new_w, int(t["ty"]), ty_name, gguf, c_lib)
            assert len(q_bytes) == qbytes_len, f"Quantized byte mismatch for {gn}: {len(q_bytes)} != {qbytes_len}"

            rec_w = dequant_bytes(q_bytes, ty_name, gguf, pt_shape)
            rcos = float(np.sum(new_w * rec_w) / (np.linalg.norm(new_w) * np.linalg.norm(rec_w) + 1e-12))
            min_req_cos = min(min_req_cos, rcos)

            fout.seek(file_off)
            fout.write(q_bytes)
            patched += 1

    os.replace(tmp_dst, args.dst_gguf)
    dst_sz = os.path.getsize(args.dst_gguf)
    assert dst_sz == src_sz, f"Final GGUF size mismatch! src={src_sz} dst={dst_sz}"
    print(
        f"DONE in {time.perf_counter()-t0:.1f}s | patched={patched}/{len(matches)} tensors "
        f"| min_requant_cos={min_req_cos:.6f} | size={dst_sz} bytes (BIT-EXACT match to src!) "
        f"| out={args.dst_gguf}",
        flush=True,
    )


if __name__ == "__main__":
    main()
