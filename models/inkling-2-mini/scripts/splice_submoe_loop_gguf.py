#!/usr/bin/env python3
"""Zero-Requantize T42-Safe GGUF Tensor Splicer for SubMoE-Loop (< 8.00 GB).

Combines raw quantized tensors (including custom type T42 / NVFP4 / MXFP4 / IQ2_S / IQ1_S)
from a base GGUF (UD-IQ1_S, 7.764 GB) and upgrade donor GGUFs (UD-Q2_K_XL, UD-IQ1_M)
with 100% bit-exact preservation of GGUF KV metadata (arch, tokenizer, chat_template)
and ZERO requantization.
"""
import argparse
import hashlib
import os
import struct
import time

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
}


def parse_gguf_full(path: str):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Bad magic in {path}: {magic}"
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

        kv_end = f.tell()
        f.seek(0)
        kv_raw = f.read(kv_end)

        raw_tensors = []
        for _ in range(nt):
            name_b = rd_s()
            name = name_b.decode("utf-8", errors="replace")
            nd = struct.unpack("<I", f.read(4))[0]
            ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            raw_tensors.append((name, name_b, tuple(int(x) for x in ne), int(ty), int(off)))
        data_start = (f.tell() + al - 1) // al * al

    file_size = os.path.getsize(path)
    offs = sorted(t[4] for t in raw_tensors) + [file_size - data_start]
    sz_by_off = {a: b - a for a, b in zip(offs, offs[1:])}
    order = []
    tmap = {}
    for name, name_b, ne, ty, off in raw_tensors:
        info = {
            "name": name,
            "name_b": name_b,
            "ne": ne,
            "ty": ty,
            "type_name": GGML_TYPES.get(ty, f"T{ty}"),
            "off": off,
            "n_bytes": int(sz_by_off[off]),
        }
        order.append(name)
        tmap[name] = info
    return {
        "path": path,
        "ver": ver,
        "nt": nt,
        "nk": nk,
        "al": al,
        "kv_raw": kv_raw,
        "data_start": data_start,
        "file_size": file_size,
        "order": order,
        "tensors": tmap,
    }


def align_up(x: int, al: int) -> int:
    return (x + al - 1) // al * al


# Curated SubMoE-Loop (< 8.00 GB) zero-requantize recipes on top of UD-IQ1_S (7.7643 GB)
RECIPES = {
    # Recipe A: DownCore (~7.978 GB = 7.430 GiB)
    # Protects 3x Loop Core exit/mid down_exps (L11, L17 -> NVFP4, plus L9 already NVFP4)
    # + L17 gate_up (IQ2_XS from 1M) + ALL 3 attention tensors at UD-Q2_K_XL precision!
    "downcore": {
        "q2": [
            "blk.11.ffn_down_exps.weight",
            "blk.17.ffn_down_exps.weight",
            "blk.4.attn_k.weight",
            "blk.20.attn_v.weight",
            "blk.21.attn_rel.weight",
        ],
        "1m": [
            "blk.17.ffn_gate_up_exps.weight",
        ],
    },
    # Recipe B: CoreGU (~7.928 GB = 7.384 GiB)
    # Protects ALL 6 Loop Core gate_up_exps (L8, L9, L10, L11, L15, L17 -> UD-Q2_K_XL)
    # + ALL 3 attention tensors + output.weight (Q4_K)!
    "coregu": {
        "q2": [
            "blk.8.ffn_gate_up_exps.weight",
            "blk.9.ffn_gate_up_exps.weight",
            "blk.10.ffn_gate_up_exps.weight",
            "blk.11.ffn_gate_up_exps.weight",
            "blk.15.ffn_gate_up_exps.weight",
            "blk.17.ffn_gate_up_exps.weight",
            "blk.4.attn_k.weight",
            "blk.20.attn_v.weight",
            "blk.21.attn_rel.weight",
            "output.weight",
        ],
        "1m": [],
    },
    # Recipe C: HybridExit (~7.978 GB = 7.430 GiB)
    # Protects Loop Exit L17 full Q2_K_XL (down NVFP4 + gate_up IQ2_S) + Loop Core L9/L11/L15 gate_up
    # + output.weight Q4_K + ALL 3 attention tensors!
    "hybrid": {
        "q2": [
            "blk.17.ffn_down_exps.weight",
            "blk.17.ffn_gate_up_exps.weight",
            "blk.9.ffn_gate_up_exps.weight",
            "blk.11.ffn_gate_up_exps.weight",
            "blk.15.ffn_gate_up_exps.weight",
            "blk.4.attn_k.weight",
            "blk.20.attn_v.weight",
            "blk.21.attn_rel.weight",
            "output.weight",
        ],
        "1m": [],
    },
}


def copy_range(fin, fout, offset: int, n_bytes: int, chunk: int = 8 * 1024 * 1024):
    fin.seek(offset)
    rem = n_bytes
    while rem > 0:
        buf = fin.read(min(chunk, rem))
        if not buf:
            raise EOFError(f"Unexpected EOF at offset {offset}, remaining {rem}")
        fout.write(buf)
        rem -= len(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-1s", required=True)
    ap.add_argument("--donor-q2", required=True)
    ap.add_argument("--donor-1m", default="")
    ap.add_argument("--recipe", choices=sorted(RECIPES.keys()), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-gb", type=float, default=8.00)
    args = ap.parse_args()

    t0 = time.perf_counter()
    base = parse_gguf_full(args.base_1s)
    q2 = parse_gguf_full(args.donor_q2)
    d1m = parse_gguf_full(args.donor_1m) if args.donor_1m else None
    al = base["al"]

    rec = RECIPES[args.recipe]
    pick = {}
    for name in rec["q2"]:
        assert name in q2["tensors"], f"Missing {name} in q2 donor"
        pick[name] = ("q2", q2)
    for name in rec["1m"]:
        assert d1m is not None and name in d1m["tensors"], f"Missing {name} in 1m donor"
        pick[name] = ("1m", d1m)

    # Plan tensor table & offsets
    plan = []
    cur_off = 0
    upgraded = 0
    for name in base["order"]:
        b_info = base["tensors"][name]
        if name in pick:
            src_tag, src_g = pick[name]
            s_info = src_g["tensors"][name]
            assert s_info["ne"] == b_info["ne"], f"Shape mismatch {name}: {s_info['ne']} != {b_info['ne']}"
            upgraded += 1
        else:
            src_tag, src_g, s_info = "1s", base, b_info
        n_bytes = align_up(s_info["n_bytes"], al)
        plan.append((name, src_tag, src_g, s_info, cur_off, n_bytes))
        cur_off += n_bytes

    # Build new tensor info table bytes
    tinfo_parts = []
    for name, src_tag, src_g, s_info, new_off, _ in plan:
        nb = s_info["name_b"]
        ne = s_info["ne"]
        tinfo_parts.append(struct.pack("<Q", len(nb)))
        tinfo_parts.append(nb)
        tinfo_parts.append(struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, s_info["ty"], new_off))
    tinfo_raw = b"".join(tinfo_parts)

    hdr_raw = base["kv_raw"] + tinfo_raw
    data_start = align_up(len(hdr_raw), al)
    hdr_pad = b"\x00" * (data_start - len(hdr_raw))
    total_size = data_start + cur_off

    print(
        f"Recipe={args.recipe} | base={base['file_size']/1e9:.4f} GB -> spliced={total_size/1e9:.4f} GB "
        f"({total_size/1024**3:.4f} GiB) | upgraded={upgraded} tensors",
        flush=True,
    )
    for name, src_tag, _, s_info, _, nb in plan:
        if src_tag != "1s":
            b_info = base["tensors"][name]
            print(
                f"  [UP {src_tag}] {name:34s} {b_info['type_name']:7s}({b_info['n_bytes']/1e6:6.2f}M) -> "
                f"{s_info['type_name']:7s}({s_info['n_bytes']/1e6:6.2f}M)",
                flush=True,
            )

    assert total_size < args.max_gb * 1e9, f"Spliced size {total_size/1e9:.4f} GB >= max {args.max_gb:.2f} GB!"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_out = args.out + ".tmp"
    handles = {"1s": open(base["path"], "rb"), "q2": open(q2["path"], "rb")}
    if d1m is not None:
        handles["1m"] = open(d1m["path"], "rb")
    try:
        with open(tmp_out, "wb") as fout:
            fout.write(hdr_raw)
            fout.write(hdr_pad)
            assert fout.tell() == data_start
            for name, src_tag, src_g, s_info, new_off, aligned_bytes in plan:
                assert fout.tell() == data_start + new_off
                copy_range(handles[src_tag], fout, src_g["data_start"] + s_info["off"], s_info["n_bytes"])
                pad_rem = aligned_bytes - s_info["n_bytes"]
                if pad_rem > 0:
                    fout.write(b"\x00" * pad_rem)
    finally:
        for h in handles.values():
            h.close()

    os.replace(tmp_out, args.out)
    # Re-parse output to verify 100% header integrity!
    chk = parse_gguf_full(args.out)
    assert chk["file_size"] == total_size and chk["nt"] == base["nt"]
    for name, src_tag, src_g, s_info, new_off, _ in plan:
        c = chk["tensors"][name]
        assert c["ty"] == s_info["ty"] and c["ne"] == s_info["ne"] and c["off"] == new_off
    print(f"VERIFIED OK: {args.out} ({total_size/1e9:.4f} GB, {total_size:,} B) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
