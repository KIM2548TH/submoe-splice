#!/usr/bin/env python3
"""Patch ONLY the ~10 MB dense gate/projection weights from Stage 3 (`stage3_gate_l2l5_*.pt`)
into a copy of the lean 2-site S1ENGR01 binary sidecar (`stage1_clean_55m_l2l5.engram` ->
`stage3_aligned_l2l5.engram`), leaving header, hash_mults, occ_mask, and FP16 tables
100% bit-for-bit identical!
"""
import argparse
import hashlib
import os
import shutil
import struct
import time
import numpy as np
import torch

DENSE_SPEC_ORDER = (
    "e_norm.weight",
    "h_norm.weight",
    "k_proj.weight",
    "q_proj.weight",
    "q_norm.weight",
    "k_norm.weight",
    "out_proj.weight",
)


def sha256_region(path: str, offset: int, length: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        rem = length
        while rem > 0:
            chunk = f.read(min(rem, 4 * 1024 * 1024))
            if not chunk:
                break
            h.update(chunk)
            rem -= len(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-engram", required=True)
    ap.add_argument("--gate-pt", required=True)
    ap.add_argument("--dst-engram", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ck = torch.load(args.gate_pt, map_location="cpu", weights_only=False)
    dense_state = ck["dense_state"]
    print(f"Loaded Stage 3 gate checkpoint: {args.gate_pt} | meta_step={ck['meta'].get('step')} sites={ck['meta'].get('sites')}", flush=True)

    src_sz = os.path.getsize(args.src_engram)
    with open(args.src_engram, "rb") as f:
        hdr = f.read(108)
    fields = struct.unpack("<8sIIIIIIIf8i8iI", hdr)
    magic = fields[0]
    n_sites, n_orders, num_buckets, head_dim, emb_dim, q_dim, hidden_size = fields[1:8]
    max_delta_ratio = fields[8]
    sites = list(fields[9:17])[:n_sites]
    orders = list(fields[17:25])[:n_orders]
    n_mults = fields[25]
    assert magic == b"S1ENGR01", f"Bad magic: {magic!r}"
    assert sites == [2, 5], f"Expected lean 2-site [2, 5], got {sites}"
    print(
        f"S1ENGR01 verified: sites={sites} orders={orders} buckets={num_buckets:,} "
        f"head_dim={head_dim} emb_dim={emb_dim} q_dim={q_dim} hidden={hidden_size} max_ratio={max_delta_ratio}",
        flush=True,
    )

    shapes = (
        ("e_norm.weight", (emb_dim,)),
        ("h_norm.weight", (hidden_size,)),
        ("k_proj.weight", (q_dim, emb_dim)),
        ("q_proj.weight", (q_dim, hidden_size)),
        ("q_norm.weight", (q_dim,)),
        ("k_norm.weight", (q_dim,)),
        ("out_proj.weight", (hidden_size, emb_dim)),
    )
    dense_bytes = sum(int(np.prod(sh)) * 4 for _, sh in shapes)
    occ_bytes = n_orders * num_buckets
    tbl_bytes = n_orders * num_buckets * head_dim * 2
    site_bytes = 64 + dense_bytes + occ_bytes + tbl_bytes
    expected_sz = 108 + n_sites * site_bytes
    assert src_sz == expected_sz, f"File size mismatch: {src_sz} != {expected_sz}"

    tmp_dst = args.dst_engram + ".tmp"
    shutil.copy2(args.src_engram, tmp_dst)

    table_regions = []
    with open(tmp_dst, "r+b") as f:
        for si, li in enumerate(sites):
            site_off = 108 + si * site_bytes
            dense_off = site_off + 64
            tbl_off = dense_off + dense_bytes
            table_regions.append((li, tbl_off, occ_bytes + tbl_bytes))

            f.seek(dense_off)
            old_bytes = f.read(dense_bytes)
            old_f32 = np.frombuffer(old_bytes, dtype="<f4")

            new_parts = []
            sd = dense_state[str(li)]
            pos = 0
            diffs = []
            for kn, exp_sh in shapes:
                arr = sd[kn].detach().cpu().float().contiguous().numpy().astype("<f4")
                assert arr.shape == exp_sh, f"Site {li} {kn}: {arr.shape} != {exp_sh}"
                n_el = arr.size
                old_sl = old_f32[pos : pos + n_el]
                rel_diff = float(np.linalg.norm(arr.ravel() - old_sl) / max(np.linalg.norm(old_sl), 1e-8))
                diffs.append(f"{kn.split('.')[0]}:{rel_diff:.4f}")
                pos += n_el
                new_parts.append(arr.tobytes())
            new_blob = b"".join(new_parts)
            assert len(new_blob) == dense_bytes

            f.seek(dense_off)
            f.write(new_blob)
            print(f"  Patched Site L{li}: dense={dense_bytes:,} B | rel_dW: {' '.join(diffs)}", flush=True)

    os.replace(tmp_dst, args.dst_engram)
    dst_sz = os.path.getsize(args.dst_engram)
    assert dst_sz == src_sz, f"Patched size mismatch: {dst_sz} != {src_sz}"

    # Bit-exact verification that header + mults + occ_mask + tables_fp16 are 100% untouched!
    assert sha256_region(args.src_engram, 0, 108) == sha256_region(args.dst_engram, 0, 108), "Header changed!"
    for li, toff, tlen in table_regions:
        h_src = sha256_region(args.src_engram, toff, tlen)
        h_dst = sha256_region(args.dst_engram, toff, tlen)
        assert h_src == h_dst, f"Site L{li} occ+tables changed!"
        print(f"  Verified Site L{li} occ+tables bit-exact SHA-256: {h_dst[:16]}... == {h_src[:16]}...", flush=True)

    print(f"DONE: {args.dst_engram} ({dst_sz:,} B = {dst_sz/1e9:.3f} GB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
