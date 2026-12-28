#!/usr/bin/env python3
"""Export Stage 1 Clean Engram (stage1_clean_55m_final.pt) to mmap-ready binary sidecar
for llama.cpp `--engram-file` (0 MB GPU table VRAM, exact EMNLP 2026 occupancy masking).

Binary format `S1ENGR01`:
  - 128-byte header
  - Per site (layers 2, 5, 18):
      * int64[4]   hash_mults (exact signed int64 wraparound)
      * float32    e_norm[256], h_norm[2304], k_proj[256,256], q_proj[256,2304],
                   q_norm[256], k_norm[256], out_proj[2304,256]
      * uint8      occ_mask[4, num_buckets]  (1 if hit_counts > 0 else 0)
      * float16    tables_fp16[4, num_buckets, 64] (pre-zeroed where occ_mask == 0)
"""
import hashlib
import os
import struct
import time
import numpy as np
import torch

ROOT = os.path.expanduser("~/submoe-inkling2-loop")
CKPT_IN = os.path.join(ROOT, "ckpts", "stage1_clean_55m_final.pt")
OUT_BIN = os.path.join(ROOT, "ckpts", "stage1_clean_55m_final.engram")


def main():
    t0 = time.perf_counter()
    print(f"Loading {CKPT_IN}...", flush=True)
    ck = torch.load(CKPT_IN, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    sites = [int(x) for x in meta["sites"]]
    n_orders = [int(x) for x in meta["n_orders"]]
    num_buckets = int(meta["num_buckets"])
    head_dim = int(meta["head_dim"])
    emb_dim = head_dim * len(n_orders)
    q_dim = 256
    max_delta_ratio = float(meta["max_delta_ratio"])
    assert len(n_orders) == 4 and max(n_orders) <= 8, f"Unexpected n_orders: {n_orders}"
    assert len(sites) <= 8

    first_sd = ck["state"][str(sites[0])]
    hidden_size = int(first_sd["out_proj.weight"].shape[0])
    n_mults = len(meta["hash_mults"][0])
    assert n_mults >= max(n_orders) and n_mults <= 8, f"Unexpected n_mults={n_mults}"
    print(
        f"Exporting S1ENGR01: sites={sites} n_orders={n_orders} n_mults={n_mults} buckets={num_buckets:,} "
        f"head_dim={head_dim} emb_dim={emb_dim} q_dim={q_dim} hidden={hidden_size} max_ratio={max_delta_ratio}",
        flush=True,
    )

    site_arr = sites + [-1] * (8 - len(sites))
    ord_arr = n_orders + [0] * (8 - len(n_orders))
    hdr = struct.pack(
        "<8sIIIIIIIf8i8iI",
        b"S1ENGR01",
        len(sites),
        len(n_orders),
        num_buckets,
        head_dim,
        emb_dim,
        q_dim,
        hidden_size,
        max_delta_ratio,
        *site_arr,
        *ord_arr,
        n_mults,
    )
    assert len(hdr) == 108, f"Header len={len(hdr)}"

    tmp_p = OUT_BIN + ".tmp"
    with open(tmp_p, "wb") as f:
        f.write(hdr)
        for si, li in enumerate(sites):
            sd = ck["state"][str(li)]
            raw_mults = [int(np.uint64(m)) for m in meta["hash_mults"][si]]
            assert len(raw_mults) == n_mults
            mults = np.array(raw_mults + [0] * (8 - n_mults), dtype="<u8")
            f.write(mults.tobytes())

            for kn, exp_shape in (
                ("e_norm.weight", (emb_dim,)),
                ("h_norm.weight", (hidden_size,)),
                ("k_proj.weight", (q_dim, emb_dim)),
                ("q_proj.weight", (q_dim, hidden_size)),
                ("q_norm.weight", (q_dim,)),
                ("k_norm.weight", (q_dim,)),
                ("out_proj.weight", (hidden_size, emb_dim)),
            ):
                arr = sd[kn].detach().float().contiguous().numpy().astype("<f4")
                assert arr.shape == exp_shape, f"Site {li} {kn}: {arr.shape} != {exp_shape}"
                f.write(arr.tobytes())

            hc = sd["hit_counts"].detach().cpu().numpy()
            assert hc.shape == (len(n_orders), num_buckets)
            occ = (hc > 0).astype(np.uint8)
            f.write(occ.tobytes())
            occ_pct = 100.0 * float(occ.mean())

            for oi in range(len(n_orders)):
                tbl = sd[f"tables.{oi}.weight"].detach().float().contiguous().numpy()
                assert tbl.shape == (num_buckets, head_dim)
                # Pre-bake EMNLP 2026 Occupancy Masking directly into FP16 table!
                tbl *= occ[oi][:, None].astype(np.float32)
                f.write(tbl.astype("<f2").tobytes())
            print(f"  Site L{li:2d}: occ={occ_pct:.2f}% mults={mults.tolist()} written OK", flush=True)

    os.replace(tmp_p, OUT_BIN)
    sz = os.path.getsize(OUT_BIN)
    print(f"DONE: {OUT_BIN} ({sz/1e9:.3f} GB, {sz:,} B) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
