#!/usr/bin/env python3
"""In-place 10 KB restore of exact sliced exp_probs_b.bias[keep_idx] from donor GGUFs.

Restores blk.{0..23}.exp_probs_b.bias in-place (exact same file offset & byte length)
using the real F32 router biases from UD-Q2_K_XL (for Q2XL models) or S2v3 (for v2-S2v3-K104),
then strictly verifies std(exp_probs_b.bias) > 0.01 across ALL 24 layers of ALL 5 GGUFs!
"""
import json
import os
import sys
import numpy as np

SCRIPT_DIR = os.path.expanduser("~/submoe-inkling2-loop/scripts")
sys.path.insert(0, SCRIPT_DIR)
from splice_submoe_loop_gguf import parse_gguf_full

MODELS_DIR = os.path.expanduser("~/submoe-inkling2-loop/models")
Q2XL_GGUF = os.path.join(MODELS_DIR, "Inkling-2-Mini-UD-Q2_K_XL.gguf")
S2V3_GGUF = os.path.join(MODELS_DIR, "Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf")
PRUNED_DIR = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/pruned_models_v2")
KMAPS_PATH = os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/results/phase2_ecrp_lora_mora/phase2_keep_maps.json")


def read_f32_tensor(gguf_info: dict, name: str) -> np.ndarray:
    t = gguf_info["tensors"][name]
    assert t["ty"] == 0, f"Expected F32 (ty=0) for {name}, got ty={t['ty']}"
    exact_bytes = int(np.prod(t["ne"])) * 4
    assert t["n_bytes"] >= exact_bytes
    with open(gguf_info["path"], "rb") as f:
        f.seek(gguf_info["data_start"] + t["off"])
        raw = f.read(exact_bytes)
    assert len(raw) == exact_bytes
    return np.frombuffer(raw, dtype=np.float32).copy()


def patch_biases_inplace(target_path: str, base_info: dict, keep_map: dict, keep_k: int) -> None:
    tgt = parse_gguf_full(target_path)
    patched = 0
    with open(target_path, "r+b") as f:
        for li in range(24):
            tname = f"blk.{li}.exp_probs_b.bias"
            keep_idx = keep_map[str(li)]
            assert len(keep_idx) == keep_k
            src_vec = read_f32_tensor(base_info, tname)
            assert src_vec.shape == (128,), f"Expected 128 in base {tname}, got {src_vec.shape}"
            sliced = np.ascontiguousarray(src_vec[keep_idx], dtype=np.float32)
            tinfo = tgt["tensors"][tname]
            assert tinfo["ty"] == 0 and tuple(tinfo["ne"]) == (keep_k,) and tinfo["n_bytes"] >= keep_k * 4, f"Mismatch {tname}: {tinfo}"
            f.seek(tgt["data_start"] + tinfo["off"])
            f.write(sliced.tobytes())
            patched += 1
        f.flush()
        os.fsync(f.fileno())
    print(f"[PATCHED IN-PLACE] {os.path.basename(target_path)}: {patched}/24 exp_probs_b.bias restored", flush=True)


def verify_all_biases(models_spec: list) -> None:
    print("\n=== [MANDATORY BINARY VERIFICATION: exp_probs_b.bias ON ALL 5 GGUFs] ===", flush=True)
    for fname, base_info, keep_map, keep_k in models_spec:
        fpath = os.path.join(PRUNED_DIR, fname)
        info = parse_gguf_full(fpath)
        stds = []
        max_diff = 0.0
        for li in range(24):
            tname = f"blk.{li}.exp_probs_b.bias"
            vec = read_f32_tensor(info, tname)
            assert vec.shape == (keep_k,), f"{fname} {tname} shape {vec.shape} != ({keep_k},)"
            st = float(vec.std())
            stds.append(st)
            assert st > 0.01, f"SANITY FAIL: {fname} L{li} std={st:.6f} <= 0.01!"
            ref = read_f32_tensor(base_info, tname)[keep_map[str(li)]]
            max_diff = max(max_diff, float(np.max(np.abs(vec - ref))))
        assert max_diff == 0.0, f"BIT-EXACT FAIL: {fname} max_diff={max_diff}"
        print(
            f"  [PASS] {fname:36s} | K={keep_k:3d} | min_std={min(stds):.4f} max_std={max(stds):.4f} | "
            f"bit_exact_diff={max_diff:.1e}",
            flush=True,
        )


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmaps", default=KMAPS_PATH)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    kmaps = json.load(open(args.kmaps))
    q2xl = parse_gguf_full(Q2XL_GGUF)
    s2v3 = parse_gguf_full(S2V3_GGUF)

    to_patch = [
        ("v2-Q2XL-S2Attn-K108.gguf", q2xl, kmaps["ecrp"]["K108"], 108),
        ("v2-Q2XL-S2Attn-K104.gguf", q2xl, kmaps["ecrp"]["K104"], 104),
        ("v2-Q2XL-S2Attn-K96.gguf",  q2xl, kmaps["ecrp"]["K96"],  96),
        ("v2-S2v3-K104.gguf",        s2v3, kmaps["ecrp"]["K104"], 104),
    ]
    if not args.verify_only:
        for fname, base_info, km, kk in to_patch:
            patch_biases_inplace(os.path.join(PRUNED_DIR, fname), base_info, km, kk)

    all_five = to_patch + [
        ("ctrl-Blind-Q2XL-S2Attn-K104.gguf", q2xl, kmaps["blind"]["K104"], 104),
    ]
    verify_all_biases(all_five)


if __name__ == "__main__":
    main()
