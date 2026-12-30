#!/usr/bin/env python3
"""Phase 3A: Ultra-Fast /var/tmp-Buffered Zero-Requant Binary Slice+Splice Builder (~20s/file!).

Builds all 4 SubMoE-Inkling v2 candidates with ZERO re-quantization loss:
  1. v2-Q2XL-S2Attn-K104.gguf         (~7.64 GB): Pure UD-Q2_K_XL (4-bit NVFP4 Loop + Q4_K output)
                                                  + exact 120 S2v3 Thinking Attention LoRA tensors
                                                  + ECRP K=104 mask (+ verified MoRA exp_probs_b.bias if helpful)
  2. v2-Q2XL-S2Attn-K96.gguf          (~7.15 GB): Same at K=96 (-830 MB vs v1!)
  3. v2-S2v3-K104.gguf                (~6.70 GB): Pure-Shrink S2v3 at K=104 (-1.28 GB vs v1!)
  4. ctrl-Blind-Q2XL-S2Attn-K104.gguf (~7.64 GB): Mandatory ablation control — exact same 7.64 GB file
                                                  sliced with BlindON (OFF-profiled) mask instead of ECRP!
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import numpy as np

SCRIPT_DIR = os.path.expanduser("~/submoe-inkling2-loop/scripts")
sys.path.insert(0, SCRIPT_DIR)
from splice_submoe_loop_gguf import parse_gguf_full, align_up

MODELS_DIR = os.path.expanduser("~/submoe-inkling2-loop/models")
Q2XL_GGUF = os.path.join(MODELS_DIR, "Inkling-2-Mini-UD-Q2_K_XL.gguf")
S2V3_GGUF = os.path.join(MODELS_DIR, "Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf")

# Exact 120 Thinking Attention LoRA tensors modified by final_lora.pt (verified bit-exact same type/size in Q2XL & S2v3!)
S2V3_ATTN_LORA_TENSORS = {
    f"blk.{li}.{suf}"
    for li in range(24)
    for suf in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight")
}


def patch_kv_expert_count(kv_raw: bytes, old_k: int, new_k: int) -> bytes:
    buf = bytearray(kv_raw)
    pos = 24
    _, _, nk = struct.unpack_from("<IQQ", buf, 4)
    found = False
    for _ in range(nk):
        klen = struct.unpack_from("<Q", buf, pos)[0]; pos += 8
        key = buf[pos : pos + klen].decode("utf-8", errors="replace"); pos += klen
        vtype = struct.unpack_from("<I", buf, pos)[0]; pos += 4
        if key == "inkling2_loop.expert_count":
            assert vtype == 4, f"Expected uint32 for expert_count, got {vtype}"
            cur_v = struct.unpack_from("<I", buf, pos)[0]
            assert cur_v == old_k, f"Expected expert_count={old_k}, got {cur_v}"
            struct.pack_into("<I", buf, pos, new_k)
            found = True
            pos += 4
        elif vtype in (0, 1, 7):
            pos += 1
        elif vtype in (2, 3):
            pos += 2
        elif vtype in (4, 5, 6):
            pos += 4
        elif vtype in (10, 11, 12):
            pos += 8
        elif vtype == 8:
            slen = struct.unpack_from("<Q", buf, pos)[0]; pos += 8 + slen
        elif vtype == 9:
            et, cnt = struct.unpack_from("<IQ", buf, pos); pos += 12
            if et == 8:
                for _ in range(cnt):
                    slen = struct.unpack_from("<Q", buf, pos)[0]; pos += 8 + slen
            else:
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
                pos += sz * cnt
        else:
            raise ValueError(f"Unknown GGUF vtype {vtype}")
    assert found, "inkling2_loop.expert_count not found in GGUF KV!"
    return bytes(buf)


def build_fast_buffered_gguf(
    base_path: str,
    keep_map: dict,
    keep_k: int,
    out_path: str,
    scratch_dir: str,
    donor_overrides=None,
    donor_path: str = None,
    mora_biases_f32: dict = None,
    max_gb: float = 8.00,
) -> dict:
    """Fast /var/tmp-buffered zero-requantization binary slice+splice GGUF builder."""
    t0 = time.perf_counter()
    base = parse_gguf_full(base_path)
    donor = parse_gguf_full(donor_path) if (donor_path and donor_overrides) else None
    al = base["al"]
    donor_overrides = set(donor_overrides or [])
    mora_biases_f32 = mora_biases_f32 or {}

    kv_patched = patch_kv_expert_count(base["kv_raw"], 128, keep_k)

    plan = []
    cur_off = 0
    sliced_cnt = swapped_cnt = mora_cnt = 0
    for name in base["order"]:
        b_info = base["tensors"][name]
        if name in donor_overrides:
            assert donor is not None
            src_tag, src_g, s_info = "donor", donor, donor["tensors"][name]
            assert (
                s_info["ne"] == b_info["ne"]
                and s_info["ty"] == b_info["ty"]
                and s_info["n_bytes"] == b_info["n_bytes"]
            ), f"Override mismatch on {name}: {s_info} vs {b_info}"
            swapped_cnt += 1
        else:
            src_tag, src_g, s_info = "base", base, b_info

        ne = s_info["ne"]
        is_exp_axis = (
            len(ne) >= 1
            and ne[-1] == 128
            and ("exps" in name or "exp_probs_b" in name or "ffn_gate_inp" in name)
        )
        override_bytes = None
        if is_exp_axis:
            blk = int(name.split(".")[1])
            keep_idx = keep_map[str(blk)]
            assert len(keep_idx) == keep_k
            assert s_info["n_bytes"] % 128 == 0, f"Non-divisible expert tensor {name}: {s_info['n_bytes']}"
            stride = s_info["n_bytes"] // 128
            new_ne = tuple(ne[:-1]) + (keep_k,)
            new_bytes = stride * keep_k
            sliced_cnt += 1
            if "exp_probs_b.bias" in name and str(blk) in mora_biases_f32:
                assert s_info["ty"] == 0 and stride == 4, f"Expected F32 bias on {name}"
                arr = np.asarray(mora_biases_f32[str(blk)], dtype=np.float32)
                assert arr.shape == (keep_k,)
                assert float(arr.std()) > 0.01, f"Refusing near-zero bias override on {name}: std={float(arr.std()):.6f}"
                override_bytes = arr.tobytes()
                assert len(override_bytes) == new_bytes
                mora_cnt += 1
        else:
            keep_idx = None
            stride = 0
            new_ne = ne
            new_bytes = s_info["n_bytes"]

        aligned_bytes = align_up(new_bytes, al)
        plan.append((name, src_tag, src_g, s_info, new_ne, new_bytes, aligned_bytes, cur_off, keep_idx, stride, override_bytes))
        cur_off += aligned_bytes

    tinfo_parts = []
    for name, src_tag, src_g, s_info, new_ne, new_bytes, aligned_bytes, new_off, keep_idx, stride, override_bytes in plan:
        nb = s_info["name_b"]
        tinfo_parts.append(struct.pack("<Q", len(nb)))
        tinfo_parts.append(nb)
        tinfo_parts.append(struct.pack(f"<I{len(new_ne)}QIQ", len(new_ne), *new_ne, s_info["ty"], new_off))
    hdr_raw = kv_patched + b"".join(tinfo_parts)
    data_start = align_up(len(hdr_raw), al)
    hdr_pad = b"\x00" * (data_start - len(hdr_raw))
    total_size = data_start + cur_off

    print(
        f"  [BUILD] {os.path.basename(out_path)} | K={keep_k} | sliced={sliced_cnt} s2attn={swapped_cnt} mora={mora_cnt} "
        f"| size={total_size/1e9:.4f} GB ({total_size/1024**3:.3f} GiB)",
        flush=True,
    )
    assert total_size < max_gb * 1e9, f"Built size {total_size/1e9:.4f} GB >= max {max_gb:.2f} GB!"

    if os.path.exists(out_path) and os.path.getsize(out_path) == total_size:
        try:
            chk = parse_gguf_full(out_path)
            assert chk["file_size"] == total_size and chk["nt"] == base["nt"]
            _ = patch_kv_expert_count(chk["kv_raw"], keep_k, keep_k)
            for name, src_tag, src_g, s_info, new_ne, new_bytes, aligned_bytes, new_off, keep_idx, stride, override_bytes in plan:
                c = chk["tensors"][name]
                assert c["ty"] == s_info["ty"] and c["ne"] == new_ne and c["off"] == new_off
            print(f"  [CACHED & VERIFIED OK] {os.path.basename(out_path)} ({total_size/1e9:.4f} GB) in {time.perf_counter()-t0:.2f}s", flush=True)
            return {
                "path": out_path,
                "keep_k": keep_k,
                "size_gb": round(total_size / 1e9, 4),
                "size_gib": round(total_size / (1024 ** 3), 4),
                "s2v3_attn_tensors": swapped_cnt,
                "mora_bias_layers": mora_cnt,
                "seconds": round(time.perf_counter() - t0, 2),
                "cached": True,
            }
        except Exception as e:
            print(f"  [CACHE INVALID, REBUILDING] {os.path.basename(out_path)}: {e}", flush=True)

    os.makedirs(scratch_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    local_tmp = os.path.join(scratch_dir, os.path.basename(out_path) + ".tmp")

    handles = {"base": open(base["path"], "rb")}
    if donor is not None:
        handles["donor"] = open(donor["path"], "rb")
    try:
        with open(local_tmp, "wb", buffering=16 * 1024 * 1024) as fout:
            fout.write(hdr_raw)
            fout.write(hdr_pad)
            assert fout.tell() == data_start
            for name, src_tag, src_g, s_info, new_ne, new_bytes, aligned_bytes, new_off, keep_idx, stride, override_bytes in plan:
                assert fout.tell() == data_start + new_off
                if override_bytes is not None:
                    fout.write(override_bytes)
                elif keep_idx is None:
                    fin = handles[src_tag]
                    fin.seek(src_g["data_start"] + s_info["off"])
                    rem = new_bytes
                    while rem > 0:
                        chunk = fin.read(min(rem, 16 * 1024 * 1024))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF reading {name}")
                        fout.write(chunk)
                        rem -= len(chunk)
                else:
                    fin = handles[src_tag]
                    fin.seek(src_g["data_start"] + s_info["off"])
                    raw = fin.read(s_info["n_bytes"])
                    assert len(raw) == s_info["n_bytes"]
                    mv = memoryview(raw)
                    out_buf = bytearray(new_bytes)
                    for j, e in enumerate(keep_idx):
                        out_buf[j * stride : (j + 1) * stride] = mv[e * stride : (e + 1) * stride]
                    fout.write(out_buf)
                pad_rem = aligned_bytes - new_bytes
                if pad_rem > 0:
                    fout.write(b"\x00" * pad_rem)
    finally:
        for h in handles.values():
            h.close()

    t_w = time.perf_counter() - t0
    part_path = out_path + ".part"
    subprocess.run(["cp", "-f", local_tmp, part_path], check=True)
    os.replace(part_path, out_path)
    try:
        os.remove(local_tmp)
    except OSError:
        pass

    chk = parse_gguf_full(out_path)
    assert chk["file_size"] == total_size and chk["nt"] == base["nt"], "File size / tensor count mismatch!"
    _ = patch_kv_expert_count(chk["kv_raw"], keep_k, keep_k)
    for name, src_tag, src_g, s_info, new_ne, new_bytes, aligned_bytes, new_off, keep_idx, stride, override_bytes in plan:
        c = chk["tensors"][name]
        assert c["ty"] == s_info["ty"] and c["ne"] == new_ne and c["off"] == new_off, f"Verify failed on {name}"
    print(f"  [VERIFIED OK] {os.path.basename(out_path)} ({total_size/1e9:.4f} GB) write={t_w:.1f}s total={time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "path": out_path,
        "keep_k": keep_k,
        "size_gb": round(total_size / 1e9, 4),
        "size_gib": round(total_size / (1024 ** 3), 4),
        "s2v3_attn_tensors": swapped_cnt,
        "mora_bias_layers": mora_cnt,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase2-dir", default=os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/results/phase2_ecrp_lora_mora"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/submoe-inkling2-loop/v2_pro_eval/pruned_models_v2"))
    ap.add_argument("--scratch-dir", default=os.path.join("/var/tmp", "ink2_build_" + os.environ.get("USER", "u")))
    ap.add_argument("--enable-mora", action="store_true", help="Opt-in MoRA bias override (disabled by default; native donor biases preserved)")
    args = ap.parse_args()

    kmaps = json.load(open(os.path.join(args.phase2_dir, "phase2_keep_maps.json")))
    mora_all = json.load(open(os.path.join(args.phase2_dir, "phase2_mora_biases.json"))) if args.enable_mora else {}

    def get_mora(ktag: str):
        if not args.enable_mora or ktag not in mora_all:
            return None
        return mora_all[ktag]["biases_sliced_f32"] if mora_all[ktag].get("use_mora") else None

    os.makedirs(args.out_dir, exist_ok=True)
    built = {}

    # 0. v2-Q2XL-S2Attn-K108 (~7.89 GB, exact safe floor 128-20 where ECRP_Pure beat BlindON on ALL 5 pillars!)
    if "K108" in kmaps["ecrp"]:
        built["v2-Q2XL-S2Attn-K108"] = build_fast_buffered_gguf(
            Q2XL_GGUF, kmaps["ecrp"]["K108"], 108,
            os.path.join(args.out_dir, "v2-Q2XL-S2Attn-K108.gguf"),
            args.scratch_dir,
            donor_overrides=S2V3_ATTN_LORA_TENSORS, donor_path=S2V3_GGUF,
            mora_biases_f32=get_mora("K108"), max_gb=7.96,
        )
    built["v2-Q2XL-S2Attn-K104"] = build_fast_buffered_gguf(
        Q2XL_GGUF, kmaps["ecrp"]["K104"], 104,
        os.path.join(args.out_dir, "v2-Q2XL-S2Attn-K104.gguf"),
        args.scratch_dir,
        donor_overrides=S2V3_ATTN_LORA_TENSORS, donor_path=S2V3_GGUF,
        mora_biases_f32=get_mora("K104"), max_gb=7.90,
    )
    built["v2-Q2XL-S2Attn-K96"] = build_fast_buffered_gguf(
        Q2XL_GGUF, kmaps["ecrp"]["K96"], 96,
        os.path.join(args.out_dir, "v2-Q2XL-S2Attn-K96.gguf"),
        args.scratch_dir,
        donor_overrides=S2V3_ATTN_LORA_TENSORS, donor_path=S2V3_GGUF,
        mora_biases_f32=get_mora("K96"), max_gb=7.50,
    )
    built["v2-S2v3-K104"] = build_fast_buffered_gguf(
        S2V3_GGUF, kmaps["ecrp"]["K104"], 104,
        os.path.join(args.out_dir, "v2-S2v3-K104.gguf"),
        args.scratch_dir,
        mora_biases_f32=get_mora("K104"), max_gb=7.00,
    )
    built["ctrl-Blind-Q2XL-S2Attn-K104"] = build_fast_buffered_gguf(
        Q2XL_GGUF, kmaps["blind"]["K104"], 104,
        os.path.join(args.out_dir, "ctrl-Blind-Q2XL-S2Attn-K104.gguf"),
        args.scratch_dir,
        donor_overrides=S2V3_ATTN_LORA_TENSORS, donor_path=S2V3_GGUF,
        mora_biases_f32=None, max_gb=7.90,
    )

    manifest_p = os.path.join(args.out_dir, "build_manifest.json")
    json.dump(built, open(manifest_p, "w", encoding="utf-8"), indent=2)
    print(f"\n=== [ALL {len(built)} PHASE 3 GGUFs BUILT & VERIFIED] Manifest: {manifest_p} ===", flush=True)


if __name__ == "__main__":
    main()
