"""Comprehensive unit tests for SubMoE-Splice (runs cleanly on CPU with zero GPU needed)."""

import os
import struct
import tempfile
import unittest
import numpy as np

from submoe.calibrator import (
    build_coactivation_partners,
    compute_hot_cold_indices,
    verify_zero_loss_permutation,
)
from submoe.gguf_splicer import GGUFReader, ZeroRequantRowSplicer
from submoe.gguf_tensor_splicer import ZeroRequantTensorSplicer, parse_gguf_header_raw, select_boundary_moe_tensors
from submoe.spliced_loader import SplicedLayerRunner, compute_effective_read_bpw
from submoe.bench_cli import estimate_hit_rate
from submoe.serve_cli import select_llama_profile
from submoe.offload_engine import (
    HybridOffloadScheduler,
    LFRUCoActCache,
    OffloadBudget,
    adaptive_topk_select,
    amdahl_roofline_speedup,
)


def _quantize_q8_0_rows(mat_f32: np.ndarray) -> bytes:
    """Packs float32 array (last dim multiple of 32) into exact GGML Q8_0 blocks (34B / 32 elems)."""
    flat = mat_f32.reshape(-1, 32).astype(np.float32)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float16)
    inv_d = np.where(scales.astype(np.float32) > 0, 1.0 / scales.astype(np.float32), 0.0)
    qs = np.clip(np.rint(flat * inv_d), -127, 127).astype(np.int8)
    out = np.empty((flat.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def _write_synthetic_moe_gguf(
    path: str,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    gate_up_type: str = "q8_0",
    down_type: str = "q8_0",
    extra_tensors: list | None = None,
) -> None:
    """
    Writes a valid GGUF v3 file with 3D MoE tensors:
      blk.0.ffn_gate_exps.weight : shape (d_model, d_ff, E) in GGML dims
      blk.0.ffn_up_exps.weight   : shape (d_model, d_ff, E) in GGML dims
      blk.0.ffn_down_exps.weight : shape (d_ff, d_model, E) in GGML dims
    Input numpy arrays have shape (E, d_ff, d_model) for gate/up and (E, d_model, d_ff) for down.
    """
    type_ids = {"f32": 0, "f16": 1, "q8_0": 8}

    def encode(arr: np.ndarray, tname: str) -> bytes:
        if tname == "f32":
            return arr.astype(np.float32).tobytes()
        if tname == "f16":
            return arr.astype(np.float16).tobytes()
        if tname == "q8_0":
            return _quantize_q8_0_rows(arr)
        raise ValueError(tname)

    E, d_ff, d_model = w_gate.shape
    specs = [
        ("blk.0.ffn_gate_exps.weight", (d_model, d_ff, E), type_ids[gate_up_type], encode(w_gate, gate_up_type)),
        ("blk.0.ffn_up_exps.weight", (d_model, d_ff, E), type_ids[gate_up_type], encode(w_up, gate_up_type)),
        ("blk.0.ffn_down_exps.weight", (d_ff, d_model, E), type_ids[down_type], encode(w_down, down_type)),
    ]
    if extra_tensors:
        for name, dims, tname, arr in extra_tensors:
            specs.append((name, dims, type_ids[tname], encode(arr, tname)))
    align = 32
    with open(path, "wb") as f:
        # GGUF v3 header: magic, version=3, n_tensors=3, n_kv=1 (general.alignment)
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(specs), 1))
        k = b"general.alignment"
        f.write(struct.pack("<Q", len(k)) + k + struct.pack("<II", 4, align))

        rel_off = 0
        padded_blobs = []
        for name, dims, tid, blob in specs:
            nb = name.encode("utf-8")
            f.write(struct.pack("<Q", len(nb)) + nb)
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack(f"<{len(dims)}Q", *dims))
            f.write(struct.pack("<IQ", tid, rel_off))
            pad = (-len(blob)) % align
            padded_blobs.append(blob + b"\x00" * pad)
            rel_off += len(blob) + pad

        hdr_pad = (-f.tell()) % align
        f.write(b"\x00" * hdr_pad)
        for pb in padded_blobs:
            f.write(pb)


class TestSubMoESplice(unittest.TestCase):
    def test_zero_loss_permutation_exactness(self):
        rng = np.random.default_rng(42)
        d_model, d_ff = 128, 512
        w_gate = rng.standard_normal((d_ff, d_model), dtype=np.float64) * 0.02
        w_up = rng.standard_normal((d_ff, d_model), dtype=np.float64) * 0.02
        w_down = rng.standard_normal((d_model, d_ff), dtype=np.float64) * 0.02
        x = rng.standard_normal((4, d_model), dtype=np.float64)
        perm = rng.permutation(d_ff)
        err = verify_zero_loss_permutation(w_gate, w_up, w_down, x, perm)
        self.assertLess(err, 1e-12, f"Zero-loss permutation error too large: {err}")

    def test_hot_cold_classifier_partition(self):
        rng = np.random.default_rng(7)
        energy = rng.random((4, 16, 512)).astype(np.float32)
        hot, cold = compute_hot_cold_indices(energy, hot_frac=160 / 512)
        self.assertEqual(hot.shape, (4, 16, 160))
        self.assertEqual(cold.shape, (4, 16, 352))
        # Verify disjoint union covers all 512 neurons
        merged = np.sort(np.concatenate([hot[0, 0], cold[0, 0]]))
        np.testing.assert_array_equal(merged, np.arange(512))

    def test_coactivation_partner_builder(self):
        coact = np.zeros((1, 8, 8), dtype=np.int32)
        coact[0, 0, 0] = 100
        coact[0, 0, 3] = 65  # 65% co-activation
        coact[0, 0, 5] = 40  # 40% co-activation
        coact[0, 0, 7] = 10  # below 35% threshold
        partners = build_coactivation_partners(coact, min_prob=0.35, top_m=2)
        self.assertEqual(partners[0][0], [3, 5])

    def test_lfru_coact_cache_eviction_and_prefetch(self):
        cache = LFRUCoActCache(capacity=4, tie_break_window=2, partner_map={10: [11, 12]})
        # Fill 4 slots; make expert 1 hot (freq=5) and expert 2 cold (freq=1)
        for _ in range(5):
            cache.access(1)
        cache.access(2)
        cache.access(3)
        cache.access(4)
        # Oldest two are 2 (freq=1) and 3 (freq=1), since 1 moved to MRU on repeat accesses -> evicts 2
        hit, slot, evicted = cache.access(10)
        self.assertFalse(hit)
        self.assertEqual(evicted, 2)
        recs = cache.recommend_prefetches([10], max_prefetch=2)
        self.assertEqual(recs, [11, 12])

    def test_4gb_124k_offload_budget_math(self):
        b124 = OffloadBudget(total_vram_mb=4096.0, context_len=126976)
        self.assertAlmostEqual(b124.deltanet_state_mb, 60.0, places=1)
        self.assertAlmostEqual(b124.kv_cache_mb, 697.5, places=1)  # 697.5 MiB (~731 MB) for 124K Q4_0 KV
        self.assertGreater(b124.moe_cache_mb, 1100.0)
        slots_a3 = b124.slots_per_layer(num_layers=40, expert_params=3 * 512 * 2048, stored_bpw=2.88)
        self.assertGreaterEqual(slots_a3, 25)

    def test_amdahl_roofline(self):
        sp_27 = amdahl_roofline_speedup(f_moe=0.85, load_reduction=0.267, overhead=0.06)
        sp_65 = amdahl_roofline_speedup(f_moe=0.85, load_reduction=0.645, overhead=0.06)
        self.assertAlmostEqual(sp_27, 1.20, places=2)
        self.assertAlmostEqual(sp_65, 1.95, places=2)

    def test_adaptive_topk_expert_skip_and_renorm(self):
        exps = [10, 20, 30, 40, 50, 60, 70, 80]
        weights = [0.35, 0.25, 0.16, 0.10, 0.06, 0.04, 0.025, 0.015]
        kept_e, kept_w = adaptive_topk_select(exps, weights, min_k=4, rel_threshold=0.25)
        # Cutoff = 0.35 * 0.25 = 0.0875 -> keeps top 4 strictly, drops 50..80, preserves weight sum!
        self.assertEqual(kept_e, [10, 20, 30, 40])
        self.assertAlmostEqual(sum(kept_w), sum(weights), places=6)

    def test_hybrid_gpu_cpu_scheduler_latency(self):
        cache = LFRUCoActCache(capacity=8, partner_map={1: [9], 2: [10]})
        for e in (1, 2, 3, 4, 5, 6):
            cache.access(e)
        sched = HybridOffloadScheduler(cache, promote_min_freq=2, max_lookahead_prefetch=2)
        plan = sched.plan_layer([1, 2, 3, 4, 5, 6, 77, 88])
        self.assertEqual(plan.gpu_hit_experts, [1, 2, 3, 4, 5, 6])
        self.assertEqual(plan.cpu_miss_experts, [77, 88])
        self.assertEqual(plan.async_promote_experts, [])  # 1st miss not promoted yet
        self.assertEqual(plan.lookahead_prefetch_experts, [9, 10])
        sync_ms, hyb_ms = sched.estimate_step_latency_ms(
            n_gpu_hits=6, n_cpu_misses=2, gpu_ms_per_expert=0.01, cpu_ms_per_expert=0.10, pcie_ms_per_expert=0.15
        )
        self.assertLess(hyb_ms, sync_ms)

    def test_bench_hit_rate_anchors_and_serve_profiles(self):
        self.assertAlmostEqual(estimate_hit_rate(16), 0.599, places=3)
        self.assertAlmostEqual(estimate_hit_rate(28), 0.718, places=3)
        self.assertAlmostEqual(estimate_hit_rate(35), 0.745, places=3)
        p4 = select_llama_profile(4096, ctx=131072, enable_mtp=True)
        self.assertIn("-cmoe", p4["flags"])
        self.assertIn("-ctkd", p4["flags"])
        self.assertEqual(p4["mtp_n_max"], 1)
        p16 = select_llama_profile(16384, ctx=131072, enable_mtp=True)
        self.assertNotIn("-cmoe", p16["flags"])
        self.assertEqual(p16["mtp_n_max"], 3)

    def test_effective_bpw_accounting_honesty(self):
        # Verify A3 (31.25% Q4_K_S ~4.62b + 68.75% IQ2_S ~2.50b, W_down=2.50b, 46.4% cold skip):
        # Stored = 2.88 bpw | Actual implemented W_up-only skip = 2.63 bpw | Theoretical W_up+W_down = 2.33 bpw
        hot_frac = 160 / 512
        gate_up_bpw = hot_frac * 4.55 + (1.0 - hot_frac) * 2.50  # ~3.14 bpw
        # Wait: exact G10 stored is 2.88 -> (3.07 + 3.07 + 2.50)/3 = 2.88
        stats = compute_effective_read_bpw(
            gate_bpw=3.07, up_bpw=3.07, down_bpw=2.50,
            hot_frac=hot_frac, hot_bpw=4.32, cold_bpw=2.50, cold_skip_frac=0.464,
        )
        self.assertAlmostEqual(stats["stored_bpw"], 2.88, places=2)
        self.assertAlmostEqual(stats["eff_bpw_wup_skip"], 2.61, delta=0.04)
        self.assertAlmostEqual(stats["eff_bpw_theoretical_up_down"], 2.35, delta=0.04)
        self.assertGreater(stats["eff_bpw_wup_skip"], stats["eff_bpw_theoretical_up_down"])

    def test_spliced_artifact_end_to_end_z_unperm_exactness(self):
        """
        Proves end-to-end execution directly from ZeroRequantRowSplicer `.bin` + `indices.npz`
        files using `z_unperm` scatter into 100% untouched `ffn_down_exps.weight` blocks
        matches the unpermuted reference to machine precision (max abs err < 1e-5).
        Runs self-contained on ANY machine via valid synthetic GGUF v3 files (zero skips!).
        """
        rng = np.random.default_rng(123)
        E, d_ff, d_model = 4, 64, 128
        w_gate = (rng.standard_normal((E, d_ff, d_model)) * 0.05).astype(np.float32)
        w_up = (rng.standard_normal((E, d_ff, d_model)) * 0.05).astype(np.float32)
        w_down = (rng.standard_normal((E, d_model, d_ff)) * 0.05).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpd:
            hot_gguf = os.path.join(tmpd, "hot_f16.gguf")
            cold_gguf = os.path.join(tmpd, "cold_q8.gguf")
            # Hot = f16 (16 bpw), Cold = q8_0 (8.5 bpw) -> genuine mixed-precision row splice!
            _write_synthetic_moe_gguf(hot_gguf, w_gate, w_up, w_down, gate_up_type="f16", down_type="f16")
            _write_synthetic_moe_gguf(cold_gguf, w_gate, w_up, w_down, gate_up_type="q8_0", down_type="q8_0")

            hot_reader = GGUFReader(hot_gguf)
            cold_reader = GGUFReader(cold_gguf)
            tg_h = hot_reader.tensors["blk.0.ffn_gate_exps.weight"]
            tg_c = cold_reader.tensors["blk.0.ffn_gate_exps.weight"]
            td_c = cold_reader.tensors["blk.0.ffn_down_exps.weight"]

            n_hot = 20  # 31.25% of 64
            hot_idx = np.zeros((E, n_hot), dtype=np.int64)
            cold_idx = np.zeros((E, d_ff - n_hot), dtype=np.int64)
            for e in range(E):
                perm = rng.permutation(d_ff)
                hot_idx[e] = perm[:n_hot]
                cold_idx[e] = perm[n_hot:]

            splice_dir = os.path.join(tmpd, "spliced")
            splicer = ZeroRequantRowSplicer(hot_gguf, cold_gguf)
            splicer.splice_layer(0, hot_idx, cold_idx, splice_dir)

            runner = SplicedLayerRunner(
                spliced_dir=splice_dir, layer_idx=0, cold_gguf_path=cold_gguf,
                hot_type=tg_h.tname, cold_type=tg_c.tname,
                hot_row_bytes=tg_h.row_bytes, cold_row_bytes=tg_c.row_bytes,
                d_model=d_model,
            )
            x = rng.standard_normal(d_model).astype(np.float32) * 0.25
            y_spliced, skip_frac = runner.forward_expert(x, expert_idx=0, tau=0.0)
            self.assertEqual(skip_frac, 0.0)

            # Build exact unpermuted mixed-precision reference for expert 0
            wg_ref = np.empty((d_ff, d_model), dtype=np.float32)
            wu_ref = np.empty((d_ff, d_model), dtype=np.float32)
            wg_ref[hot_idx[0]] = hot_reader.dequantize_row_bytes(
                hot_reader.read_expert_rows_raw("blk.0.ffn_gate_exps.weight", 0, hot_idx[0]),
                tg_h.tname, n_hot * d_model,
            ).reshape(n_hot, d_model)
            wg_ref[cold_idx[0]] = cold_reader.dequantize_row_bytes(
                cold_reader.read_expert_rows_raw("blk.0.ffn_gate_exps.weight", 0, cold_idx[0]),
                tg_c.tname, (d_ff - n_hot) * d_model,
            ).reshape(d_ff - n_hot, d_model)
            wu_ref[hot_idx[0]] = hot_reader.dequantize_row_bytes(
                hot_reader.read_expert_rows_raw("blk.0.ffn_up_exps.weight", 0, hot_idx[0]),
                tg_h.tname, n_hot * d_model,
            ).reshape(n_hot, d_model)
            wu_ref[cold_idx[0]] = cold_reader.dequantize_row_bytes(
                cold_reader.read_expert_rows_raw("blk.0.ffn_up_exps.weight", 0, cold_idx[0]),
                tg_c.tname, (d_ff - n_hot) * d_model,
            ).reshape(d_ff - n_hot, d_model)
            wd_ref = cold_reader.dequantize_row_bytes(
                cold_reader.read_expert_rows_raw("blk.0.ffn_down_exps.weight", 0, np.arange(d_model)),
                td_c.tname, d_model * d_ff,
            ).reshape(d_model, d_ff)

            g = wg_ref @ x
            z_ref = (g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))) * (wu_ref @ x)
            y_ref = wd_ref @ z_ref
            err = float(np.max(np.abs(y_spliced - y_ref)))
            self.assertLess(err, 1e-5, f"End-to-end z_unperm spliced output mismatch: {err}")

            # Verify Cold-Only Gate-Skip actually skips cold W_up reads while preserving Hot rows
            _, skip_frac_nz = runner.forward_expert(x, expert_idx=0, tau=0.05)
            self.assertGreater(skip_frac_nz, 0.0)

    def test_real_gguf_zero_requant_row_splicing_bit_exact(self):
        """
        Verifies bit-for-bit byte equality of ZeroRequantRowSplicer across two different
        quantization formats (f16 hot + q8_0 cold) on valid GGUF v3 binaries (zero skips!).
        """
        rng = np.random.default_rng(99)
        E, d_ff, d_model = 4, 64, 128
        w_gate = (rng.standard_normal((E, d_ff, d_model)) * 0.05).astype(np.float32)
        w_up = (rng.standard_normal((E, d_ff, d_model)) * 0.05).astype(np.float32)
        w_down = (rng.standard_normal((E, d_model, d_ff)) * 0.05).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpd:
            hot_gguf = os.path.join(tmpd, "hot_f16.gguf")
            cold_gguf = os.path.join(tmpd, "cold_q8.gguf")
            _write_synthetic_moe_gguf(hot_gguf, w_gate, w_up, w_down, gate_up_type="f16", down_type="f16")
            _write_synthetic_moe_gguf(cold_gguf, w_gate, w_up, w_down, gate_up_type="q8_0", down_type="q8_0")

            splicer = ZeroRequantRowSplicer(hot_gguf, cold_gguf)
            tg_h = splicer.hot.tensors["blk.0.ffn_gate_exps.weight"]
            tg_c = splicer.cold.tensors["blk.0.ffn_gate_exps.weight"]
            self.assertEqual(tg_h.dims_ggml, (128, 64, 4))
            self.assertEqual(tg_h.row_bytes, 256)  # 128 * 2B (f16)
            self.assertEqual(tg_c.row_bytes, 136)  # (128/32) * 34B (q8_0)

            hot_idx = np.tile(np.arange(20, dtype=np.int64), (E, 1))
            cold_idx = np.tile(np.arange(20, d_ff, dtype=np.int64), (E, 1))
            out_dir = os.path.join(tmpd, "out")
            meta = splicer.splice_layer(0, hot_idx, cold_idx, out_dir)
            self.assertEqual(meta["hot_rows"], 20)
            self.assertEqual(meta["cold_rows"], 44)
            self.assertEqual(os.path.getsize(os.path.join(out_dir, "L00_gate_hot.bin")), E * 20 * 256)
            self.assertEqual(os.path.getsize(os.path.join(out_dir, "L00_gate_cold.bin")), E * 44 * 136)

            # Bit-for-bit equality check against direct raw slice reads
            with open(os.path.join(out_dir, "L00_gate_hot.bin"), "rb") as f:
                spliced_hot_e0 = f.read(20 * 256)
            raw_hot_e0 = splicer.hot.read_expert_rows_raw("blk.0.ffn_gate_exps.weight", 0, hot_idx[0])
            self.assertEqual(spliced_hot_e0, raw_hot_e0)

            with open(os.path.join(out_dir, "L00_gate_cold.bin"), "rb") as f:
                spliced_cold_e0 = f.read(44 * 136)
            raw_cold_e0 = splicer.cold.read_expert_rows_raw("blk.0.ffn_gate_exps.weight", 0, cold_idx[0])
            self.assertEqual(spliced_cold_e0, raw_cold_e0)

    def test_whole_tensor_gguf_splicer_bit_exact_standard_gguf(self):
        """
        Verifies ZeroRequantTensorSplicer creates a valid standard GGUF v3 file
        whose upgraded tensor is bit-exact with hot_gguf, untouched tensors are
        bit-exact with cold_gguf, and raw KV metadata is preserved verbatim.
        """
        rng = np.random.default_rng(2026)
        E, d_ff, d_model = 4, 64, 128
        w_gate = (rng.standard_normal((E, d_ff, d_model)) * 0.05).astype(np.float32)
        w_up = (rng.standard_normal((E, d_ff, d_model)) * 0.05).astype(np.float32)
        w_down = (rng.standard_normal((E, d_model, d_ff)) * 0.05).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpd:
            hot_gguf = os.path.join(tmpd, "hot_f16.gguf")
            cold_gguf = os.path.join(tmpd, "cold_q8.gguf")
            out_gguf = os.path.join(tmpd, "spliced_t2.gguf")
            _write_synthetic_moe_gguf(hot_gguf, w_gate, w_up, w_down, gate_up_type="f16", down_type="f16")
            _write_synthetic_moe_gguf(cold_gguf, w_gate, w_up, w_down, gate_up_type="q8_0", down_type="q8_0")

            tsplicer = ZeroRequantTensorSplicer(hot_gguf=hot_gguf, cold_gguf=cold_gguf)
            upgrade = tsplicer.resolve_upgrade_set(tensor_names=["blk.0.ffn_up_exps.weight"])
            plan = tsplicer.estimate_plan(upgrade)
            self.assertEqual(plan["upgraded_tensors"], 1)
            self.assertEqual(plan["total_tensors"], 3)

            res = tsplicer.splice_to_gguf(out_gguf, upgrade)
            self.assertEqual(res["actual_file_bytes"], os.path.getsize(out_gguf))

            # Verify valid standard GGUF v3 header + verbatim KV bytes + bit-exact payloads
            out_hdr = parse_gguf_header_raw(out_gguf)
            cold_hdr = parse_gguf_header_raw(cold_gguf)
            self.assertEqual(out_hdr.kv_raw_bytes, cold_hdr.kv_raw_bytes)
            self.assertEqual(out_hdr.tensors["blk.0.ffn_up_exps.weight"].tname, "f16")
            self.assertEqual(out_hdr.tensors["blk.0.ffn_gate_exps.weight"].tname, "q8_0")
            self.assertEqual(out_hdr.tensors["blk.0.ffn_down_exps.weight"].tname, "q8_0")

            out_reader = GGUFReader(out_gguf)
            hot_reader = GGUFReader(hot_gguf)
            cold_reader = GGUFReader(cold_gguf)
            all_rows = np.arange(d_ff)
            self.assertEqual(
                out_reader.read_expert_rows_raw("blk.0.ffn_up_exps.weight", 2, all_rows),
                hot_reader.read_expert_rows_raw("blk.0.ffn_up_exps.weight", 2, all_rows),
            )
            self.assertEqual(
                out_reader.read_expert_rows_raw("blk.0.ffn_gate_exps.weight", 2, all_rows),
                cold_reader.read_expert_rows_raw("blk.0.ffn_gate_exps.weight", 2, all_rows),
            )

    def test_boundary_tensor_selection_preset(self):
        names = []
        for l in range(40):
            names.append(f"blk.{l}.ffn_gate_exps.weight")
            names.append(f"blk.{l}.ffn_up_exps.weight")
            names.append(f"blk.{l}.ffn_down_exps.weight")
        sel = select_boundary_moe_tensors(names, num_layers=40, target_count=25)
        self.assertEqual(len(sel), 25)
        self.assertIn("blk.0.ffn_up_exps.weight", sel)
        self.assertIn("blk.39.ffn_up_exps.weight", sel)
        self.assertNotIn("blk.20.ffn_up_exps.weight", sel)

    def test_nf3_auto_dispatch_policy(self):
        from submoe.cuda_gguf_kernel import DUALSKIP_MAX_BATCH, select_nf3_dispatch_mode
        self.assertEqual(DUALSKIP_MAX_BATCH, 32)
        self.assertEqual(select_nf3_dispatch_mode(1), "dualskip_splitn_high")
        self.assertEqual(select_nf3_dispatch_mode(4), "dualskip_splitn_high")
        self.assertEqual(select_nf3_dispatch_mode(8), "dualskip_splitn")
        self.assertEqual(select_nf3_dispatch_mode(32), "dualskip_splitn")
        self.assertEqual(select_nf3_dispatch_mode(33), "dense_gemm")
        self.assertEqual(select_nf3_dispatch_mode(512), "dense_gemm")

    def test_serve_cli_hf_dry_run_and_skip_tau(self):
        import io
        import sys
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from submoe.serve_cli import build_llama_command, main as serve_main

        cmd, prof, _ = build_llama_command(vram_mib=16384, hf_repo="kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF", ctx=131072)
        self.assertIn("-hf", cmd)
        self.assertIn("kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF", cmd)
        self.assertNotIn("-m", cmd)
        self.assertEqual(prof["mtp_n_max"], 3)

        buf = io.StringIO()
        with patch.object(sys, "argv", [
            "submoe-serve",
            "--hf", "kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF",
            "--vram-gb", "4",
            "--skip-tau", "0.10",
            "--dry-run",
        ]), patch("submoe.serve_cli.detect_nvidia_smi", return_value=("NVIDIA GeForce RTX 3050 Ti", 4096.0)), redirect_stdout(buf):
            serve_main()
        out = buf.getvalue()
        self.assertIn("-hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF", out)
        self.assertIn("SUBMOE_SKIP_TAU=0.10", out)
        self.assertIn("CUDA", out)
        self.assertIn("--spec-draft-n-max 1", out)

    def test_weight_compatibility_guard_passes_compatible_pair(self):
        rng = np.random.default_rng(77)
        E, d_ff, d_model = 4, 64, 128
        w_gate = (rng.standard_normal((E, d_ff, d_model)) * 0.05).astype(np.float32)
        w_up = (rng.standard_normal((E, d_ff, d_model)) * 0.05).astype(np.float32)
        w_down = (rng.standard_normal((E, d_model, d_ff)) * 0.05).astype(np.float32)
        norm_f32 = rng.standard_normal(d_model).astype(np.float32)
        shared_q8 = (rng.standard_normal((4, d_model)) * 0.1).astype(np.float32)
        extras = [
            ("blk.0.attn_norm.weight", (d_model,), "f32", norm_f32),
            ("blk.0.hc_attn_down_inject.weight", (d_model, 4), "q8_0", shared_q8),
        ]

        with tempfile.TemporaryDirectory() as tmpd:
            hot_gguf = os.path.join(tmpd, "hot.gguf")
            cold_gguf = os.path.join(tmpd, "cold.gguf")
            out_gguf = os.path.join(tmpd, "out.gguf")
            _write_synthetic_moe_gguf(hot_gguf, w_gate, w_up, w_down, "f16", "f16", extra_tensors=extras)
            _write_synthetic_moe_gguf(cold_gguf, w_gate, w_up, w_down, "q8_0", "q8_0", extra_tensors=extras)

            splicer = ZeroRequantTensorSplicer(hot_gguf=hot_gguf, cold_gguf=cold_gguf)
            compat = splicer.check_weight_compatibility()
            self.assertTrue(compat["compatible"])
            self.assertEqual(compat["f32_identical"], 1)
            self.assertEqual(compat["q8_identical"], 1)
            self.assertEqual(compat["q8_match_ratio"], 1.0)
            res = splicer.splice_to_gguf(out_gguf, ["blk.0.ffn_up_exps.weight"])
            self.assertEqual(res["actual_file_bytes"], os.path.getsize(out_gguf))

    def test_weight_compatibility_guard_blocks_coadapted_q8_mismatch(self):
        rng = np.random.default_rng(88)
        E, d_ff, d_model = 4, 64, 128
        w_gate = (rng.standard_normal((E, d_ff, d_model)) * 0.05).astype(np.float32)
        w_up = (rng.standard_normal((E, d_ff, d_model)) * 0.05).astype(np.float32)
        w_down = (rng.standard_normal((E, d_model, d_ff)) * 0.05).astype(np.float32)
        norm_f32 = rng.standard_normal(d_model).astype(np.float32)
        shared_q8_cold = (rng.standard_normal((4, d_model)) * 0.1).astype(np.float32)
        # Simulate Unsloth UD-* per-quant co-adaptation (~0.5% relative perturbation on Q8_0)
        shared_q8_hot = shared_q8_cold * 1.005
        extras_cold = [
            ("blk.0.attn_norm.weight", (d_model,), "f32", norm_f32),
            ("blk.0.hc_attn_down_inject.weight", (d_model, 4), "q8_0", shared_q8_cold),
        ]
        extras_hot = [
            ("blk.0.attn_norm.weight", (d_model,), "f32", norm_f32),
            ("blk.0.hc_attn_down_inject.weight", (d_model, 4), "q8_0", shared_q8_hot),
        ]

        with tempfile.TemporaryDirectory() as tmpd:
            hot_gguf = os.path.join(tmpd, "hot_ud.gguf")
            cold_gguf = os.path.join(tmpd, "cold_ud.gguf")
            out_gguf = os.path.join(tmpd, "out_ud.gguf")
            _write_synthetic_moe_gguf(hot_gguf, w_gate, w_up, w_down, "f16", "f16", extra_tensors=extras_hot)
            _write_synthetic_moe_gguf(cold_gguf, w_gate, w_up, w_down, "q8_0", "q8_0", extra_tensors=extras_cold)

            splicer = ZeroRequantTensorSplicer(hot_gguf=hot_gguf, cold_gguf=cold_gguf)
            compat = splicer.check_weight_compatibility()
            self.assertFalse(compat["compatible"])
            self.assertEqual(compat["f32_identical"], 1)
            self.assertEqual(compat["q8_checked"], 1)
            self.assertEqual(compat["q8_identical"], 0)
            self.assertIn("allow-incompatible", compat["warning"])

            with self.assertRaises(ValueError):
                splicer.splice_to_gguf(out_gguf, ["blk.0.ffn_up_exps.weight"])
            self.assertFalse(os.path.exists(out_gguf))

            res = splicer.splice_to_gguf(out_gguf, ["blk.0.ffn_up_exps.weight"], allow_incompatible=True)
            self.assertEqual(res["actual_file_bytes"], os.path.getsize(out_gguf))

    def test_serve_cli_auto_cache_and_mtp_scaling(self):
        p128 = select_llama_profile(4096, ctx=131072, enable_mtp=True)
        self.assertEqual(p128["moe_cache_mib"], 0)  # Exp 56: no room for a cache next to a 124K context on 4 GB
        self.assertEqual(p128["mtp_n_max"], 1)
        self.assertNotIn("--moe-cache-mib", p128["flags"])

        p64 = select_llama_profile(4096, ctx=65536, enable_mtp=True)
        self.assertEqual(p64["moe_cache_mib"], 700)
        self.assertAlmostEqual(p64["moe_cache_cpu_share"], 0.90, places=2)
        self.assertIn("--moe-cache-mib", p64["flags"])
        self.assertIn("--moe-cache-cpu-share", p64["flags"])
        self.assertIn("0.90", p64["flags"])

        p32 = select_llama_profile(4096, ctx=32768, enable_mtp=True)
        self.assertEqual(p32["moe_cache_mib"], 900)
        self.assertAlmostEqual(p32["moe_cache_cpu_share"], 0.90, places=2)
        self.assertEqual(p32["mtp_n_max"], 2)

        poff = select_llama_profile(4096, ctx=131072, enable_mtp=True, moe_cache_mib=0)
        self.assertEqual(poff["moe_cache_mib"], 0)
        self.assertNotIn("--moe-cache-mib", poff["flags"])
        self.assertNotIn("--moe-cache-cpu-share", poff["flags"])

    def test_serve_cli_autotune_scoring_and_cache_roundtrip(self):
        from submoe.serve_cli import (
            load_autotune_cache,
            make_autotune_key,
            save_autotune_cache,
            score_workload_tps,
        )

        # Balanced geometric mean penalizes lopsided configs vs code/prose modes
        self.assertAlmostEqual(score_workload_tps(50.0, 20.0, "balanced"), (50.0 * 20.0) ** 0.5, places=4)
        self.assertGreater(score_workload_tps(45.0, 42.0, "balanced"), score_workload_tps(52.0, 35.0, "balanced"))
        self.assertGreater(score_workload_tps(52.0, 35.0, "code"), score_workload_tps(45.0, 42.0, "code"))
        self.assertGreater(score_workload_tps(35.0, 45.0, "prose"), score_workload_tps(45.0, 35.0, "prose"))

        with tempfile.TemporaryDirectory() as tmpd:
            cache_path = os.path.join(tmpd, "autotune.json")
            key = make_autotune_key("NVIDIA GeForce RTX 3050 Ti", "kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF", 32768, 0.10, "balanced")
            entry = {"moe_cache_mib": 900, "moe_cache_cpu_share": 0.90, "mtp_n_max": 2, "score": 43.5}
            save_autotune_cache(cache_path, key, entry)
            loaded = load_autotune_cache(cache_path)
            self.assertIn(key, loaded)
            self.assertEqual(loaded[key]["moe_cache_mib"], 900)
            self.assertEqual(loaded[key]["mtp_n_max"], 2)

    def test_serve_cli_recommended_warmup_scales_with_cache_and_share(self):
        from submoe.serve_cli import recommended_warmup_tokens

        self.assertEqual(recommended_warmup_tokens(0, None), (32, 0))
        w_small = recommended_warmup_tokens(350, 0.80)
        w_large = recommended_warmup_tokens(1200, 0.80)
        w_large_strict = recommended_warmup_tokens(1200, 0.95)
        self.assertLess(w_small[0], w_large[0])
        self.assertLess(w_small[1], w_large[1])
        self.assertGreater(w_large_strict[0], w_large[0])
        self.assertGreater(w_large_strict[1], w_large[1])

    def test_serve_cli_6gb_8gb_dynamic_cache_and_ncmoe_fallback(self):
        p6 = select_llama_profile(6144, ctx=131072, enable_mtp=True)
        self.assertEqual(p6["moe_cache_mib"], 1400)
        self.assertAlmostEqual(p6["moe_cache_cpu_share"], 0.90, places=2)
        self.assertEqual(p6["mtp_n_max"], 1)
        self.assertIn("-cmoe", p6["flags"])
        self.assertIn("--moe-cache-mib", p6["flags"])

        p6_32k = select_llama_profile(6144, ctx=32768, enable_mtp=True)
        self.assertEqual(p6_32k["moe_cache_mib"], 2200)
        self.assertAlmostEqual(p6_32k["moe_cache_cpu_share"], 0.90, places=2)
        self.assertEqual(p6_32k["mtp_n_max"], 2)

        p6_off = select_llama_profile(6144, ctx=131072, enable_mtp=True, moe_cache_mib=0)
        self.assertEqual(p6_off["moe_cache_mib"], 0)
        self.assertEqual(p6_off["ncmoe"], 34)
        self.assertIn("-ncmoe", p6_off["flags"])
        self.assertIn("34", p6_off["flags"])
        self.assertEqual(p6_off["mtp_n_max"], 1)

        p8 = select_llama_profile(8192, ctx=131072, enable_mtp=True)
        self.assertEqual(p8["moe_cache_mib"], 3800)
        self.assertAlmostEqual(p8["moe_cache_cpu_share"], 0.90, places=2)
        self.assertEqual(p8["mtp_n_max"], 1)

        p8_nc = select_llama_profile(8192, ctx=131072, enable_mtp=True, ncmoe_override=22)
        self.assertEqual(p8_nc["moe_cache_mib"], 0)
        self.assertEqual(p8_nc["ncmoe"], 22)
        self.assertIn("22", p8_nc["flags"])

    def test_serve_cli_ram_detection_and_shard2_recommendation(self):
        from submoe.serve_cli import detect_system_ram_gib, recommend_shard2_for_ram

        ram = detect_system_ram_gib()
        self.assertIsNotNone(ram)
        self.assertGreater(ram, 0.5)

        rec32 = recommend_shard2_for_ram(32.0)
        self.assertEqual(rec32["shard2_quant"], "IQ4_NL")
        self.assertAlmostEqual(rec32["total_gb"], 26.64, places=2)

        rec64 = recommend_shard2_for_ram(64.0)
        self.assertIn("Q8_0", str(rec64["shard2_quant"]))
        self.assertAlmostEqual(rec64["total_gb"], 36.88, places=2)

    def test_serve_cli_vram_probe_prompt_fills_the_ubatch(self):
        from submoe.serve_cli import vram_probe_prompt

        # A word is at least one token, so the word count is a safe lower bound for the prompt length.
        for ub in (256, 512, 1024, 2048, 4096):
            self.assertGreater(len(vram_probe_prompt(ub).split()), ub)

    def test_serve_cli_autotune_key_separates_ubatch_sizes(self):
        from submoe.serve_cli import make_autotune_key

        # A cache size tuned at a small ubatch can overflow VRAM at a larger one, so results must not be shared.
        a = make_autotune_key("GPU", "m.gguf", 65536, 0.0, "balanced", ub_size=512)
        b = make_autotune_key("GPU", "m.gguf", 65536, 0.0, "balanced", ub_size=1024)
        self.assertNotEqual(a, b)

    def test_serve_cli_autotune_probes_the_same_batch_it_launches(self):
        from unittest.mock import patch
        from submoe import serve_cli

        seen = []

        def fake_probe(*args, **kw):
            seen.append((args[7], args[8]))
            return {"ok": True, "free_mib": 0, "code_tps": 1.0, "prose_tps": 1.0}

        for vram in (4096, 6144, 8192, 12288):
            seen.clear()
            with tempfile.TemporaryDirectory() as d, patch.object(serve_cli, "_run_probe", fake_probe):
                serve_cli.autotune_llama_server("llama-server", vram, model="m.gguf", ctx=131072,
                                                cache_path=os.path.join(d, "a.json"))
            flags = select_llama_profile(vram, ctx=131072)["flags"]
            launched = (flags[flags.index("-b") + 1], flags[flags.index("-ub") + 1])
            self.assertEqual(set(seen), {launched})

    def test_serve_cli_6gb_uses_the_measured_ubatch(self):
        # Exp 48, GTX 1660 SUPER: 1024 is the fastest ubatch that still leaves room for the expert cache.
        flags = select_llama_profile(6144, ctx=65536)["flags"]
        self.assertEqual(flags[flags.index("-ub") + 1], "1024")
        self.assertGreaterEqual(int(flags[flags.index("-b") + 1]), 1024)

    def test_serve_cli_4gb_grows_the_ubatch_where_the_cache_shrinks(self):
        # Exp 56, RTX 3050 Ti: no cache fits at 124K, and there 1024 reads prompts twice as fast as 256.
        for ctx, ub in ((32768, "256"), (65536, "512"), (131072, "1024")):
            flags = select_llama_profile(4096, ctx=ctx)["flags"]
            self.assertEqual(flags[flags.index("-ub") + 1], ub, ctx)

    def test_ggml_q2_0_type_metadata(self):
        from submoe.gguf_splicer import GGML_TYPES

        self.assertEqual(GGML_TYPES[40], ("nvfp4", 64, 36))
        self.assertEqual(GGML_TYPES[41], ("q1_0", 128, 18))
        self.assertEqual(GGML_TYPES[42], ("q2_0", 32, 9))
        self.assertEqual(GGML_TYPES[43], ("f8_e4m3", 1, 1))
        # Qwen4 routed tensor (2048, 512, 256) in Q2_0 must equal exactly 75,497,472 bytes
        nelem = 2048 * 512 * 256
        _, bs, ts = GGML_TYPES[42]
        self.assertEqual((nelem // bs) * ts, 75_497_472)


if __name__ == "__main__":
    unittest.main()
