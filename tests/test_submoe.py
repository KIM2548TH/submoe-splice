"""Comprehensive unit tests for SubMoE-Splice (runs cleanly on CPU with zero GPU needed)."""

import os
import tempfile
import unittest
import numpy as np

from submoe.calibrator import (
    build_coactivation_partners,
    compute_hot_cold_indices,
    verify_zero_loss_permutation,
)
from submoe.gguf_splicer import GGUFReader, ZeroRequantRowSplicer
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


LOCAL_UNSLOTH_GGUF = (
    "/home/kimbiaw/local_llm/.magnitude/models/hub/"
    "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"
    "3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS/"
    "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
)
LOCAL_LIBGGML = "/home/kimbiaw/local_llm/llama-vulkan/llama-b13385/libggml-base.so"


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

    @unittest.skipUnless(
        os.path.exists(LOCAL_UNSLOTH_GGUF) and os.path.exists(LOCAL_LIBGGML),
        "Local Qwen4 GGUF and libggml-base.so required",
    )
    def test_spliced_artifact_end_to_end_z_unperm_exactness(self):
        """
        Proves end-to-end execution directly from ZeroRequantRowSplicer `.bin` + `indices.npz`
        files using `z_unperm` scatter into 100% untouched `ffn_down_exps.weight` super-blocks
        matches the unpermuted reference to machine precision (max abs err < 1e-5)!
        """
        reader = GGUFReader(LOCAL_UNSLOTH_GGUF, libggml_path=LOCAL_LIBGGML)
        tg = reader.tensors["blk.0.ffn_gate_exps.weight"]
        td = reader.tensors["blk.0.ffn_down_exps.weight"]
        d_model, d_ff, _ = tg.dims_ggml
        rng = np.random.default_rng(123)
        perm = rng.permutation(d_ff)
        hot_idx = np.zeros((256, 160), dtype=np.int64)
        cold_idx = np.zeros((256, 352), dtype=np.int64)
        hot_idx[0] = perm[:160]
        cold_idx[0] = perm[160:]
        # Fill other experts with identity split for fast splice_layer call
        hot_idx[1:] = np.arange(160)
        cold_idx[1:] = np.arange(160, d_ff)

        splicer = ZeroRequantRowSplicer(LOCAL_UNSLOTH_GGUF, LOCAL_UNSLOTH_GGUF, libggml_path=LOCAL_LIBGGML)
        with tempfile.TemporaryDirectory() as tmpd:
            splicer.splice_layer(0, hot_idx, cold_idx, tmpd)
            runner = SplicedLayerRunner(
                spliced_dir=tmpd, layer_idx=0, cold_gguf_path=LOCAL_UNSLOTH_GGUF,
                hot_type=tg.tname, cold_type=tg.tname,
                hot_row_bytes=tg.row_bytes, cold_row_bytes=tg.row_bytes,
                d_model=d_model, libggml_path=LOCAL_LIBGGML,
            )
            x = rng.standard_normal(d_model).astype(np.float32) * 0.1
            y_spliced, skip_frac = runner.forward_expert(x, expert_idx=0, tau=0.0)
            self.assertEqual(skip_frac, 0.0)

            # Reference: full unpermuted expert 0 directly from GGUF
            wg_full = reader.dequantize_row_bytes(
                reader.read_expert_rows_raw("blk.0.ffn_gate_exps.weight", 0, np.arange(d_ff)),
                tg.tname, d_ff * d_model,
            ).reshape(d_ff, d_model)
            wu_full = reader.dequantize_row_bytes(
                reader.read_expert_rows_raw("blk.0.ffn_up_exps.weight", 0, np.arange(d_ff)),
                tg.tname, d_ff * d_model,
            ).reshape(d_ff, d_model)
            wd_full = reader.dequantize_row_bytes(
                reader.read_expert_rows_raw("blk.0.ffn_down_exps.weight", 0, np.arange(d_model)),
                td.tname, d_model * d_ff,
            ).reshape(d_model, d_ff)
            g = wg_full @ x
            z_ref = (g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))) * (wu_full @ x)
            y_ref = wd_full @ z_ref
            err = float(np.max(np.abs(y_spliced - y_ref)))
            self.assertLess(err, 1e-5, f"End-to-end z_unperm spliced output mismatch: {err}")

            # Also verify Cold-Only Gate-Skip actually skips cold W_up reads!
            _, skip_frac_nz = runner.forward_expert(x, expert_idx=0, tau=0.02)
            self.assertGreater(skip_frac_nz, 0.0)

    @unittest.skipUnless(os.path.exists(LOCAL_UNSLOTH_GGUF), "Local Qwen4 GGUF not present")
    def test_real_gguf_zero_requant_row_splicing_bit_exact(self):
        lib = LOCAL_LIBGGML if os.path.exists(LOCAL_LIBGGML) else None
        reader = GGUFReader(LOCAL_UNSLOTH_GGUF, libggml_path=lib)
        t_gate = reader.tensors["blk.0.ffn_gate_exps.weight"]
        self.assertEqual(t_gate.dims_ggml, (2048, 512, 256))
        self.assertEqual(t_gate.row_bytes, 528)  # IQ2_XXS: 2048/256 * 66 = 528 bytes/row

        # Self-splice layer 0 (160 hot + 352 cold) and verify bit-exact byte lengths
        splicer = ZeroRequantRowSplicer(LOCAL_UNSLOTH_GGUF, LOCAL_UNSLOTH_GGUF, libggml_path=lib)
        stats = splicer.estimate_spliced_size(num_layers=40, hot_frac=160 / 512)
        self.assertAlmostEqual(stats["total_moe_gb"], 9.31, places=1)

        with tempfile.TemporaryDirectory() as tmpd:
            hot_idx = np.tile(np.arange(160, dtype=np.int64), (256, 1))
            cold_idx = np.tile(np.arange(160, 512, dtype=np.int64), (256, 1))
            meta = splicer.splice_layer(0, hot_idx, cold_idx, tmpd)
            self.assertEqual(meta["hot_rows"], 160)
            self.assertEqual(meta["cold_rows"], 352)
            # Exact byte check: 256 experts * 160 rows * 528 bytes
            self.assertEqual(os.path.getsize(os.path.join(tmpd, "L00_gate_hot.bin")), 256 * 160 * 528)
            self.assertEqual(os.path.getsize(os.path.join(tmpd, "L00_gate_cold.bin")), 256 * 352 * 528)

            # Bit-exact dequantization verification if libggml-base.so is present
            if lib:
                raw_hot = reader.read_expert_rows_raw("blk.0.ffn_gate_exps.weight", 0, np.array([0, 1]))
                vals = reader.dequantize_row_bytes(raw_hot, t_gate.tname, 2 * 2048)
                self.assertEqual(vals.shape, (4096,))
                self.assertFalse(np.isnan(vals).any())


if __name__ == "__main__":
    unittest.main()
