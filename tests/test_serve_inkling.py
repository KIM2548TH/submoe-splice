"""Unit tests for Inkling-2-Mini (SubMoE-Loop) auto-detection, loop-aware offload, Engram & auto-tuning in submoe-serve."""

import io
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from submoe import serve_cli as S


def write_gguf_with_arch(path: str, arch: str) -> None:
    key = b"general.architecture"
    val = arch.encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1))
        f.write(struct.pack("<Q", len(key)) + key + struct.pack("<I", 8))
        f.write(struct.pack("<Q", len(val)) + val)


class InklingDetectionAndOffload(unittest.TestCase):
    def test_detects_inkling_from_gguf_header_even_with_generic_filename(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "custom_model.gguf")
            write_gguf_with_arch(p, "inkling2loop")
            self.assertEqual(S.detect_gguf_architecture(p), "inkling2loop")
            self.assertTrue(S.is_inkling_loop_model(model=p))

            q = os.path.join(d, "qwen_custom.gguf")
            write_gguf_with_arch(q, "qwen3moe")
            self.assertEqual(S.detect_gguf_architecture(q), "qwen3moe")
            self.assertFalse(S.is_inkling_loop_model(model=q))

    def test_detects_inkling_from_hf_repo_and_filename_without_touching_qwen(self):
        self.assertTrue(S.is_inkling_loop_model(hf_repo="kim2548TH/SubMoE-Inkling-GGUF"))
        self.assertTrue(S.is_inkling_loop_model(model="SubMoE-Inkling-v1.gguf"))
        self.assertFalse(S.is_inkling_loop_model(hf_repo="kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF"))
        self.assertFalse(S.is_inkling_loop_model(hf_repo="kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF:v2"))

    def test_the_first_release_names_still_work(self):
        self.assertTrue(S.is_inkling_loop_model(hf_repo="kim2548TH/Inkling-2-Mini-SubMoE-Loop-GGUF"))
        self.assertTrue(S.is_inkling_loop_model(model="Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf"))

    def test_ot_pattern_never_spills_loop_core_for_up_to_12_layers(self):
        self.assertIsNone(S.make_inkling_ot_pattern(0))
        self.assertEqual(S.make_inkling_ot_pattern(1), r"blk\.0\.ffn_.*_exps=CPU")
        self.assertEqual(S.make_inkling_ot_pattern(3), r"blk\.(0|1|2)\.ffn_.*_exps=CPU")
        pat12 = S.make_inkling_ot_pattern(12)
        for core_layer in range(6, 18):
            self.assertNotIn(f"|{core_layer}|", f"|{pat12}|")
        pat8 = S.make_inkling_ot_pattern(8)
        self.assertEqual(pat8, r"blk\.(0|1|2|3|4|5|18|19)\.ffn_.*_exps=CPU")

    def test_8gb_cuda_vs_vulkan_profiles_match_measured_e2e_bounds(self):
        # 16K v1 (7.98 GB): fits 100% GPU on Linux (7,989 MiB VK), while Windows 8 GB WDDM (~7.5 GiB usable)
        # dynamically switches to outer-12 + cache (~2000-2200 MiB, -ub 512, -lm none) so it never spills to 8.3 tok/s!
        p16_vk_win = S.select_inkling_profile(8192, ctx=16384, backend="Vulkan", os_name="nt")
        p16_cu_win = S.select_inkling_profile(8192, ctx=16384, backend="CUDA", os_name="nt")
        p16_vk_lin = S.select_inkling_profile(8192, ctx=16384, backend="Vulkan", os_name="posix")
        self.assertEqual(p16_vk_lin["offload_count"], 0)
        self.assertEqual(p16_vk_lin["ub_size"], 512)
        self.assertNotIn("-ot", p16_vk_lin["flags"])
        self.assertEqual((p16_cu_win["offload_count"], p16_cu_win["load_mode"], p16_cu_win["ub_size"]), (12, "none", 512))
        self.assertGreaterEqual(p16_cu_win["moe_cache_mib"], 1900)
        self.assertEqual((p16_vk_win["offload_count"], p16_vk_win["load_mode"], p16_vk_win["ub_size"]), (12, "none", 512))
        self.assertGreaterEqual(p16_vk_win["moe_cache_mib"], 2000)
        # Without cache on Windows 8 GB 16K, v1 falls back to static outer offload (>=2 layers), NEVER 0 layers!
        p16_cu_win_noc = S.select_inkling_profile(8192, ctx=16384, backend="CUDA", os_name="nt", moe_cache_mib=0)
        self.assertEqual((p16_cu_win_noc["offload_count"], p16_cu_win_noc["moe_cache_mib"]), (2, 0))
        self.assertIn("-fit", p16_vk_win["flags"])
        self.assertIn("--jinja", p16_vk_win["flags"])
        self.assertNotIn("--spec-type", p16_vk_win["flags"])

        # 64K: L6-L17 stay on the card and the 12 outer layers get a formula-sized expert cache
        p64_cu_win = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", os_name="nt")
        p64_cu_lin = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", os_name="posix")
        p64_vk_win = S.select_inkling_profile(8192, ctx=65536, backend="Vulkan", os_name="nt")
        p64_vk_lin = S.select_inkling_profile(8192, ctx=65536, backend="Vulkan", os_name="posix")
        for p in (p64_cu_win, p64_cu_lin):
            self.assertEqual((p["offload_count"], p["load_mode"], p["ub_size"]), (12, "none", 1024))
            self.assertGreaterEqual(p["moe_cache_mib"], 1100)
        self.assertLess(p64_cu_win["moe_cache_mib"], p64_cu_lin["moe_cache_mib"])  # Windows WDDM leaves more headroom
        for p in (p64_vk_win, p64_vk_lin):
            self.assertEqual((p["offload_count"], p["load_mode"], p["ub_size"]), (12, "none", 512))
            self.assertGreaterEqual(p["moe_cache_mib"], 1300)
        self.assertEqual(p64_vk_lin["moe_cache_mib"], 1900)

        # 124K: formula sizes cache for WDDM vs Linux cleanly (-ub 512 on Windows CUDA avoids razor-thin 91 MiB margin)
        p124_cu_win = S.select_inkling_profile(8192, ctx=126976, backend="CUDA", os_name="nt")
        p124_cu_lin = S.select_inkling_profile(8192, ctx=126976, backend="CUDA", os_name="posix")
        p124_vk_lin = S.select_inkling_profile(8192, ctx=126976, backend="Vulkan", os_name="posix")
        p124_vk_win = S.select_inkling_profile(8192, ctx=126976, backend="Vulkan", os_name="nt")
        self.assertEqual((p124_cu_lin["offload_count"], p124_cu_lin["moe_cache_mib"], p124_cu_lin["ub_size"]), (12, 800, 1024))
        self.assertEqual((p124_cu_win["offload_count"], p124_cu_win["load_mode"], p124_cu_win["ub_size"]), (12, "none", 512))
        self.assertGreaterEqual(p124_cu_win["moe_cache_mib"], 600)
        self.assertEqual((p124_vk_lin["offload_count"], p124_vk_lin["moe_cache_mib"], p124_vk_lin["load_mode"], p124_vk_lin["ub_size"]), (12, 800, "none", 512))
        self.assertEqual((p124_vk_win["offload_count"], p124_vk_win["load_mode"], p124_vk_win["ub_size"]), (12, "none", 256))
        self.assertGreaterEqual(p124_vk_win["moe_cache_mib"], 600)

        # 12+ GB: 100% GPU even at 124K with -ub 1024 (+11.3% prefill sweet spot)
        p124_16g = S.select_inkling_profile(16384, ctx=126976, backend="Vulkan")
        self.assertEqual(p124_16g["offload_count"], 0)
        self.assertEqual(p124_16g["ub_size"], 1024)

    def test_formula_driven_presets_adapt_to_actual_file_size_and_pruned_models(self):
        # UltraLite-K96 (7.16 GB) fits 100% GPU at 16K even on Windows 8 GB WDDM, AND fits 64K 100% GPU on Linux 8 GB!
        p96_win16 = S.select_inkling_profile(8192, ctx=16384, backend="CUDA", os_name="nt", model_path="SubMoE-Inkling-v2-UltraLite-K96.gguf")
        p96_lin64_vk = S.select_inkling_profile(8192, ctx=65536, backend="Vulkan", os_name="posix", model_path="SubMoE-Inkling-v2-UltraLite-K96.gguf")
        p96_lin64_cu = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", os_name="posix", model_path="SubMoE-Inkling-v2-UltraLite-K96.gguf")
        self.assertEqual(p96_win16["offload_count"], 0)
        self.assertEqual(p96_lin64_vk["offload_count"], 0)
        self.assertEqual(p96_lin64_cu["offload_count"], 0)

        # Lite-K104 (7.65 GB) fits 32K 100% GPU on Linux 8 GB; Windows 8 GB @ 16K uses outer 12 + ~2200 MiB cache (or 1 layer without cache)
        p104_lin32 = S.select_inkling_profile(8192, ctx=32768, backend="Vulkan", os_name="posix", model_path="SubMoE-Inkling-v2-Lite-K104.gguf")
        p104_win16 = S.select_inkling_profile(8192, ctx=16384, backend="CUDA", os_name="nt", model_path="SubMoE-Inkling-v2-Lite-K104.gguf")
        p104_win16_noc = S.select_inkling_profile(8192, ctx=16384, backend="CUDA", os_name="nt", moe_cache_mib=0, model_path="SubMoE-Inkling-v2-Lite-K104.gguf")
        self.assertEqual(p104_lin32["offload_count"], 0)
        self.assertEqual((p104_win16["offload_count"], p104_win16["load_mode"]), (12, "none"))
        self.assertGreaterEqual(p104_win16["moe_cache_mib"], 2100)
        self.assertEqual(p104_win16_noc["offload_count"], 1)

        # Actual on-disk file size (via os.path.getsize) drives the formula even for an arbitrary filename!
        with patch.object(S.os.path, "isfile", return_value=True), \
             patch.object(S.os.path, "getsize", return_value=7_159_600_000):
            p_disk = S.select_inkling_profile(8192, ctx=16384, backend="CUDA", os_name="nt", model_path="/tmp/custom_small.gguf")
        self.assertEqual(p_disk["offload_count"], 0)
        with patch.object(S.os.path, "isfile", return_value=True), \
             patch.object(S.os.path, "getsize", return_value=7_977_625_024):
            p_big = S.select_inkling_profile(8192, ctx=16384, backend="CUDA", os_name="nt", model_path="/tmp/custom_big.gguf")
        self.assertEqual(p_big["offload_count"], 12)
        self.assertGreaterEqual(p_big["moe_cache_mib"], 2000)

    def test_4gb_and_6gb_cuda_use_dynamic_cmoe_cache_while_vulkan_uses_loop_pin_or_cache(self):
        self.assertEqual(S.default_inkling_ctx(4096), 16384)
        self.assertEqual(S.default_inkling_ctx(6144), 16384)
        self.assertEqual(S.default_inkling_ctx(8192), 16384)
        self.assertEqual(S.default_inkling_ctx(12288), 126976)

        # 4 GB CUDA: dynamic -cmoe cache beats -ot across 16K, 64K, and 124K
        for ctx, min_cache in ((16384, 1650), (65536, 1000), (126976, 700)):
            p = S.select_inkling_profile(4096, ctx=ctx, backend="CUDA", os_name="posix")
            self.assertTrue(p["use_cmoe"], ctx)
            self.assertGreaterEqual(p["moe_cache_mib"], min_cache, ctx)
            self.assertAlmostEqual(p["moe_cache_cpu_share"], 0.90)
            self.assertIn("-cmoe", p["flags"])
            self.assertIn("--moe-cache-mib", p["flags"])
            self.assertNotIn("-ot", p["flags"])

        # 6 GB CUDA: dynamic -cmoe cache (3800 / 3400 / 2800 MiB) + -lm none auto-sets share=0.00
        p6_16 = S.select_inkling_profile(6144, ctx=16384, backend="CUDA", load_mode="none")
        self.assertTrue(p6_16["use_cmoe"])
        self.assertEqual(p6_16["moe_cache_mib"], 3800)
        self.assertEqual(p6_16["moe_cache_cpu_share"], 0.0)
        self.assertIn("-lm", p6_16["flags"])
        self.assertEqual(p6_16["flags"][p6_16["flags"].index("-lm") + 1], "none")
        self.assertEqual(p6_16["flags"][p6_16["flags"].index("--moe-cache-cpu-share") + 1], "0.00")

        # Explicit --offload-layers switches 6 GB CUDA cleanly back to static -ot
        p6_ot = S.select_inkling_profile(6144, ctx=16384, backend="CUDA", offload_count_override=10)
        self.assertFalse(p6_ot["use_cmoe"])
        self.assertEqual(p6_ot["offload_count"], 10)
        self.assertIn("-ot", p6_ot["flags"])
        self.assertNotIn("-cmoe", p6_ot["flags"])

        # 6 GB Vulkan: tight Loop-Core Pinning beats -cmoe across 16K, 64K, and 124K
        p6v_16 = S.select_inkling_profile(6144, ctx=16384, backend="Vulkan", os_name="nt")
        p6v_64_win = S.select_inkling_profile(6144, ctx=65536, backend="Vulkan", os_name="nt")
        p6v_64_lin = S.select_inkling_profile(6144, ctx=65536, backend="Vulkan", os_name="posix")
        p6v_124_win = S.select_inkling_profile(6144, ctx=126976, backend="Vulkan", os_name="nt")
        p6v_124_lin = S.select_inkling_profile(6144, ctx=126976, backend="Vulkan", os_name="posix")
        self.assertEqual((p6v_16["use_cmoe"], p6v_16["offload_count"], p6v_16["ub_size"]), (False, 10, 512))
        self.assertEqual((p6v_64_win["offload_count"], p6v_64_win["ub_size"]), (13, 512))
        self.assertEqual((p6v_64_lin["offload_count"], p6v_64_lin["ub_size"]), (12, 256))
        self.assertEqual((p6v_124_win["offload_count"], p6v_124_win["ub_size"]), (16, 256))
        self.assertEqual((p6v_124_lin["offload_count"], p6v_124_lin["ub_size"]), (15, 256))

        # 4 GB Vulkan: ot16 @ 16K, -cmoe c1200 @ 64K, -cmoe nocache @ 124K
        p4v_16 = S.select_inkling_profile(4096, ctx=16384, backend="Vulkan", os_name="posix")
        p4v_64 = S.select_inkling_profile(4096, ctx=65536, backend="Vulkan", os_name="posix")
        p4v_124 = S.select_inkling_profile(4096, ctx=126976, backend="Vulkan", os_name="posix")
        self.assertEqual((p4v_16["use_cmoe"], p4v_16["offload_count"], p4v_16["ub_size"]), (False, 16, 256))
        self.assertEqual((p4v_64["use_cmoe"], p4v_64["moe_cache_mib"], p4v_64["ub_size"]), (True, 1200, 512))
        self.assertEqual((p4v_124["use_cmoe"], p4v_124["moe_cache_mib"], p4v_124["ub_size"]), (True, 0, 512))

    def test_build_command_supports_engram_and_scales(self):
        cmd, prof, _ = S.build_llama_command(
            vram_mib=8192,
            model="SubMoE-Inkling-v1.gguf",
            ctx=16384,
            backend="CUDA",
            engram_file="SubMoE-Inkling-v1-memory.engram",
            engram_layer_scales="*:0.7",
            reasoning_budget=768,
        )
        self.assertEqual(prof["model_family"], "inkling2loop")
        self.assertIn("--engram-file", cmd)
        self.assertIn("SubMoE-Inkling-v1-memory.engram", cmd)
        self.assertIn("--engram-layer-scales", cmd)
        self.assertIn("*:0.7", cmd)
        self.assertIn("--reasoning-budget", cmd)
        self.assertIn("768", cmd)
        self.assertIn("submoe-inkling-v1", cmd)
        self.assertNotIn("-cmoe", cmd)
        self.assertNotIn("--spec-type", cmd)
        self.assertNotIn("--engram-gate-threshold", cmd)

    def test_v2_and_v3_engram_auto_default_soft_threshold_and_allow_override(self):
        # v3 Engram automatically defaults to Donoho soft-threshold tau=0.15
        cmd_v3, prof_v3, _ = S.build_llama_command(
            vram_mib=8192,
            model="SubMoE-Inkling-v1.gguf",
            ctx=16384,
            backend="CUDA",
            engram_file="SubMoE-Inkling-v3-memory.engram",
        )
        self.assertAlmostEqual(prof_v3["engram_gate_threshold"], 0.15)
        self.assertIn("--engram-gate-threshold", cmd_v3)
        self.assertEqual(cmd_v3[cmd_v3.index("--engram-gate-threshold") + 1], "0.15")

        # v2 Engram automatically defaults to Donoho soft-threshold tau=0.25
        cmd_v2, prof_v2, _ = S.build_llama_command(
            vram_mib=8192,
            model="SubMoE-Inkling-v1.gguf",
            ctx=16384,
            backend="CUDA",
            engram_file="SubMoE-Inkling-v2-kl-sparse-dropin.engram",
        )
        self.assertAlmostEqual(prof_v2["engram_gate_threshold"], 0.25)
        self.assertIn("--engram-gate-threshold", cmd_v2)
        self.assertEqual(cmd_v2[cmd_v2.index("--engram-gate-threshold") + 1], "0.25")

        # Explicit 0 disables soft-thresholding even on a v2 filename
        cmd_off, prof_off, _ = S.build_llama_command(
            vram_mib=8192,
            model="SubMoE-Inkling-v1.gguf",
            ctx=16384,
            backend="CUDA",
            engram_file="SubMoE-Inkling-v2-memory.engram",
            engram_gate_threshold=0.0,
        )
        self.assertEqual(prof_off["engram_gate_threshold"], 0.0)
        self.assertNotIn("--engram-gate-threshold", cmd_off)

        # Explicit custom tau works on any filename
        cmd_custom, _, _ = S.build_llama_command(
            vram_mib=8192,
            model="SubMoE-Inkling-v1.gguf",
            ctx=16384,
            backend="CUDA",
            engram_file="custom.engram",
            engram_gate_threshold=0.30,
        )
        self.assertEqual(cmd_custom[cmd_custom.index("--engram-gate-threshold") + 1], "0.3")


class InklingAutoTune(unittest.TestCase):
    def test_8gb_cuda_long_context_pins_the_loop_and_caches_the_outer_layers(self):
        p = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", os_name="posix")
        flags = " ".join(p["flags"])
        self.assertFalse(p["use_cmoe"])
        self.assertNotIn("-cmoe", p["flags"])
        self.assertIn(S.make_inkling_ot_pattern(12), p["flags"])
        self.assertIn(f"-lm none --moe-cache-mib {p['moe_cache_mib']} --moe-cache-cpu-share 0.00", flags)
        self.assertGreaterEqual(p["moe_cache_mib"], 1500)

        # the user's own values win
        own = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", moe_cache_mib=1000)
        self.assertEqual((own["offload_count"], own["moe_cache_mib"], own["use_cmoe"]), (12, 1000, False))
        off = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", os_name="posix", moe_cache_mib=0)
        self.assertEqual((off["offload_count"], off["moe_cache_mib"]), (3, 0))
        self.assertNotIn("-lm", off["flags"])
        layers = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", offload_count_override=4)
        self.assertEqual((layers["offload_count"], layers["moe_cache_mib"]), (4, 0))
        self.assertNotIn("--moe-cache-mib", layers["flags"])
        both = S.select_inkling_profile(6144, ctx=16384, backend="CUDA", offload_count_override=12, moe_cache_mib=500, load_mode="none")
        self.assertEqual((both["offload_count"], both["moe_cache_mib"], both["moe_cache_cpu_share"]), (12, 500, 0.0))
        self.assertNotIn("-cmoe", both["flags"])
        amd = S.select_inkling_profile(8192, ctx=65536, backend="Vulkan", os_name="nt", moe_cache_mib=0)
        self.assertGreaterEqual(amd["offload_count"], 4)
        self.assertEqual((amd["moe_cache_mib"], amd["ub_size"]), (0, 512))
        lazy = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", load_mode="auto")
        self.assertAlmostEqual(lazy["moe_cache_cpu_share"], 0.90)

    def test_instant_8gb_profile_keeps_the_old_split_when_ram_is_short(self):
        p_full = S.select_inkling_profile(8192, ctx=65536, backend="CUDA")
        p_noc = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", moe_cache_mib=0)
        for ram, want in ((20000, (12, p_full["moe_cache_mib"])), (5000, (p_noc["offload_count"], 0)), (None, (12, p_full["moe_cache_mib"]))):
            with patch.object(S, "available_ram_mib", return_value=ram):
                _, prof, _ = S.build_llama_command(8192, model="SubMoE-Inkling-v1.gguf", ctx=65536, backend="CUDA")
            self.assertEqual((prof["offload_count"], prof["moe_cache_mib"]), want)

    def test_autotune_8gb_cuda_tries_the_pinned_loop_with_a_cache(self):
        seen = []

        def fake_probe(*a, **k):
            seen.append(k)
            off, cm = k["offload_count"], int(k.get("cache_mib") or 0)
            tps = (42.0 if k.get("load_mode") == "none" else 38.0) if cm else 36.0 - off * 0.1
            return {"ok": True, "offload_count": off, "ot_pattern": S.make_inkling_ot_pattern(off), "use_cmoe": False,
                    "cache_mib": cm, "cpu_share": k.get("cpu_share"), "load_mode": k.get("load_mode"),
                    "b_size": k["b_size"], "ub_size": k["ub_size"], "free_mib": 200, "code_tps": tps, "prose_tps": tps}

        gpu = {"name": "RTX 4060", "total_mib": 8192, "backend": "CUDA", "source": "nvidia-smi"}
        want_cm = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", model_path="SubMoE-Inkling-v1.gguf")["moe_cache_mib"]
        for ram, want in ((20000, "none"), (5000, None)):
            with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe), \
                 patch.object(S, "moe_expert_mib", return_value=6400), patch.object(S, "available_ram_mib", return_value=ram), \
                 redirect_stdout(io.StringIO()):
                e = S.autotune_inkling_server("llama-server", 8192, model="SubMoE-Inkling-v1.gguf", ctx=65536, gpu=gpu, cache_path=os.path.join(d, "a.json"))
            self.assertEqual((e["offload_count"], e["moe_cache_mib"], e["load_mode"], e["use_cmoe"]), (12, want_cm, want, False))

        argv = ["submoe-serve", "-m", "SubMoE-Inkling-v1.gguf", "--ctx", "65536", "--auto-tune", "--dry-run"]
        buf = io.StringIO()
        tuned = {"model_family": "inkling2loop", "use_cmoe": False, "moe_cache_mib": 1400, "moe_cache_cpu_share": 0.0,
                 "load_mode": "none", "offload_count": 12, "ub_size": 1024}
        with patch.object(sys, "argv", argv), patch.object(S, "detect_gpu", return_value=gpu), \
             patch.object(S, "find_llama_server", return_value=sys.executable), patch.object(S, "load_autotune_cache", return_value={}), \
             patch.object(S, "autotune_inkling_server", return_value=tuned), redirect_stdout(buf):
            S.main()
        self.assertIn("-lm none --moe-cache-mib 1400 --moe-cache-cpu-share 0.00", buf.getvalue())
        self.assertIn("-ot ", buf.getvalue())
        self.assertNotIn("-cmoe", buf.getvalue())

    def test_autotune_8gb_amd_124k_leaves_room_for_a_long_prompt(self):
        # Short-prompt numbers from an RX 9070 XT held under 8 GB. A real 118K prompt takes about 775 MiB more, and there
        # the cached split reads 1,008 and writes 47 against 618 and 34.
        measured = {(9, 512, 0): (44.06, 537.4, 988), (8, 512, 0): (44.67, 562.3, 710), (7, 512, 0): (46.13, 618.6, 451),
                    (12, 512, 800): (43.25, 733.9, 987)}
        modes = []

        def fake_probe(*a, **k):
            cm = int(k.get("cache_mib") or 0)
            if cm:
                modes.append(k["load_mode"])
            tps, pp, free = measured.get((k["offload_count"], k["ub_size"], cm), (40.0, 500.0, 300))
            return {"ok": True, "offload_count": k["offload_count"], "ot_pattern": S.make_inkling_ot_pattern(k["offload_count"]),
                    "use_cmoe": False, "cache_mib": cm, "cpu_share": k.get("cpu_share"), "load_mode": k.get("load_mode"),
                    "b_size": k["b_size"], "ub_size": k["ub_size"], "free_mib": free, "pp_tps": pp, "code_tps": tps, "prose_tps": tps}

        gpu = {"name": "RX 7600", "total_mib": 8192, "backend": "Vulkan", "source": "llama-server"}
        for ram, want in ((20000, (12, 800, "none")), (5000, (9, 0, None))):
            with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe), \
                 patch.object(S, "moe_expert_mib", return_value=6400), patch.object(S, "available_ram_mib", return_value=ram), \
                 patch.object(S.os, "name", "posix"), redirect_stdout(io.StringIO()):
                e = S.autotune_inkling_server("llama-server", 8192, model="SubMoE-Inkling-v1.gguf", ctx=126976, gpu=gpu, cache_path=os.path.join(d, "a.json"))
            self.assertEqual((e["offload_count"], e["moe_cache_mib"], e["load_mode"]), want)
        self.assertEqual(modes, ["none"])  # on Vulkan the other load mode was slower in every run

    def test_probe_passes_the_cache_with_pinned_layers(self):
        seen = []

        def fake_popen(cmd, **k):
            seen.append(cmd)
            raise OSError("stop here")

        with patch.object(S.subprocess, "Popen", fake_popen), patch.object(S.time, "sleep"):
            r = S._run_inkling_probe("llama-server", "m.gguf", None, None, 65536, 8, offload_count=12, b_size=2048, ub_size=1024,
                                     cache_mib=1500, cpu_share=0.0, load_mode="none")
        line = " ".join(seen[0])
        self.assertIn("-ot ", line)
        self.assertIn("-lm none --moe-cache-mib 1500 --moe-cache-cpu-share 0.00", line)
        self.assertEqual((r["offload_count"], r["cache_mib"], r["load_mode"]), (12, 1500, "none"))

    def test_4gb_cuda_reads_with_a_bigger_batch(self):
        p = S.select_inkling_profile(4096, ctx=16384, backend="CUDA", os_name="posix")
        self.assertEqual((p["ub_size"], p["b_size"]), (1024, 1024))
        self.assertLessEqual(p["moe_cache_mib"], 1800)
        p = S.select_inkling_profile(4096, ctx=65536, backend="CUDA", os_name="posix")
        self.assertEqual((p["ub_size"], p["b_size"], p["moe_cache_mib"]), (1024, 1024, 1100))

    def test_ngram_is_off_unless_asked_for(self):
        base = ["submoe-serve", "-m", "SubMoE-Inkling-v1.gguf", "--dry-run"]
        gpu = {"name": "RTX 4060", "total_mib": 8192, "backend": "CUDA", "source": "nvidia-smi"}
        for extra, want in (([], False), (["--ngram"], True)):
            buf = io.StringIO()
            with patch.object(sys, "argv", base + extra), patch.object(S, "detect_gpu", return_value=gpu), redirect_stdout(buf):
                S.main()
            self.assertEqual("--spec-type ngram-mod" in buf.getvalue(), want)

    def test_autotune_pulls_outer_layer_back_when_headroom_allows(self):
        seen = []

        def fake_probe(*a, **k):
            seen.append((k["offload_count"], k["ub_size"]))
            off, ub = k["offload_count"], k["ub_size"]
            tps = 70.0 - off * 4.0 + (2.0 if ub == 512 else 0.0)
            free = 250 + off * 180 - (80 if ub == 512 else 0)
            return {"ok": True, "offload_count": off, "ot_pattern": S.make_inkling_ot_pattern(off),
                    "b_size": 2048, "ub_size": ub, "free_mib": free, "pp_tps": 800.0 + ub, "code_tps": tps, "prose_tps": tps}

        gpu = {"name": "RTX 4060", "total_mib": 8192, "backend": "CUDA", "source": "nvidia-smi"}
        with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe), redirect_stdout(io.StringIO()):
            e = S.autotune_inkling_server(
                "llama-server", 8192, model="SubMoE-Inkling-v1.gguf",
                ctx=65536, gpu=gpu, cache_path=os.path.join(d, "a.json"),
            )
        self.assertEqual(e["model_family"], "inkling2loop")
        self.assertLess(e["offload_count"], 3)  # Pulled outer layer(s) back onto GPU!
        self.assertIn(e["ub_size"], (512, 1024))

    def test_auto_pins_discrete_gpu_when_igpu_present(self):
        buf = io.StringIO()
        argv = [
            "submoe-serve",
            "-m", "SubMoE-Inkling-v1.gguf",
            "--vram-gb", "8",
            "--dry-run",
        ]
        fake_gpu = {
            "name": "AMD Radeon RX 9070 XT", "total_mib": 16304, "backend": "Vulkan",
            "source": "llama-server", "device_id": "Vulkan0", "multi_or_igpu": True,
        }
        with patch.object(sys, "argv", argv), patch.object(S, "detect_gpu", return_value=fake_gpu), redirect_stdout(buf):
            S.main()
        out = buf.getvalue()
        self.assertIn("-dev Vulkan0", out)
        self.assertIn("-fit off", out)

    def test_autotune_oom_steps_offload_up_safely(self):
        def fake_probe(*a, **k):
            off, ub = k["offload_count"], k["ub_size"]
            if off < 5:
                return {"ok": False, "offload_count": off, "ot_pattern": S.make_inkling_ot_pattern(off),
                        "b_size": 2048, "ub_size": ub, "error": "CUDA out of memory"}
            return {"ok": True, "offload_count": off, "ot_pattern": S.make_inkling_ot_pattern(off),
                    "b_size": 2048, "ub_size": ub, "free_mib": 240, "code_tps": 48.0, "prose_tps": 46.0}

        gpu = {"name": "RTX 4060", "total_mib": 8192, "backend": "CUDA", "source": "nvidia-smi"}
        with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe), redirect_stdout(io.StringIO()):
            e = S.autotune_inkling_server(
                "llama-server", 8192, model="SubMoE-Inkling-v1.gguf",
                ctx=65536, gpu=gpu, cache_path=os.path.join(d, "a.json"),
            )
        self.assertEqual(e["offload_count"], 5)

    def test_autotune_4gb_cuda_picks_cmoe_cache_and_respects_ram_for_lm_none(self):
        seen = []

        def fake_probe(*a, **k):
            seen.append(dict(k))
            if not k.get("use_cmoe"):
                return {"ok": True, "use_cmoe": False, "offload_count": k["offload_count"],
                        "ot_pattern": S.make_inkling_ot_pattern(k["offload_count"]),
                        "b_size": k["b_size"], "ub_size": k["ub_size"], "free_mib": 900, "code_tps": 19.9, "prose_tps": 19.0}
            cm = int(k.get("cache_mib") or 0)
            lm = k.get("load_mode")
            tps = 15.7 if cm == 0 else (33.5 if lm == "none" else 27.9)
            return {"ok": True, "use_cmoe": True, "cache_mib": cm, "cpu_share": k.get("cpu_share"), "load_mode": lm,
                    "offload_count": 0, "ot_pattern": None, "b_size": k["b_size"], "ub_size": k["ub_size"],
                    "free_mib": 2350 if cm == 0 else 250, "code_tps": tps, "prose_tps": tps}

        gpu = {"name": "RTX 3050 Ti Laptop GPU", "total_mib": 4096, "backend": "CUDA", "source": "nvidia-smi"}
        # High RAM -> tests -lm none and picks it when faster
        with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe), \
             patch.object(S, "moe_expert_mib", return_value=6000), patch.object(S, "available_ram_mib", return_value=20000), \
             redirect_stdout(io.StringIO()):
            e = S.autotune_inkling_server("llama-server", 4096, model="SubMoE-Inkling-v1.gguf", ctx=16384, gpu=gpu, cache_path=os.path.join(d, "a.json"))
        self.assertTrue(e["use_cmoe"])
        self.assertEqual(e["moe_cache_mib"], 2100)
        self.assertEqual(e["load_mode"], "none")
        self.assertEqual(e["moe_cache_cpu_share"], 0.0)

        # Low RAM -> skips -lm none and picks mmap s90
        seen.clear()
        with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe), \
             patch.object(S, "moe_expert_mib", return_value=6000), patch.object(S, "available_ram_mib", return_value=7000), \
             redirect_stdout(io.StringIO()):
            e2 = S.autotune_inkling_server("llama-server", 4096, model="SubMoE-Inkling-v1.gguf", ctx=16384, gpu=gpu, cache_path=os.path.join(d, "b.json"))
        self.assertFalse(any(p.get("load_mode") == "none" for p in seen))
        self.assertTrue(e2["use_cmoe"])
        self.assertIsNone(e2["load_mode"])
        self.assertAlmostEqual(e2["moe_cache_cpu_share"], 0.90)

    def test_autotune_6gb_vulkan_picks_loop_pin_over_cmoe_and_main_launches_tuned_cmoe(self):
        def fake_probe(*a, **k):
            if k.get("use_cmoe"):
                cm = int(k.get("cache_mib") or 0)
                tps = 23.0 if cm == 0 else 28.9
                return {"ok": True, "use_cmoe": True, "cache_mib": cm, "cpu_share": k.get("cpu_share"), "load_mode": None,
                        "offload_count": 0, "ot_pattern": None, "b_size": k["b_size"], "ub_size": k["ub_size"],
                        "free_mib": 3450 if cm == 0 else 450, "code_tps": tps, "prose_tps": tps}
            off = k["offload_count"]
            tps = 41.7 + (10 - off) * 1.5
            return {"ok": True, "use_cmoe": False, "offload_count": off, "ot_pattern": S.make_inkling_ot_pattern(off),
                    "b_size": k["b_size"], "ub_size": k["ub_size"], "free_mib": 400 if off == 10 else 180,
                    "code_tps": tps, "prose_tps": tps}

        gpu = {"name": "AMD RX 6600M", "total_mib": 6144, "backend": "Vulkan", "source": "llama-server"}
        with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe), redirect_stdout(io.StringIO()):
            e = S.autotune_inkling_server("llama-server", 6144, model="SubMoE-Inkling-v1.gguf", ctx=16384, gpu=gpu, cache_path=os.path.join(d, "v.json"))
        self.assertFalse(e["use_cmoe"])
        self.assertEqual(e["offload_count"], 9)  # Pulled 1 layer back from 10 since headroom >= 350 MiB!

        # Verify main() applies a tuned -cmoe Inkling entry cleanly
        buf = io.StringIO()
        tuned = {"model_family": "inkling2loop", "use_cmoe": True, "moe_cache_mib": 2050, "moe_cache_cpu_share": 0.90,
                 "load_mode": None, "offload_count": 0, "ub_size": 512}
        argv = ["submoe-serve", "-m", "SubMoE-Inkling-v1.gguf", "--ctx", "16384", "--auto-tune", "--dry-run"]
        gpu_nv = {"name": "RTX 3050 Ti Laptop GPU", "total_mib": 4096, "backend": "CUDA", "source": "nvidia-smi"}
        with patch.object(sys, "argv", argv), patch.object(S, "detect_gpu", return_value=gpu_nv), \
             patch.object(S, "find_llama_server", return_value=sys.executable), \
             patch.object(S, "load_autotune_cache", return_value={}), \
             patch.object(S, "autotune_inkling_server", return_value=tuned), redirect_stdout(buf):
            S.main()
        out = buf.getvalue()
        self.assertIn("-cmoe --moe-cache-mib 2050 --moe-cache-cpu-share 0.90", out)
        self.assertNotIn("-ot ", out)

    def test_autotune_windows_16k_hill_climbs_past_wddm_spill_and_tries_cache(self):
        """Regression test for PR #4 (RTX 5060 Laptop 8 GB Windows 11 @ 16K):
        0L (7.9 tok/s, 68 MiB free) and 1L (8.4 tok/s, 142 MiB free) silently spill into Windows Shared GPU Memory.
        Empirical hill-climbing must step past the cliff (8.4 -> 56.5 -> 50.9) to 2L AND also test outer-12 + cache (61.8 tok/s)!
        """
        static_curve = {0: (7.9, 68), 1: (8.4, 142), 2: (56.5, 90), 3: (50.9, 153), 4: (47.0, 367)}

        def fake_probe(*a, **k):
            off, cm = k["offload_count"], int(k.get("cache_mib") or 0)
            if cm > 0:
                tps = 61.8 if k.get("load_mode") == "none" else 54.0
                free = 360
            else:
                tps, free = static_curve.get(off, (40.0, 400))
            return {"ok": True, "offload_count": off, "ot_pattern": S.make_inkling_ot_pattern(off), "use_cmoe": False,
                    "cache_mib": cm, "cpu_share": k.get("cpu_share"), "load_mode": k.get("load_mode"),
                    "b_size": k["b_size"], "ub_size": k["ub_size"], "free_mib": free, "pp_tps": 600.0,
                    "code_tps": tps, "prose_tps": tps}

        gpu = {"name": "RTX 5060 Laptop GPU", "total_mib": 8151, "backend": "CUDA", "source": "nvidia-smi"}
        # Case A: Even when starting from 0L (e.g. Lite-K104/UltraLite or forced low starting offload), hill-climbs 0->1->2->3(stop)
        # and then beats static 2L (56.5) with outer 12 + cache (61.8)!
        with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe), \
             patch.object(S.os, "name", "nt"), patch.object(S, "moe_expert_mib", return_value=6400), \
             patch.object(S, "available_ram_mib", return_value=21000), redirect_stdout(io.StringIO()):
            e = S.autotune_inkling_server(
                "llama-server", 8151, model="SubMoE-Inkling-v2-UltraLite-K96.gguf",
                ctx=16384, gpu=gpu, cache_path=os.path.join(d, "a.json"),
            )
        self.assertEqual((e["offload_count"], e["load_mode"]), (12, "none"))
        self.assertGreater(e["moe_cache_mib"], 0)
        self.assertGreaterEqual(e["score"], 61.0)

        # Case B: When cache is slower than static 2L (or RAM is tight), static hill-climbing MUST land on 2L (56.5), NEVER 1L (8.4)!
        def fake_probe_nocache_win(*a, **k):
            off, cm = k["offload_count"], int(k.get("cache_mib") or 0)
            tps, free = (42.0, 360) if cm > 0 else static_curve.get(off, (40.0, 400))
            return {"ok": True, "offload_count": off, "ot_pattern": S.make_inkling_ot_pattern(off), "use_cmoe": False,
                    "cache_mib": cm, "cpu_share": k.get("cpu_share"), "load_mode": k.get("load_mode"),
                    "b_size": k["b_size"], "ub_size": k["ub_size"], "free_mib": free, "pp_tps": 600.0,
                    "code_tps": tps, "prose_tps": tps}

        with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe_nocache_win), \
             patch.object(S.os, "name", "nt"), patch.object(S, "moe_expert_mib", return_value=6400), \
             patch.object(S, "available_ram_mib", return_value=5000), redirect_stdout(io.StringIO()):
            e2 = S.autotune_inkling_server(
                "llama-server", 8151, model="SubMoE-Inkling-v2-UltraLite-K96.gguf",
                ctx=16384, gpu=gpu, cache_path=os.path.join(d, "b.json"),
            )
        self.assertEqual((e2["offload_count"], e2["moe_cache_mib"]), (2, 0))
        self.assertAlmostEqual(e2["score"], 56.5, places=1)

    def test_autotune_windows_124k_accepts_fast_cache_without_brittle_100mib_floor(self):
        """Regression test for PR #4 (RTX 5060 Laptop 8 GB Windows 11 @ 124K):
        outer 12 + cache wrote 55.5 / 51.1 tok/s with 91 MiB free and must NOT be rejected for being < 100 MiB!
        """
        def fake_probe(*a, **k):
            off, cm = k["offload_count"], int(k.get("cache_mib") or 0)
            if cm > 0:
                if k.get("load_mode") == "none":
                    return {"ok": True, "offload_count": off, "ot_pattern": S.make_inkling_ot_pattern(off), "use_cmoe": False,
                            "cache_mib": cm, "cpu_share": k.get("cpu_share"), "load_mode": "none",
                            "b_size": k["b_size"], "ub_size": k["ub_size"], "free_mib": 91, "pp_tps": 605.7,
                            "code_tps": 55.51, "prose_tps": 51.11}
                return {"ok": True, "offload_count": off, "ot_pattern": S.make_inkling_ot_pattern(off), "use_cmoe": False,
                        "cache_mib": cm, "cpu_share": k.get("cpu_share"), "load_mode": None,
                        "b_size": k["b_size"], "ub_size": k["ub_size"], "free_mib": 297, "pp_tps": 644.6,
                        "code_tps": 45.71, "prose_tps": 44.19}
            return {"ok": True, "offload_count": off, "ot_pattern": S.make_inkling_ot_pattern(off), "use_cmoe": False,
                    "cache_mib": 0, "cpu_share": None, "load_mode": None,
                    "b_size": k["b_size"], "ub_size": k["ub_size"], "free_mib": 281, "pp_tps": 318.0,
                    "code_tps": 37.16, "prose_tps": 37.96}

        gpu = {"name": "RTX 5060 Laptop GPU", "total_mib": 8151, "backend": "CUDA", "source": "nvidia-smi"}
        with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe), \
             patch.object(S.os, "name", "nt"), patch.object(S, "moe_expert_mib", return_value=6400), \
             patch.object(S, "available_ram_mib", return_value=21000), redirect_stdout(io.StringIO()):
            e = S.autotune_inkling_server(
                "llama-server", 8151, model="SubMoE-Inkling-v1.gguf",
                ctx=126976, gpu=gpu, cache_path=os.path.join(d, "c.json"),
            )
        self.assertEqual((e["offload_count"], e["load_mode"]), (12, "none"))
        self.assertEqual(e["effective_free_mib"], 91)
        self.assertGreater(e["score"], 52.0)

    def test_autotune_key_versions_bumped_and_engram_tau_key_matches_saved_entry(self):
        self.assertTrue(S.make_autotune_key("RTX 5060", "m.gguf", 65536, 0.0, backend="CUDA").endswith("|p=4"))
        k_ink = S.make_inkling_autotune_key(
            "RTX 5060", "SubMoE-Inkling-v1.gguf", 16384, backend="CUDA",
            engram_file="SubMoE-Inkling-v2-memory.engram", engram_gate_threshold=0.25, vram_mib=8151,
        )
        self.assertIn("|p=7_ink", k_ink)
        self.assertIn(f"|os={os.name}|", k_ink)
        self.assertIn(":t=0.25", k_ink)

        # Saved key in autotune_inkling_server must match lookup key in main() for v2 Engram tau=0.25!
        def fake_probe(*a, **k):
            return {"ok": True, "offload_count": k["offload_count"], "ot_pattern": S.make_inkling_ot_pattern(k["offload_count"]),
                    "use_cmoe": False, "cache_mib": int(k.get("cache_mib") or 0), "cpu_share": k.get("cpu_share"),
                    "load_mode": k.get("load_mode"), "b_size": k["b_size"], "ub_size": k["ub_size"],
                    "free_mib": 500, "pp_tps": 500.0, "code_tps": 60.0, "prose_tps": 60.0}

        gpu = {"name": "RTX 5060", "total_mib": 8151, "backend": "CUDA", "source": "nvidia-smi"}
        with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_inkling_probe", fake_probe), redirect_stdout(io.StringIO()):
            cp = os.path.join(d, "cache.json")
            S.autotune_inkling_server(
                "llama-server", 8151, model="SubMoE-Inkling-v1.gguf", ctx=16384, gpu=gpu,
                gpu_name="RTX 5060", engram_file="SubMoE-Inkling-v2-memory.engram",
                engram_gate_threshold=0.25, cache_path=cp,
            )
            saved = S.load_autotune_cache(cp)
        self.assertIn(k_ink, saved)

    def test_cli_dry_run_inkling_default_ctx_and_engram(self):
        buf = io.StringIO()
        argv = [
            "submoe-serve",
            "--hf", "kim2548TH/SubMoE-Inkling-GGUF:SubMoE-Inkling-v1.gguf",
            "--vram-gb", "8",
            "--engram-file", "SubMoE-Inkling-v1-memory.engram",
            "--dry-run",
        ]
        with patch.object(sys, "argv", argv), \
             patch.object(S, "detect_gpu", return_value={"name": "RTX 4060", "total_mib": 8192, "backend": "CUDA", "source": "nvidia-smi"}), \
             redirect_stdout(buf):
            S.main()
        out = buf.getvalue()
        self.assertIn("Inkling-2-Mini (SubMoE-Loop)", out)
        self.assertIn("-c 16384", out)
        self.assertIn("--engram-file SubMoE-Inkling-v1-memory.engram", out)
        self.assertNotIn("--spec-type", out)


class HuggingFaceNames(unittest.TestCase):
    """llama-server b13385 answers "no GGUF files found" to `-hf repo:file.gguf`; the file has to go in --hf-file."""

    def command(self, hf):
        out = io.StringIO()
        argv = ["submoe-serve", "--hf", hf, "--llama-server", "/bin/true", "--vram-gb", "8", "--ctx", "16384", "--dry-run"]
        with patch.object(sys, "argv", argv), redirect_stdout(out):
            S.main()
        return next(l for l in out.getvalue().splitlines() if l.startswith("Command")).split()

    def test_a_file_name_goes_to_hf_file(self):
        for repo, name in (
            ("kim2548TH/SubMoE-Inkling-GGUF", "SubMoE-Inkling-v1.gguf"),
            ("kim2548TH/Inkling-2-Mini-SubMoE-Loop-GGUF", "Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf"),
            ("kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF", "Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf"),
        ):
            cmd = self.command(f"{repo}:{name}")
            self.assertEqual(cmd[cmd.index("-hf") + 1], repo)
            self.assertEqual(cmd[cmd.index("--hf-file") + 1], name)

    def test_a_plain_repo_or_a_tag_is_passed_on_unchanged(self):
        for ref in ("kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS"):
            cmd = self.command(ref)
            self.assertEqual(cmd[cmd.index("-hf") + 1], ref)
            self.assertNotIn("--hf-file", cmd)


class FirstDownload(unittest.TestCase):
    """The first `--hf ... --auto-tune` start downloads about 8 GB, so the server is not healthy for many minutes."""

    def run_probe(self, qwen, model, hf_repo):
        polls = {"n": 0}

        def urlopen(*a, **k):
            polls["n"] += 1
            if polls["n"] <= 3000:  # about 25 minutes of half-second polls
                raise OSError("still downloading")
            return io.BytesIO(b"{}")

        class Server:
            returncode = None
            poll = terminate = lambda self: None
            wait = lambda self, timeout=None: 0

        with patch.object(S.subprocess, "Popen", lambda *a, **k: Server()), patch.object(S.urllib.request, "urlopen", urlopen), \
                patch.object(S.time, "sleep", lambda s: None), patch.object(S, "_post_chat_metrics", lambda *a, **k: (100.0, 50.0)), \
                patch.object(S, "_post_chat_tps", lambda *a, **k: 50.0), patch.object(S, "gpu_free_mib", lambda *a, **k: 500):
            if qwen:
                return S._run_probe("llama-server", model, hf_repo, None, 65536, 8, "q4_0", "1024", "512", 0.0, 0, None, True, 1, 16)
            return S._run_inkling_probe("llama-server", model, hf_repo, None, 16384, 8, 0, 2048, 512)

    def test_waits_while_the_model_is_downloading(self):
        for qwen in (False, True):
            r = self.run_probe(qwen, None, "user/repo:file.gguf")
            self.assertTrue(r["ok"], r)

    def test_still_gives_up_on_a_local_file_that_never_loads(self):
        for qwen in (False, True):
            r = self.run_probe(qwen, "x.gguf", None)
            self.assertFalse(r["ok"], r)
            self.assertIn("timed out", r["error"])


if __name__ == "__main__":
    unittest.main()
