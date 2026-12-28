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
        # 16K: 100% GPU on both CUDA and Vulkan (-ub 256 Windows WDDM, -ub 512 Linux)
        p16_vk = S.select_inkling_profile(8192, ctx=16384, backend="Vulkan", os_name="nt")
        p16_vk_lin = S.select_inkling_profile(8192, ctx=16384, backend="Vulkan", os_name="posix")
        self.assertEqual(p16_vk["offload_count"], 0)
        self.assertEqual(p16_vk["ub_size"], 256)
        self.assertEqual(p16_vk_lin["ub_size"], 512)
        self.assertNotIn("-ot", p16_vk["flags"])
        self.assertIn("-fit", p16_vk["flags"])
        self.assertIn("--jinja", p16_vk["flags"])
        self.assertNotIn("--spec-type", p16_vk["flags"])

        # 64K: CUDA uses 3 outer layers (WDDM -ub 256 / Linux -ub 512); Vulkan Windows uses 4 + -ub 512 (7,875 MiB WDDM!)
        p64_cu_win = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", os_name="nt")
        p64_cu_lin = S.select_inkling_profile(8192, ctx=65536, backend="CUDA", os_name="posix")
        p64_vk_win = S.select_inkling_profile(8192, ctx=65536, backend="Vulkan", os_name="nt")
        p64_vk_lin = S.select_inkling_profile(8192, ctx=65536, backend="Vulkan", os_name="posix")
        self.assertEqual(p64_cu_win["offload_count"], 3)
        self.assertEqual(p64_cu_win["ub_size"], 256)
        self.assertEqual(p64_cu_lin["ub_size"], 512)
        self.assertEqual(p64_vk_win["offload_count"], 4)
        self.assertEqual(p64_vk_win["ub_size"], 512)
        self.assertEqual(p64_vk_lin["offload_count"], 3)

        # 124K: CUDA uses 6 outer layers; Vulkan uses 9 outer layers (-ub 512 Linux 8,048 MiB / -ub 256 WDDM 7,729 MiB)
        p124_cu = S.select_inkling_profile(8192, ctx=126976, backend="CUDA", os_name="nt")
        p124_cu_lin = S.select_inkling_profile(8192, ctx=126976, backend="CUDA", os_name="posix")
        p124_vk_lin = S.select_inkling_profile(8192, ctx=126976, backend="Vulkan", os_name="posix")
        p124_vk_win = S.select_inkling_profile(8192, ctx=126976, backend="Vulkan", os_name="nt")
        self.assertEqual(p124_cu["offload_count"], 6)
        self.assertEqual(p124_cu["ub_size"], 256)
        self.assertEqual(p124_cu_lin["ub_size"], 512)
        self.assertEqual(p124_vk_lin["offload_count"], 9)
        self.assertEqual(p124_vk_lin["ub_size"], 512)
        self.assertEqual(p124_vk_win["offload_count"], 9)
        self.assertEqual(p124_vk_win["ub_size"], 256)

        # 12+ GB: 100% GPU even at 124K with -ub 1024 (+11.3% prefill sweet spot)
        p124_16g = S.select_inkling_profile(16384, ctx=126976, backend="Vulkan")
        self.assertEqual(p124_16g["offload_count"], 0)
        self.assertEqual(p124_16g["ub_size"], 1024)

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


class InklingAutoTune(unittest.TestCase):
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
