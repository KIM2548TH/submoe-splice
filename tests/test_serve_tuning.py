"""`submoe-serve` on cards other than ours: device detection without nvidia-smi, and the NVIDIA load mode of Exp 50."""

import io
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from submoe import serve_cli as S

# Copied from real machines (llama-server --list-devices).
AMD_PC = """Available devices:
  Vulkan0: AMD Radeon RX 9070 XT (RADV GFX1201) (16304 MiB, 1362 MiB free)
  Vulkan1: AMD Radeon RX 9070 XT (RADV GFX1201) (16304 MiB, 1363 MiB free)
  Vulkan2: AMD Ryzen 9 9950X 16-Core Processor (RADV RAPHAEL_MENDOCINO) (33006 MiB, 32970 MiB free)
"""
NVIDIA_PC = """Available devices:
  CUDA0: NVIDIA GeForce GTX 1660 SUPER (6143 MiB, 5132 MiB free)
"""
GIB = 1024


def write_gguf(path, tensors):
    """Header-only GGUF; tensors = [(name, dims, type_id)]."""
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0))
        for name, dims, tid in tensors:
            f.write(struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims)))
            f.write(struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", tid, 0))


class DeviceDetection(unittest.TestCase):
    def test_reads_the_device_list(self):
        d = S.parse_llama_devices(AMD_PC)
        self.assertEqual([x["id"] for x in d], ["Vulkan0", "Vulkan1", "Vulkan2"])
        self.assertEqual(d[0]["name"], "AMD Radeon RX 9070 XT (RADV GFX1201)")
        self.assertEqual((d[0]["total_mib"], d[0]["free_mib"]), (16304, 1362))
        self.assertEqual(S.parse_llama_devices("Available devices:\n"), [])

    def test_never_picks_the_graphics_inside_the_cpu_over_a_real_card(self):
        # It reports half of the system RAM as its own, so "the largest" would be wrong.
        d = S.parse_llama_devices(AMD_PC)
        self.assertEqual(S.pick_gpu(list(reversed(d)))["id"], "Vulkan1")
        for name, inside in (("AMD Radeon(TM) Graphics", True), ("AMD Radeon 780M Graphics", True), ("AMD Radeon 660M (RADV REMBRANDT)", True),
                             ("AMD Radeon RX 7600M XT (RADV NAVI33)", False), ("Intel(R) UHD Graphics 770", True),
                             ("Intel(R) Iris(R) Xe Graphics", True), ("Intel(R) Arc(TM) A770 Graphics (DG2)", False),
                             ("AMD Radeon RX 7600", False), ("NVIDIA GeForce RTX 4060", False)):
            self.assertEqual(S.is_integrated_gpu(name), inside, name)

    def test_uses_the_card_the_user_named(self):
        d = S.parse_llama_devices(AMD_PC)
        self.assertEqual(S.pick_gpu(d, "Vulkan2")["id"], "Vulkan2")
        self.assertEqual(S.pick_gpu(d, "vulkan1,Vulkan0")["id"], "Vulkan1")
        self.assertIsNone(S.pick_gpu(d, "CUDA0"))

    def test_amd_pc_without_nvidia_smi_gets_its_real_size(self):
        with patch.object(S, "detect_nvidia_smi", return_value=(None, None)), \
             patch.object(S, "list_llama_devices", return_value=S.parse_llama_devices(AMD_PC)):
            g = S.detect_gpu("llama-server")
        self.assertEqual((g["total_mib"], g["backend"], g["source"]), (16304, "Vulkan", "llama-server"))

    def test_nvidia_smi_stays_the_source_on_nvidia(self):
        # CUDA on Windows reported 5132 MiB free while a server was using most of the card.
        with patch.object(S, "detect_nvidia_smi", return_value=("NVIDIA GeForce GTX 1660 SUPER", 6144.0)), \
             patch.object(S, "list_llama_devices", return_value=S.parse_llama_devices(NVIDIA_PC)):
            g = S.detect_gpu("llama-server")
        self.assertEqual((g["total_mib"], g["backend"], g["source"]), (6144.0, "CUDA", "nvidia-smi"))

    def test_named_amd_card_wins_over_nvidia_smi(self):
        with patch.object(S, "detect_nvidia_smi", return_value=("NVIDIA GeForce GT 1030", 2048.0)), \
             patch.object(S, "list_llama_devices", return_value=S.parse_llama_devices(AMD_PC)):
            g = S.detect_gpu("llama-server", "Vulkan0")
        self.assertEqual((g["total_mib"], g["source"]), (16304, "llama-server"))

    def test_nothing_found(self):
        with patch.object(S, "detect_nvidia_smi", return_value=(None, None)), patch.object(S, "list_llama_devices", return_value=[]):
            self.assertIsNone(S.detect_gpu("llama-server")["total_mib"])


class CacheSize(unittest.TestCase):
    def test_from_free_memory(self):
        self.assertEqual(S.autotune_cache_mib(2371, 6144, 6144, table_mib=1400), 2100)
        self.assertEqual(S.autotune_cache_mib(300, 4096, 4096, table_mib=350), 0)

    def test_vram_gb_override_limits_the_cache(self):
        # --vram-gb 6 on a 16 GB card: 12000 MiB free is really 12000 - (16304 - 6144) for a 6 GB card.
        self.assertEqual(S.autotune_cache_mib(12000, 16304, 6144, table_mib=1400), 1550)

    def test_falls_back_to_the_table_when_free_memory_is_unknown(self):
        self.assertEqual(S.autotune_cache_mib(None, None, 6144, table_mib=1400), 1400)

    def test_untrusted_reading_never_exceeds_the_table(self):
        self.assertEqual(S.autotune_cache_mib(5000, 8192, 8192, table_mib=3800, trusted=False), 3800)
        self.assertEqual(S.autotune_cache_mib(1000, 8192, 8192, table_mib=3800, trusted=False), 750)


class PinnedExperts(unittest.TestCase):
    def test_adds_up_the_experts_of_all_parts(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = (os.path.join(d, f"m-0000{i}-of-00002.gguf") for i in (1, 2))
            write_gguf(a, [("blk.0.ffn_gate_exps.weight", (1024, 1024), 0), ("token_embd.weight", (1024, 4096), 0)])
            write_gguf(b, [("blk.1.ffn_up_exps.weight", (1024, 1024), 1), ("ngram.weight", (1024, 9999), 0)])
            self.assertEqual(S.moe_expert_mib(a), 4 + 2)  # f32 and f16
        self.assertIsNone(S.moe_expert_mib("/nope/m.gguf"))
        self.assertIsNone(S.moe_expert_mib(None))

    def test_needs_the_experts_and_4_gib_more(self):
        self.assertTrue(S.can_pin_experts(11413, 24 * GIB))
        self.assertFalse(S.can_pin_experts(11413, 13 * GIB))
        self.assertFalse(S.can_pin_experts(None, 64 * GIB))
        self.assertFalse(S.can_pin_experts(11413, None))


class AutoTune(unittest.TestCase):
    def tune(self, backend, vram=6144, pin=True, best=None, free=2371, ctx=65536, **kw):
        """Runs the tuner with fake probes. best(kw) -> tok/s. Returns (entry, probes seen)."""
        seen = []

        def fake(*a, **k):
            k = dict(k, ub=a[8]); seen.append(k); v = (best or (lambda k: 10.0))(k)
            return {"ok": v > 0, "free_mib": free, "code_tps": v, "prose_tps": v, "error": "x"}

        gpu = dict(name="GPU", total_mib=vram, backend=backend, source="nvidia-smi")
        with tempfile.TemporaryDirectory() as d, patch.object(S, "_run_probe", fake), patch.object(S, "moe_expert_mib", return_value=11413), \
             patch.object(S, "available_ram_mib", return_value=24 * GIB if pin else 8 * GIB), redirect_stdout(io.StringIO()):
            e = S.autotune_llama_server("llama-server", vram, model="m.gguf", ctx=ctx, gpu=gpu, cache_path=os.path.join(d, "a.json"), **kw)
        return e, seen

    in_graph = staticmethod(lambda k: k.get("load_mode") == "none" and k["cpu_share"] == 0.0 and k["cache_mib"] > 0)

    def test_tries_the_in_graph_mode_on_cuda(self):
        _, seen = self.tune("CUDA")
        self.assertTrue(any(map(self.in_graph, seen)))

    def test_keeps_it_when_it_wins_also_while_tuning_mtp(self):
        e, seen = self.tune("CUDA", best=lambda k: 20.0 if self.in_graph(k) else 10.0)
        self.assertEqual((e["load_mode"], e["moe_cache_cpu_share"], e["moe_cache_mib"]), ("none", 0.0, 2100))
        self.assertTrue(all(map(self.in_graph, [k for k in seen if k["mtp_n_max"] > 1])))

    def test_drops_it_when_it_loses_or_fails(self):
        for v in (5.0, 0.0):
            e, _ = self.tune("CUDA", best=lambda k: v if self.in_graph(k) else 10.0 + k["cache_mib"] / 1e4)
            self.assertIsNone(e["load_mode"])
            self.assertGreater(e["moe_cache_cpu_share"], 0.5)

    def test_not_tried_without_cuda_or_without_ram(self):
        for backend, pin in (("Vulkan", True), ("CUDA", False)):
            _, seen = self.tune(backend, pin=pin)
            self.assertFalse(any(k.get("load_mode") for k in seen), (backend, pin))

    def test_amd_card_gets_a_cache(self):
        e, _ = self.tune("Vulkan", best=lambda k: 10.0 + k["cache_mib"] / 1e3)
        self.assertEqual(e["moe_cache_mib"], 2100)

    def test_16gb_card_is_tuned_the_way_it_is_launched(self):
        e, seen = self.tune("Vulkan", vram=16304, best=lambda k: 10.0 + (k["mtp_n_max"] == 2))
        self.assertTrue(all(k["ncmoe"] == 0 and k["cache_mib"] == 0 for k in seen))
        self.assertEqual(sorted(k["mtp_n_max"] for k in seen), [1, 2, 3])
        self.assertEqual((e["ncmoe"], e["moe_cache_mib"], e["mtp_n_max"]), (0, 0, 2))

    def test_16gb_card_falls_back_to_ram_when_the_model_is_too_big(self):
        e, _ = self.tune("Vulkan", vram=16304, best=lambda k: 0.0 if k.get("ncmoe") == 0 else 10.0 + k["cache_mib"] / 1e4)
        self.assertEqual((e["ncmoe"], e["moe_cache_mib"], e["mtp_supported"]), (None, 2100, True))
        self.assertIn("-cmoe", S.build_llama_command(16304, model="m.gguf", moe_cache_mib=2100, moe_cache_cpu_share=0.9)[0])
        self.assertNotIn("-cmoe", S.build_llama_command(16304, model="m.gguf", moe_cache_mib=0, ncmoe_override=0)[0])

    def test_stops_early_when_the_answer_is_clear(self):
        # Every start costs about half a minute. A clear winner needs no more CPU shares, and 3 words are only worth a try if 2 helped.
        _, seen = self.tune("CUDA", best=lambda k: 20.0 if self.in_graph(k) and k["mtp_n_max"] == 1 else 10.0)
        self.assertEqual([(k["cpu_share"], k["mtp_n_max"]) for k in seen], [(None, 1), (0.0, 1), (0.90, 1), (0.0, 2)])

    def test_compares_all_cpu_shares_when_it_is_close(self):
        e, seen = self.tune("CUDA", best=lambda k: {None: 5.0, 0.0: 10.2, 0.90: 10.0, 0.95: 9.0, 0.80: 11.0}[k["cpu_share"]] - (k["mtp_n_max"] > 1))
        self.assertEqual(e["moe_cache_cpu_share"], 0.80)
        self.assertEqual(len(seen), 6)

    def test_static_split_only_where_the_cache_is_not_known_to_win(self):
        for vram, free, tried in ((6144, 2371, False), (6144, 300, True), (8192, 2371, True)):
            _, seen = self.tune("Vulkan", vram=vram, free=free)
            self.assertEqual(any(k["ncmoe"] for k in seen), tried, (vram, free))

    def test_4gb_long_context_tries_no_cache(self):
        # 461 MiB looks free at 124K, but on a real RTX 3050 Ti a 300 MiB cache crashed every time (Exp 56).
        e, seen = self.tune("CUDA", vram=4096, pin=False, free=461, ctx=126976, best=lambda k: 10.0 + k["cache_mib"])
        self.assertTrue(all(k["cache_mib"] == 0 and k["ub"] == "1024" for k in seen), seen)
        self.assertEqual(e["moe_cache_mib"], 0)


class FourGbCard(unittest.TestCase):
    """Exp 56: SubMoE-T2-Fast-v2 on a real 4 GB RTX 3050 Ti laptop."""

    @staticmethod
    def value(cmd, flag):
        return cmd[cmd.index(flag) + 1] if flag in cmd else None

    def test_long_context_uses_the_room_for_a_big_batch_and_no_cache(self):
        for ctx in (126976, 131072):
            cmd, prof, _ = S.build_llama_command(4096, model="m.gguf", ctx=ctx)
            self.assertEqual((prof["moe_cache_mib"], self.value(cmd, "--moe-cache-mib")), (0, None), ctx)
            self.assertEqual((self.value(cmd, "-b"), self.value(cmd, "-ub"), self.value(cmd, "--spec-draft-n-max")), ("1024", "1024", "1"), ctx)

    def test_64k_gets_a_cache_a_medium_batch_and_one_guessed_word(self):
        cmd, _, _ = S.build_llama_command(4096, model="m.gguf", ctx=65536)
        self.assertEqual([self.value(cmd, f) for f in ("--moe-cache-mib", "-ub", "--spec-draft-n-max")], ["700", "512", "1"])

    def test_short_context_is_unchanged(self):
        cmd, _, _ = S.build_llama_command(4096, model="m.gguf", ctx=32768)
        self.assertEqual([self.value(cmd, f) for f in ("--moe-cache-mib", "-ub", "--spec-draft-n-max")], ["900", "256", "2"])

    def test_a_cache_asked_for_at_long_context_gets_the_small_batch(self):
        cmd, _, _ = S.build_llama_command(4096, model="m.gguf", ctx=126976, moe_cache_mib=450)
        self.assertEqual([self.value(cmd, f) for f in ("--moe-cache-mib", "-ub")], ["450", "256"])

    def test_other_cards_keep_their_batch(self):
        for vram, ub in ((6144, "1024"), (8192, "512"), (16384, "512")):
            self.assertEqual(self.value(S.build_llama_command(vram, model="m.gguf", ctx=126976)[0], "-ub"), ub)


FAKE_SERVER = """#!%s
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
if "--list-devices" in sys.argv:
    print("Available devices:\\n  Vulkan0: AMD Radeon RX 7600 (8176 MiB, 2500 MiB free)"); sys.exit()
open(sys.argv[0] + ".args", "w").write(json.dumps(sys.argv[1:]))
print("srv load_model: loading model '/cache/m-00001-of-00002.gguf'", file=sys.stderr, flush=True)
class H(BaseHTTPRequestHandler):
    def reply(self, d):
        b = json.dumps(d).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.reply({"status": "ok"})
    def do_POST(self): self.rfile.read(int(self.headers["Content-Length"])); self.reply({"timings": {"predicted_per_second": 12.5}})
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
"""


@unittest.skipIf(os.name == "nt", "needs an executable script")
class Probe(unittest.TestCase):
    """One real start of a small fake llama-server."""

    def probe(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            b = os.path.join(d, "llama-server")
            with open(b, "w") as f:
                f.write(FAKE_SERVER % sys.executable)
            os.chmod(b, 0o755)
            gpu = dict(name="AMD Radeon RX 7600", total_mib=8176, backend="Vulkan", source="llama-server")
            r = S._run_probe(b, None, "user/repo", None, 65536, 4, "q4_0", "512", "256", 0.0, enable_mtp=True, mtp_n_max=1,
                             warmup_code_tokens=1, eval_tokens=1, measure_free_vram=True, gpu=gpu, **kw)
            return r, open(b + ".args").read()

    def test_reads_speed_free_memory_and_the_model_file(self):
        r, args = self.probe(cache_mib=600, cpu_share=0.0, load_mode="none")
        self.assertEqual((r["ok"], r["code_tps"], r["free_mib"]), (True, 12.5, 2500))
        self.assertEqual(r["model_path"], "/cache/m-00001-of-00002.gguf")  # needed for --hf, where we do not know the file
        self.assertIn('"-cmoe", "-lm", "none"', args)

    def test_whole_model_on_the_card(self):
        _, args = self.probe(cache_mib=0, cpu_share=None, ncmoe=0)
        self.assertNotIn("cmoe", args)


@unittest.skipIf(os.name == "nt", "needs an executable script")
class FailedStart(unittest.TestCase):
    def test_says_why_the_server_did_not_start(self):
        # Real output of a laptop where CUDA stopped working after sleep. Before, the user only saw "exited rc=1" and a traceback.
        with tempfile.TemporaryDirectory() as d:
            b = os.path.join(d, "llama-server")
            with open(b, "w") as f:
                f.write("#!/bin/sh\necho '0.00.021 E ggml_cuda_init: failed to initialize CUDA: unknown error' >&2\n"
                        "echo 'error while handling argument \"-dev\": invalid device: CUDA0' >&2\necho 'to show complete usage, run with -h' >&2\nexit 1\n")
            os.chmod(b, 0o755)
            r = subprocess.run([sys.executable, "-m", "submoe.serve_cli", "-m", "x.gguf", "--vram-gb", "4", "--dev", "CUDA0", "--llama-server", b,
                                "--auto-tune", "--dry-run", "--autotune-cache", os.path.join(d, "c.json")],
                               capture_output=True, text=True, timeout=30, env=dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(S.__file__))))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("failed to initialize CUDA", r.stderr)
        self.assertIn("invalid device: CUDA0", r.stderr)
        self.assertNotIn("Traceback", r.stderr)


class LaunchCommand(unittest.TestCase):
    def test_load_mode_reaches_the_command(self):
        cmd, prof, _ = S.build_llama_command(6144, model="m.gguf", ctx=65536, moe_cache_mib=2500, moe_cache_cpu_share=0.0, load_mode="none")
        self.assertEqual(cmd[cmd.index("-lm") + 1], "none")
        self.assertEqual(cmd[cmd.index("--moe-cache-cpu-share") + 1], "0.00")
        self.assertNotIn("-lm", S.build_llama_command(6144, model="m.gguf", ctx=65536)[0])

    def test_starts_with_one_user_like_the_probes(self):
        # Without -np 1 llama-server reserves room for several users: 220 MiB more at 64K, and no start at 124K on 4 GB (Exp 56).
        gpu = dict(name="NVIDIA GeForce RTX 3050 Ti", total_mib=4096, backend="CUDA", source="nvidia-smi")
        self.assertIn(" -np 1 ", self.run_main("--ctx", "126976", gpu=gpu))
        self.assertIn(" -np 3 ", self.run_main("--ctx", "65536", "--parallel", "3", gpu=gpu))

    def test_old_results_are_tuned_again_and_backends_do_not_share(self):
        old = "gpu=gpu|model=m.gguf|ctx=65536|tau=0.00|wl=balanced|ub=1024"
        a, b = (S.make_autotune_key("GPU", "m.gguf", 65536, 0.0, "balanced", ub_size=1024, backend=x) for x in ("CUDA", "Vulkan"))
        self.assertEqual(len({old, a, b}), 3)

    def test_8gb_starts_with_one_guessed_word(self):
        # Never measured on 8 GB, and llama.cpp issue 33673 reports CUDA crashes from two words on.
        self.assertEqual(S.select_llama_profile(8192, ctx=131072)["mtp_n_max"], 1)

    def run_main(self, *argv, gpu, tuned=None):
        buf = io.StringIO(); smi = (gpu["name"], gpu["total_mib"]) if gpu["source"] == "nvidia-smi" else (None, None)
        with patch.object(sys, "argv", ["submoe-serve", "-m", "m.gguf", "--dry-run", *argv]), patch.object(S, "detect_gpu", return_value=gpu), \
             patch.object(S, "detect_nvidia_smi", return_value=smi), patch.object(S, "find_llama_server", return_value=sys.executable), \
             patch.object(S, "autotune_llama_server", return_value=tuned), patch.object(S, "load_autotune_cache", return_value={}), redirect_stdout(buf):
            S.main()
        return buf.getvalue()

    def test_dry_run_on_an_amd_card(self):
        out = self.run_main("--ctx", "65536", gpu=dict(name="AMD Radeon RX 7600", total_mib=8176, backend="Vulkan", source="llama-server"))
        self.assertIn("AMD Radeon RX 7600 (8.0 GB VRAM)", out)
        self.assertIn("--moe-cache-mib 4200", out)

    def test_tuned_mode_is_launched_and_two_words_on_cuda_warn(self):
        tuned = dict(moe_cache_mib=2500, moe_cache_cpu_share=0.0, load_mode="none", ncmoe=None, mtp_n_max=2, mtp_supported=True)
        out = self.run_main("--ctx", "65536", "--auto-tune", tuned=tuned, gpu=dict(name="NVIDIA GTX", total_mib=6144.0, backend="CUDA", source="nvidia-smi"))
        self.assertIn("-lm none", out); self.assertIn("--moe-cache-cpu-share 0.00", out); self.assertIn("--mtp-n-max 1", out)
        out = self.run_main("--ctx", "65536", gpu=dict(name="AMD", total_mib=6144, backend="Vulkan", source="llama-server"), tuned=tuned)
        self.assertNotIn("--mtp-n-max 1", out)

    def test_ram_is_known_on_windows_too(self):
        with patch.object(S, "_windows_memory_mib", return_value=(32000, 24000)), patch.object(S.os, "name", "nt"):
            self.assertEqual(S.available_ram_mib(), 24000)
            self.assertAlmostEqual(S.detect_system_ram_gib(), 31.2, places=1)


if __name__ == "__main__":
    unittest.main()
