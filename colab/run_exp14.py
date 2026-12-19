"""Run experiment 14's Modal function locally on a Colab GPU VM (after setup.sh + download.sh)."""
import importlib.util, json, os, sys, types

import torch

major, minor = torch.cuda.get_device_capability()
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HOME", "/vol/hf_cache")
os.environ.setdefault("HF_HUB_CACHE", "/vol/hf_cache/hub")


class _Chain:
    def __getattr__(self, _):
        return lambda *a, **k: self


class _App:
    def __init__(self, *a, **k):
        pass

    def function(self, *a, **k):
        return lambda f: f

    def local_entrypoint(self, *a, **k):
        return lambda f: f


modal = types.ModuleType("modal")
modal.App = _App
modal.Image = types.SimpleNamespace(from_registry=lambda *a, **k: _Chain())
modal.Volume = types.SimpleNamespace(from_name=lambda *a, **k: types.SimpleNamespace(commit=lambda: None))
sys.modules["modal"] = modal

path = "/content/repo/experiments/14_real_gguf_single_path_l4.py"
spec = importlib.util.spec_from_file_location("exp14", path)
exp14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp14)

out = exp14.run_exp14_single_path()
out_path = f"/content/results/qwen4_exp14_colab_{torch.cuda.get_device_name(0).replace(' ', '_')}.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print("SAVED", out_path)
print(json.dumps(out, ensure_ascii=False)[:20000])
