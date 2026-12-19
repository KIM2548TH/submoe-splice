"""Run experiment 14's Modal function locally on a Colab GPU VM (after setup.sh + download.sh)."""
import json, os, sys, types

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
src = open(path, encoding="utf-8").read()

# On GPUs with >40 GB VRAM, drop two workarounds that only exist to fit the L4's 22 GB:
#  - moving embed_tokens to CPU before the Q4_K_S step (breaks generate() on transformers 5.27:
#    "Expected all tensors to be on the same device, cuda:0 and cpu")
#  - Q4_K_S perplexity with 256-token chunks; use 512 like every other model so it is comparable.
BIG_GPU = torch.cuda.get_device_properties(0).total_memory > 40e9
PATCHES = [
    ("    model.model.embed_tokens.weight = nn.Parameter(orig_emb_w.data.cpu(), requires_grad=False)\n", ""),
    ("    model.model.embed_tokens.forward = types.MethodType(_emb_cpu_fwd, model.model.embed_tokens)\n", ""),
    ('q4_ppl = {"en_24k": eval_ppl(en_ids, chunk_len=256), "python_16k": eval_ppl(code_ids, chunk_len=256), "thai_wiki_16k": eval_ppl(thai_ids, chunk_len=256)}',
     'q4_ppl = {"en_24k": eval_ppl(en_ids, chunk_len=512), "python_16k": eval_ppl(code_ids, chunk_len=512), "thai_wiki_16k": eval_ppl(thai_ids, chunk_len=512)}'),
]
if BIG_GPU:
    for a, b in PATCHES:
        assert src.count(a) == 1, f"patch target not found exactly once: {a[:80]}"
        src = src.replace(a, b)
    print("Applied big-GPU patches: embed_tokens stays on GPU, Q4_K_S PPL at chunk_len=512", flush=True)

exp14 = types.ModuleType("exp14")
exp14.__file__ = path
exec(compile(src, path, "exec"), exp14.__dict__)

out = exp14.run_exp14_single_path()
out_path = f"/content/results/qwen4_exp14_colab_{torch.cuda.get_device_name(0).replace(' ', '_')}.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print("SAVED", out_path)
print(json.dumps(out, ensure_ascii=False)[:20000])
