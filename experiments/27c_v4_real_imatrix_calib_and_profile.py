"""
Experiment 27c: two inputs that Exp 27b was missing.
  1. calibrate (H200): the real Exp 26b recipe - imatrix E[(rw*z)^2] and per-layer gate thresholds - saved to
     /vol/calib/ this time, plus BF16 generations as the control for language-mixing checks.
  2. profile (L4): where the ~200 ms per token of Exp 27b goes, when the 40-layer MoE kernels need only ~2.4 ms.
     Runs once with Modal's default CPU reservation (as 27b did) and once with cpu=8.

  modal run --detach experiments/27c_v4_real_imatrix_calib_and_profile.py --what calib|profile
"""

import importlib.util
import json
import os
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
BASE_REMOTE = "/root/exp27b.py"
BASE_LOCAL = os.path.join(HERE, "27b_v4_hotq4_nf2_l4_t4_e2e.py")


def _load_27b():
    path = BASE_REMOTE if os.path.exists(BASE_REMOTE) else BASE_LOCAL
    spec = importlib.util.spec_from_file_location("exp27b", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b27 = _load_27b()
app = modal.App("submoe-exp27c-calib-profile")
vol = b27.vol
image = b27.image.add_local_file(BASE_LOCAL, remote_path=BASE_REMOTE)

CALIB_PATH = "/vol/calib/qwen4_v4_imatrix_taus.pt"
NUM_LAYERS, NUM_EXPERTS, D_MODEL, D_FF, TOP_K = 40, 256, 2048, 512, 8

PROMPTS = {
    "en": "Explain clearly in three sentences how Mixture-of-Experts reduces inference cost:",
    "th": "อธิบายสั้นๆ 3 ประโยคว่าโมเดล Mixture-of-Experts ช่วยประหยัดเวลาคำนวณได้อย่างไร:",
    "code": "Write a clean Python function `binary_search(arr, target)` with docstring:\n```python\n",
    "th_food": "วิธีทำผัดกะเพราหมูสับแบบง่ายๆ ทีละขั้นตอน:",
    "th_history": "เล่าประวัติย่อของกรุงศรีอยุธยาเป็นภาษาไทย:",
    "th_health": "ข้อดีของการนอนหลับให้เพียงพอมีอะไรบ้าง:",
}


def count_cjk(text):
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def load_sources():
    from huggingface_hub import hf_hub_download, snapshot_download
    repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
    hf_dir = snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    q4 = hf_hub_download(repo, "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    iq2 = hf_hub_download(repo, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", local_dir="/vol/gguf_qwen4")
    with open("/root/qwen4_t2_25tensors.json") as f:
        t2 = set(json.load(f)["tensors"])
    return hf_dir, q4, iq2, t2


@app.function(image=image, gpu="H200", cpu=8.0, memory=147456, timeout=2400, volumes={"/vol": vol})
def calibrate():
    import types
    from concurrent.futures import ThreadPoolExecutor

    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    t0 = time.time()
    GGUFReader = b27._common_helpers()[0]
    hf_dir, q4_path, iq2_path, t2_set = load_sources()
    gguf_q4, gguf_iq2 = GGUFReader(q4_path), GGUFReader(iq2_path)
    tok = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda:0").eval()
    layers = model.model.layers
    print(f"Loaded BF16 in {time.time() - t0:.0f}s", flush=True)

    # BF16 control: does the unquantized model itself mix Chinese into Thai on these prompts?
    control = {}
    for k, p in PROMPTS.items():
        ids = tok.encode(p, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=96, do_sample=False)
        txt = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True).strip()
        control[k] = {"cjk_chars": count_cjk(txt), "text": txt}
        print(f"  [BF16 {k}] cjk={control[k]['cjk_chars']} {txt[:160]!r}", flush=True)

    # Same data split as Exp 26b
    def batches(ids, n, bs=4):
        seqs = [ids[i * 512:(i + 1) * 512] for i in range(n)]
        return [torch.tensor(seqs[i:i + bs], dtype=torch.long) for i in range(0, n, bs)]

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    cal_ids = tok.encode("\n\n".join(x for x in wt["text"] if len(x.strip()) > 30), add_special_tokens=False)
    py = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_ids = tok.encode("\n\n".join(x["output"] for x in py.select(range(800)) if len(x["output"]) > 120), add_special_tokens=False)
    th_parts = []
    for row in load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True):
        if len(row["text"]) > 400:
            th_parts.append(row["text"])
        if len(th_parts) >= 80:
            break
    th_ids = tok.encode("\n\n".join(th_parts), add_special_tokens=False)
    cal_batches = batches(cal_ids, 8)
    imat_batches = cal_batches + batches(py_ids[32 * 512:], 8) + batches(th_ids[32 * 512:], 8)

    state = {"mode": "imat"}
    imat = torch.zeros((NUM_LAYERS, NUM_EXPERTS, D_FF), device="cuda", dtype=torch.float32)
    gate_samples = [[] for _ in range(NUM_LAYERS)]

    def make_fwd(l):
        def _fwd(ex, hs, top_i, top_w):
            out = torch.zeros_like(hs)
            buf = []
            for e in torch.unique(top_i).tolist():
                if e >= NUM_EXPERTS:
                    continue
                tk, pos = torch.where(top_i == e)
                gate, up = F.linear(hs[tk], ex.gate_up_proj[e]).chunk(2, dim=-1)
                g = ex.act_fn(gate)
                z = g * up
                rw = top_w[tk, pos, None]
                if state["mode"] == "imat":
                    imat[l, e] += ((z.float() ** 2) * rw.float() ** 2).sum(dim=0)
                elif len(buf) < 64:
                    buf.append(g.abs().reshape(-1)[::4].float())
                out.index_add_(0, tk, (F.linear(z, ex.down_proj[e]) * rw).to(out.dtype))
            if buf:
                gate_samples[l].append(torch.cat(buf).cpu())
            return out
        return _fwd

    for l in range(NUM_LAYERS):
        ex = layers[l].mlp.experts
        ex.forward = types.MethodType(make_fwd(l), ex)

    with torch.no_grad():
        for b in imat_batches:
            model(input_ids=b.cuda(), use_cache=False)
    print(f"imatrix done at {time.time() - t0:.0f}s", flush=True)

    # Gate thresholds are calibrated on the T2 gate/up weights that v4.0 actually runs, like Exp 26b
    def gate_up(l):
        parts = []
        for part in ("gate", "up"):
            name = f"blk.{l}.ffn_{part}_exps.weight"
            parts.append((gguf_q4 if name in t2_set else gguf_iq2).dequant_3d(name))
        return l, torch.cat(parts, dim=1)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for l, gu in pool.map(gate_up, range(NUM_LAYERS)):
            layers[l].mlp.experts.gate_up_proj.data.copy_(gu.cuda())
    state["mode"] = "gate"
    with torch.no_grad():
        for b in cal_batches:
            model(input_ids=b.cuda(), use_cache=False)

    def taus(q):
        out = []
        for l in range(NUM_LAYERS):
            s = torch.cat(gate_samples[l]).sort().values
            out.append(float(s[int(q * (len(s) - 1))]))
        return out

    calib = {"imatrix": imat.cpu(), "tau22": taus(0.22), "tau35": taus(0.35)}
    os.makedirs(os.path.dirname(CALIB_PATH), exist_ok=True)
    torch.save(calib, CALIB_PATH)
    vol.commit()

    # How different was 27b's weight-norm proxy? Share of the true hot 25% columns that it also picked.
    overlap = []
    for l in range(NUM_LAYERS):
        ex = layers[l].mlp.experts
        dn = ex.down_proj.data.float()
        proxy = (dn ** 2).sum(dim=1) * (ex.gate_up_proj.data[:, D_FF:].float() ** 2).sum(dim=2)
        seen = imat[l].sum(dim=1) > 0
        a = torch.zeros_like(proxy, dtype=torch.bool).scatter_(1, proxy.topk(128, dim=1).indices, True)
        c = torch.zeros_like(proxy, dtype=torch.bool).scatter_(1, imat[l].topk(128, dim=1).indices, True)
        overlap.append(float((a & c)[seen].float().sum() / (128 * seen.sum())))
    res = {
        "bf16_control": control,
        "tau22": [round(t, 5) for t in calib["tau22"]],
        "tau35": [round(t, 5) for t in calib["tau35"]],
        "experts_never_seen_in_imatrix": int((imat.sum(dim=2) == 0).sum()),
        "proxy_vs_imatrix_hot_overlap_mean": round(sum(overlap) / len(overlap), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(json.dumps({k: v for k, v in res.items() if k != "bf16_control"}), flush=True)
    return res


def _profile(label):
    import cProfile
    import io
    import pstats
    import sys
    import types
    from collections import defaultdict

    import torch
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM
    from transformers.models.qwen4_moe import modeling_qwen4_moe

    sys.path.insert(0, "/root")
    import cuda_gguf_kernel as cgk

    t0 = time.time()
    ext = cgk.build_cuda_gguf_extension("/opt/llama.cpp", build_dir="/tmp/submoe_build")
    GGUFReader, _, _, pack_v4_layer = b27._common_helpers()
    hf_dir, q4_path, iq2_path, t2_set = load_sources()
    gguf_q4, gguf_iq2 = GGUFReader(q4_path), GGUFReader(iq2_path)
    tok = AutoTokenizer.from_pretrained(hf_dir, subfolder="tokenizer-compat")
    model = Qwen4MoeForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True).eval()
    ws = cgk.allocate_nf3_workspace(64, TOP_K, D_MODEL, D_FF)

    def make_fwd(w):
        wg, wu, tg, tu, packed = w

        def _fwd(ex, hs, top_i, top_w):
            x, ti, tw = hs.float().contiguous(), top_i.int().contiguous(), top_w.float().contiguous()
            outs = []
            for s in range(0, x.shape[0], 32):
                n = min(32, x.shape[0] - s)
                ext.dualskip_v4_hotq4_nf2_forward_ws(
                    x[s:s + n], ti[s:s + n], tw[s:s + n], wg, wu, *packed,
                    ws["x_q"], ws["act_idx"], ws["act_z"], ws["act_cnt"], ws["out"][:n],
                    tg, tu, 0.09, None, 16 if n == 1 else 0)
                outs.append(ws["out"][:n].to(hs.dtype, copy=True))
            return torch.cat(outs)
        return _fwd

    for l, layer in enumerate(model.model.layers):
        gn, un = f"blk.{l}.ffn_gate_exps.weight", f"blk.{l}.ffn_up_exps.weight"
        wg, tg = (gguf_q4 if gn in t2_set else gguf_iq2).raw_3d(gn)
        wu, tu = (gguf_q4 if un in t2_set else gguf_iq2).raw_3d(un)
        ex = layer.mlp.experts
        packed = pack_v4_layer(ex.down_proj.data, ex.gate_up_proj.data)
        ex._parameters.clear()
        ex.forward = types.MethodType(make_fwd((wg.cuda(), wu.cuda(), tg, tu, packed)), ex)

    # Same PLE-on-CPU placement as 27b; only the >1 GB table stays in host memory
    cpu_mods = {}
    for name, mod in model.named_modules():
        for pn, p in mod.named_parameters(recurse=False):
            if p.numel() * p.element_size() > 1_000_000_000 and any(t in f"{name}.{pn}".lower() for t in ("ple", "ngram", "engram")):
                cpu_mods[name] = {"class": type(mod).__name__, "param": pn, "shape": list(p.shape), "dtype": str(p.dtype)}

                def _cpu_fwd(self_m, *a, _orig=mod.forward, **kw):
                    a = [v.cpu() if isinstance(v, torch.Tensor) else v for v in a]
                    kw = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in kw.items()}
                    r = _orig(*a, **kw)
                    return tuple(v.cuda() if isinstance(v, torch.Tensor) else v for v in r) if isinstance(r, tuple) else r.cuda()
                mod.forward = types.MethodType(_cpu_fwd, mod)
    for name, mod in model.named_modules():
        if name in cpu_mods:
            continue
        for pn, p in list(mod._parameters.items()):
            if p is not None:
                mod._parameters[pn] = torch.nn.Parameter(p.data.cuda(), requires_grad=False)
        for bn, b in list(mod._buffers.items()):
            if b is not None:
                mod._buffers[bn] = b.cuda()
    torch.cuda.empty_cache()
    print(f"[{label}] ready in {time.time() - t0:.0f}s; host-resident: {cpu_mods}", flush=True)

    def cpu_ms():  # plain Python speed, to expose CPU throttling
        t = time.perf_counter()
        x = 0
        for i in range(3_000_000):
            x += i & 7
        return round((time.perf_counter() - t) * 1e3, 1)

    ids = tok.encode(PROMPTS["en"], return_tensors="pt").cuda()
    sync = torch.cuda.synchronize

    @torch.no_grad()
    def prefill():
        out = model(input_ids=ids, use_cache=True)
        return out.past_key_values, out.logits[:, -1:].argmax(-1)

    @torch.no_grad()
    def step(cache, nxt):
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        return out.past_key_values, out.logits[:, -1:].argmax(-1)

    prefill(); sync()
    t = time.perf_counter(); cache, nxt = prefill(); sync()
    prefill_ms = (time.perf_counter() - t) * 1e3
    for _ in range(4):
        cache, nxt = step(cache, nxt)
    sync()
    issue, total = [], []
    for _ in range(24):
        t = time.perf_counter()
        cache, nxt = step(cache, nxt)
        t1 = time.perf_counter()
        sync()
        issue.append((t1 - t) * 1e3)
        total.append((time.perf_counter() - t) * 1e3)
    med = lambda v: round(sorted(v)[len(v) // 2], 2)
    res = {
        "label": label, "cpu_count": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)),
        "torch_threads": torch.get_num_threads(), "python_3M_loop_ms": [cpu_ms() for _ in range(3)],
        "host_resident": cpu_mods, "prompt_tokens": int(ids.shape[1]), "prefill_ms": round(prefill_ms, 1),
        "decode_step_ms_median": med(total), "decode_step_ms_minmax": [round(min(total), 1), round(max(total), 1)],
        "python_issue_ms_median": med(issue), "decode_tok_s": round(1000 / med(total), 2),
    }
    print(json.dumps(res), flush=True)

    # generate() itself, against the bare loop above
    t = time.perf_counter()
    with torch.no_grad():
        gen = model.generate(ids, max_new_tokens=32, do_sample=False)
    sync()
    n_new = int(gen.shape[1] - ids.shape[1])
    res["generate_ms_per_token"] = round((time.perf_counter() - t) * 1e3 / n_new, 1)

    # Inclusive wall time per module kind with a sync on both sides
    acc, cnt, stack, handles = defaultdict(float), defaultdict(int), [], []

    def pre(m, a):
        sync(); stack.append(time.perf_counter())

    def post(key):
        def h(m, a, o):
            sync(); acc[key] += (time.perf_counter() - stack.pop()) * 1e3; cnt[key] += 1
        return h
    for name, mod in model.named_modules():
        key = ".".join("N" if s.isdigit() else s for s in name.split(".")) + f" <{type(mod).__name__}>"
        handles += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post(key))]
    for _ in range(8):
        cache, nxt = step(cache, nxt)
    for h in handles:
        h.remove()
    res["module_ms_per_token"] = {k: [round(v / 8, 3), cnt[k] // 8] for k, v in sorted(acc.items(), key=lambda kv: -kv[1])[:45]}

    pr = cProfile.Profile()
    pr.enable()
    for _ in range(8):
        cache, nxt = step(cache, nxt)
    sync()
    pr.disable()
    for sort in ("tottime", "cumtime"):
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats(sort).print_stats(35)
        res[f"cprofile_{sort}_8steps"] = s.getvalue()

    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            cache, nxt = step(cache, nxt)
        sync()
    ka = prof.key_averages()
    res["torch_ops_per_token"] = sum(e.count for e in ka if e.key.startswith("aten::")) // 4
    res["gpu_busy_ms_per_token"] = round(sum(e.self_device_time_total for e in ka) / 4000, 2)
    res["torch_top_cpu_4steps"] = ka.table(sort_by="self_cpu_time_total", row_limit=25)
    res["torch_top_gpu_4steps"] = ka.table(sort_by="self_cuda_time_total", row_limit=25)
    with open(modeling_qwen4_moe.__file__) as f:
        res["modeling_source"] = f.read()
    res["elapsed_sec"] = round(time.time() - t0, 1)
    return res


@app.function(image=image, gpu="L4", memory=147456, timeout=2400, volumes={"/vol": vol})
def profile_default_cpu():
    return _profile("default_cpu")


@app.function(image=image, gpu="L4", cpu=8.0, memory=147456, timeout=2400, volumes={"/vol": vol})
def profile_cpu8():
    return _profile("cpu8")


@app.local_entrypoint()
def main(what: str = "profile"):
    fns = {"calib": {"calib": calibrate}, "profile": {"default_cpu": profile_default_cpu, "cpu8": profile_cpu8}}[what]
    calls = {k: f.spawn() for k, f in fns.items()}
    out = {}
    for k, c in calls.items():
        try:
            out[k] = c.get()
        except Exception as e:  # keep the other run's numbers
            out[k] = {"error": f"{type(e).__name__}: {e}"[:2000]}
            print(f"{k} FAILED: {out[k]['error'][:500]}", flush=True)
        src = out[k].pop("modeling_source", None)
        if src:
            with open(os.path.join(os.path.dirname(REPO_ROOT), "tmp", "modeling_qwen4_moe.py"), "w") as f:
                f.write(src)
    path = os.path.join(REPO_ROOT, "results", f"qwen4_exp27c_{what}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {path}")
