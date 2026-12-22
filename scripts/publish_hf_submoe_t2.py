"""
1-Command Cloud-to-Cloud Hugging Face Publisher for SubMoE-T2 GGUF Models (~10 Gbps, ~$0.01 CPU!).

Uploads straight from cached Modal volumes -> Hugging Face Hub with ZERO local disk or home upload bandwidth:
  1. Qwen4-35B-A3B-SubMoE-T2-GGUF (from mlkklm2267 volume `submoe-research-vol:/gguf_spliced/`):
       - Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf (15.12 GB, already built & verified!)
       - Qwen4-35B-A3B-SubMoE-T2-00002-of-00002.gguf (paired ngram-Q8_0 shard)
       - README.md (docs/HF_MODEL_CARD_QWEN4_T2.md)
  2. Qwen3-30B-A3B-SubMoE-T2-GGUF (from suphitchaya9131 volume `submoe-qwen3-vol:/gguf_qwen3/`):
       - Splices Qwen3-30B-A3B-SubMoE-T2.gguf (~11.8 GB single file, 30/96 boundary+sensitive tensors)
         using ZeroRequantTensorSplicer and uploads directly with docs/HF_MODEL_CARD_QWEN3_T2.md!

Usage (pass HF_TOKEN via environment variable — never hardcoded!):
  HF_TOKEN=hf_xxx MODAL_PROFILE=mlkklm2267 modal run scripts/publish_hf_submoe_t2.py --target qwen4 --repo-id <USER>/Qwen4-35B-A3B-SubMoE-T2-GGUF
  HF_TOKEN=hf_xxx MODAL_PROFILE=suphitchaya9131 modal run scripts/publish_hf_submoe_t2.py --target qwen3 --repo-id <USER>/Qwen3-30B-A3B-SubMoE-T2-GGUF
"""

import os
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = modal.App("submoe-publish-hf-gguf")
vol_qwen4 = modal.Volume.from_name("submoe-research-vol", create_if_missing=True)
vol_qwen3 = modal.Volume.from_name("submoe-qwen3-vol", create_if_missing=True)

pub_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.30.0", "hf_xet", "numpy>=2.0.0")
    .add_local_dir(os.path.join(REPO_ROOT, "src"), remote_path="/root/src")
    .add_local_file(os.path.join(REPO_ROOT, "docs", "HF_MODEL_CARD_QWEN4_T2.md"), remote_path="/root/README_QWEN4.md")
    .add_local_file(os.path.join(REPO_ROOT, "docs", "HF_MODEL_CARD_QWEN3_T2.md"), remote_path="/root/README_QWEN3.md")
)


@app.function(image=pub_image, cpu=4, memory=16384, timeout=1800, volumes={"/vol": vol_qwen4})
def upload_qwen4_t2(repo_id: str, hf_token: str, include_shard2: bool = True):
    import glob
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    shard1 = "/vol/gguf_spliced/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf"
    assert os.path.exists(shard1), f"Missing {shard1}"
    print(f"Uploading {shard1} ({os.path.getsize(shard1)/1e9:.2f} GB) -> {repo_id} ...", flush=True)
    api.upload_file(
        path_or_fileobj=shard1,
        path_in_repo="Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf",
        repo_id=repo_id,
        repo_type="model",
    )

    if include_shard2:
        cands = glob.glob("/vol/gguf_spliced/ngram/*ngram*.gguf")
        if cands:
            shard2 = cands[0]
            print(f"Uploading {shard2} ({os.path.getsize(shard2)/1e9:.2f} GB) as shard-2 -> {repo_id} ...", flush=True)
            api.upload_file(
                path_or_fileobj=shard2,
                path_in_repo="Qwen4-35B-A3B-SubMoE-T2-00002-of-00002.gguf",
                repo_id=repo_id,
                repo_type="model",
            )

    api.upload_file(
        path_or_fileobj="/root/README_QWEN4.md",
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"DONE! Live at {url}", flush=True)
    return url


@app.function(image=pub_image, cpu=4, memory=16384, timeout=1800, volumes={"/vol": vol_qwen3})
def splice_and_upload_qwen3_t2(repo_id: str, hf_token: str):
    import sys
    sys.path.insert(0, "/root/src")
    from huggingface_hub import HfApi
    from submoe.gguf_tensor_splicer import ZeroRequantTensorSplicer

    hot_gguf = "/vol/gguf_qwen3/Qwen3-30B-A3B-Q4_K_S.gguf"
    cold_gguf = "/vol/gguf_qwen3/Qwen3-30B-A3B-UD-IQ2_XXS.gguf"
    out_gguf = "/vol/gguf_qwen3/Qwen3-30B-A3B-SubMoE-T2.gguf"

    ts = ZeroRequantTensorSplicer(hot_gguf=hot_gguf, cold_gguf=cold_gguf)
    upgrade = ts.resolve_upgrade_set(preset="boundary", target_count=30)
    plan = ts.estimate_plan(upgrade)
    print(f"Splicing Qwen3-30B-A3B-SubMoE-T2: {plan}", flush=True)
    res = ts.splice_to_gguf(out_gguf, upgrade)
    vol_qwen3.commit()
    print(f"Built {out_gguf} ({res['actual_file_bytes']/1e9:.2f} GB)", flush=True)

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=out_gguf,
        path_in_repo="Qwen3-30B-A3B-SubMoE-T2.gguf",
        repo_id=repo_id,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj="/root/README_QWEN3.md",
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"DONE! Live at {url}", flush=True)
    return url


@app.local_entrypoint()
def main(target: str = "qwen4", repo_id: str = "", include_shard2: bool = True):
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        tok_file = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.exists(tok_file):
            hf_token = open(tok_file, "r", encoding="utf-8").read().strip()
    if not hf_token.startswith("hf_"):
        raise RuntimeError("Set a valid write HF_TOKEN=hf_... environment variable or ~/.cache/huggingface/token.")
    if not repo_id:
        raise RuntimeError("Provide --repo-id <HF_USER>/<REPO_NAME>")
    if target == "qwen4":
        print(upload_qwen4_t2.remote(repo_id, hf_token, include_shard2))
    elif target == "qwen3":
        print(splice_and_upload_qwen3_t2.remote(repo_id, hf_token))
    else:
        raise ValueError(f"Unknown target: {target} (expected 'qwen4' or 'qwen3')")
