"""
Zero-Local-Bandwidth Direct Upload of Verified `Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf` (15.12 GB)
from Modal Volume (`submoe-research-vol:/vol/gguf_spliced/`) to Hugging Face (~$0.02 CPU cost, ~90s).

Usage:
  HF_TOKEN=hf_... modal run scripts/upload_t2_to_hf.py --repo-id <YOUR_HF_USERNAME>/Qwen4-35B-A3B-SubMoE-T2-GGUF
"""

import os
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARD_LOCAL = os.path.join(REPO_ROOT, "configs", "HF_MODEL_CARD_T2.md")
CONFIG_LOCAL = os.path.join(REPO_ROOT, "configs", "qwen4_t2_25tensors.json")

app = modal.App("submoe-hf-upload-t2")
vol = modal.Volume.from_name("submoe-research-vol", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.30.0", "hf_xet")
    .add_local_file(CARD_LOCAL, remote_path="/root/README.md")
    .add_local_file(CONFIG_LOCAL, remote_path="/root/qwen4_t2_25tensors.json")
)


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_local_environ(["HF_TOKEN"])],
)
def upload_to_hf(repo_id: str, private: bool = False):
    from huggingface_hub import HfApi

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN missing in environment!")
    gguf_path = "/vol/gguf_spliced/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf"
    assert os.path.exists(gguf_path), f"Missing spliced GGUF on volume: {gguf_path}"
    sz_gb = os.path.getsize(gguf_path) / 1e9
    print(f"Uploading {gguf_path} ({sz_gb:.2f} GB) -> https://huggingface.co/{repo_id} ...", flush=True)

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj="/root/README.md",
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add SubMoE-T2 GGUF Model Card",
    )
    api.upload_file(
        path_or_fileobj="/root/qwen4_t2_25tensors.json",
        path_in_repo="qwen4_t2_25tensors.json",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add exact 25/80 T2 sensitivity tensor list",
    )
    api.upload_file(
        path_or_fileobj=gguf_path,
        path_in_repo="Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload verified drop-in SubMoE-T2 GGUF (15.12 GB, zero-requantize)",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"UPLOAD COMPLETE: {url}", flush=True)
    return url


@app.local_entrypoint()
def main(repo_id: str, private: bool = False):
    if not os.environ.get("HF_TOKEN"):
        tok_file = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.exists(tok_file):
            with open(tok_file, "r", encoding="utf-8") as f:
                os.environ["HF_TOKEN"] = f.read().strip()
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            "Missing Hugging Face write token! Run: HF_TOKEN=hf_... modal run scripts/upload_t2_to_hf.py --repo-id <USER>/Qwen4-35B-A3B-SubMoE-T2-GGUF"
        )
    url = upload_to_hf.remote(repo_id=repo_id, private=private)
    print(f"Published: {url}")
