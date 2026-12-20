#!/bin/bash
# ~148 GB: GSQ-RCO Q4_K_S + IQ2_S GGUF (shard 1 = all non-ngram weights) and the BF16 HF model.
set -euxo pipefail
export HF_HOME=/vol/hf_cache HF_HUB_CACHE=/vol/hf_cache/hub
python - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download
for f in ["Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"]:
    print(hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", f, local_dir="/vol/gguf"), flush=True)
print(snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "*.safetensors", "tokenizer*"]), flush=True)
PY
du -sh /vol/gguf /vol/hf_cache; df -h /content | tail -1
