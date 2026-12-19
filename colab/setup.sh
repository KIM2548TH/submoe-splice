#!/bin/bash
# Prepare a Colab VM to run experiments/14_real_gguf_single_path_l4.py without Modal.
set -euxo pipefail
REPO=/content/repo
mkdir -p /content/vol/gguf /content/vol/hf_cache/hub /content/results
ln -sfn /content/vol /vol
mkdir -p /root && ln -sfn "$REPO/src" /root/src

pip install -q -U "transformers>=5.27.1" "accelerate>=1.3.0" "datasets>=5.2.0" "safetensors>=0.4.5" "huggingface_hub>=0.30.0" ninja hf_xet
python - <<'PY'
import torch, subprocess
print("torch", torch.__version__, "cuda", torch.version.cuda, "cap", torch.cuda.get_device_capability())
print(subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.splitlines()[-1])
PY

# llama.cpp: CUDA headers for the extension + libggml-base.so for the reference dequantizer
[ -d /opt/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp
cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build /opt/llama.cpp/build --target ggml-base -j"$(nproc)"
cp -L "$(find /opt/llama.cpp/build -name 'libggml-base.so*' | head -1)" /root/libggml-base.so
ls -la /root/libggml-base.so
