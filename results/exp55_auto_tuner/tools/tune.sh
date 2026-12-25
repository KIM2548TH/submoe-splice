#!/bin/bash
#SBATCH -p nvidia-rtx2080 --gres=gpu:1 -c 24 --mem=48G -t 00:30:00
#SBATCH -J exp55-tuner
#SBATCH -o /home/%u/submoe_bench/exp55/out/tune_%j.log
# Exp 55: does `submoe-serve --auto-tune` pick a good setting by itself? One RTX 2080 Ti treated as a 6 GB card.
cd ~/submoe_bench/exp55; export PYTHONPATH=src:$HOME/submoe_bench/exp49/pylib; B=$HOME/submoe_bench
M=/var/tmp/submoe_$USER/Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf
A="-m $M --ctx 65536 --threads 8 --vram-gb 6 --auto-tune --retune --dry-run"
W=${1:-both}
if [ $W != vulkan ]; then date; echo "== CUDA"
python3 -m submoe.serve_cli $A --dev CUDA0 --llama-server $B/exp35_cuda_dualskip/bin/llama-server --autotune-cache out/cuda.json; fi
# The way an AMD card is seen: Vulkan build, and nvidia-smi is not there.
mkdir -p no_smi; printf '#!/bin/sh\nexit 1\n' > no_smi/nvidia-smi; chmod +x no_smi/nvidia-smi
if [ $W != cuda ]; then date; echo "== Vulkan without nvidia-smi"
PATH=$PWD/no_smi:$PATH python3 -m submoe.serve_cli $A --dev Vulkan0 --llama-server $B/e2e/llama-server --autotune-cache out/vulkan.json; fi
date; echo JOBDONE
