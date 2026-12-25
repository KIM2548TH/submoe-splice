#!/bin/bash
#SBATCH -p nvidia-gtx1080 --gres=gpu:1 -c 36 --mem=28G -t 00:30:00
#SBATCH -J exp47b-load
#SBATCH -o /home/user/submoe_bench/exp47/out/slurm_%j.log
L=/var/tmp/submoe_$USER; F=Qwen4-35B-A3B-SubMoE-T2-Fast-v2; [ -e $L/$F-00002-of-00002.gguf ] || ln -s $HOME/submoe_models/Qwen4-35B-A3B-ngram-Q8_0.gguf $L/$F-00002-of-00002.gguf
cd ~/submoe_bench/exp47; LD_LIBRARY_PATH=../e2e ../e2e/llama-server --list-devices 2>&1 | tail -4
python3 prefill_opt.py $L/$F-00001-of-00002.gguf out/prefill_opt.jsonl 16 "2048+-lm=none" "512+-lm=none" "4096+-lm=none"
