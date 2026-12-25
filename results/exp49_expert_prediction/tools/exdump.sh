#!/bin/bash
#SBATCH -p nvidia-gtx1080 --gres=gpu:2 -c 36 --mem=28G -t 00:40:00
#SBATCH -J exp49-experts
#SBATCH -o /home/%u/submoe_bench/exp49/out/slurm_%j.log
L=/var/tmp/submoe_$USER; F=$L/Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf; cd ~/submoe_bench/exp49; export LD_LIBRARY_PATH=$HOME/submoe_bench/run; ls -l $L | head; date
mkdir -p out/smoke; LIMIT=1 ./exdump $F out/smoke ../run/tok 2> out/smoke.err || { echo SMOKE FAILED; tail -c 1500 out/smoke.err; exit 1; }; date
./exdump $F out ../run/tok 2> out/exdump.err; echo exit $?; date
