#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 00:15:00
#SBATCH -o /home/%u/submoe_bench/ceiling/out_cpu.log
L=/var/tmp/submoe_$USER; cd ~/submoe_bench/ceiling; export LD_LIBRARY_PATH=$PWD
for m in Qwen4-35B-A3B-SubMoE-T2 HALF-SubMoE-T2 Qwen4-35B-A3B-GSQ-RCO-Q4_K_S; do ./llama-bench -m $L/$m-00001-of-00002.gguf -dev none -ngl 0 -fa 1 -ctk q4_0 -ctv q4_0 -t 16 -p 512 -n 128 -r 3 -o jsonl 2>>cpu.err | python3 -c "
import sys,json
for l in sys.stdin: d=json.loads(l); print('$m','prefill' if d['n_prompt'] else 'decode',round(d['avg_ts'],2),d['samples_ts'],d.get('devices'),d.get('n_gpu_layers'),flush=True)"; done; echo ALLDONE
