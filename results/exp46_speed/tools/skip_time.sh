#!/bin/bash
#SBATCH --mem=28G -t 01:00:00
#SBATCH -J exp46b-cpu
#SBATCH -o /home/user/submoe_bench/exp46/out/cpu_%x_%N_%j.log
# skip_time.sh LIB THREADS...
set -euo pipefail
L=/var/tmp/submoe_$USER; mkdir -p -m 700 $L; F=Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf
[ -f $L/$F ] || { ~/submoe_bench/run/pcp ~/submoe_models/$F $L/$F.p && mv $L/$F.p $L/$F; }
cd ~/submoe_bench/exp46; export LD_LIBRARY_PATH=$HOME/submoe_bench/run; lib=$1; shift
lscpu | grep -E 'Model name|^CPU\(s\)|Socket'; for t in "$@"; do ./skip_time $lib $L/$F $t 40; done; echo DONE
