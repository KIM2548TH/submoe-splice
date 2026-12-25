#!/bin/bash
#SBATCH -p nvidia-gtx1080 -c 36 --mem=28G -t 00:40:00
#SBATCH -J exp49-guess
#SBATCH -o /home/%u/submoe_bench/exp49/out/guess_%j.log
cd ~/submoe_bench/exp49/out; export OMP_NUM_THREADS=18 OPENBLAS_NUM_THREADS=18; date
for g in en py th; do PYTHONPATH=../pylib python3 ../expred.py . ../../run/tok $g; date
  for x in "react count1 1" "guess gate1 1" "guess gate2 2" "guess gate4 4" "guess count1 1" "guess branch 1" "guess group 1" "guess word 40" "oracle count1 1" "oracle count1 40"; do set -- $x; ../sim simtop_$g.bin list_$2_$g.bin $3 $1 8192 > sim_${g}_$1_$2_$3.txt & done; wait; done; date; echo ALLDONE
