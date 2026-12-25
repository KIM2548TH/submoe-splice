#!/bin/bash
# sweep.sh CTX "NAME CACHE_MIB SHARE UB MTP" ... : runs lap_speed.py once per setting (cache 0 = no expert cache)
cd "$(dirname "$0")/../../.." || exit 1
M=${MODEL:?path to shard 1 of the model}; B=${LLAMA_SERVER:?path to a CUDA llama-server}
C=$1; shift
for j in "$@"; do set -- $j; k=(); [ "$2" != 0 ] && k=(--moe-cache-mib $2 --moe-cache-cpu-share $3)
  python3 results/exp55_auto_tuner/tools/lap_speed.py results/exp56_laptop_v2/short.jsonl $M $B $1 -cmoe -c $C -b $(( $4 > 512 ? $4 : 512 )) -ub $4 "${k[@]}" --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max $5 --spec-draft-p-min 0.0
  sleep 3; done
