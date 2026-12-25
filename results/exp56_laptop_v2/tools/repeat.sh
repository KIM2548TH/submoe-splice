#!/bin/bash
# repeat.sh CTX "NAME CACHE SHARE UB MTP" ... : sweep.sh plus a log of the card's memory every half second, to see how close each start gets to full
cd "$(dirname "$0")" || exit 1; L=../logs/vram_$(date +%H%M%S).csv
nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv,noheader,nounits -lms 500 > "$L" & W=$!
trap 'kill $W' EXIT
./sweep.sh "$@"
awk -F, '{if($2>m)m=$2; if(min==""||$3<min)min=$3} END {print "peak MiB",m,"least free MiB",min}' "$L"
