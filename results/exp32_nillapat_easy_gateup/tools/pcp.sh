#!/bin/bash
# pcp SRC DST : copy with 8 parallel readers, then compare sizes
s=$(stat -c %s $1); truncate -s $s $2; c=$((256<<20)); n=$(( (s+c-1)/c ))
seq 0 $((n-1)) | xargs -P 8 -I{} dd if=$1 of=$2 bs=256M skip={} seek={} count=1 conv=notrunc iflag=fullblock status=none && [ $(stat -c %s $2) = $s ]
