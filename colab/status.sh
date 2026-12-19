#!/bin/bash
# Progress summary for colab/run_exp14.py (log: /content/exp14.log)
grep -E '^ +\[|^---|^===|Spliced|Freed|PPL|tok/s|calibration|SAVED|Error|Traceback|Killed' /content/exp14.log | grep -v '\[transformers\]' | tail -n "${1:-25}" | cut -c1-260
pgrep -f run_exp14.py >/dev/null && echo "STATUS: running" || echo "STATUS: not running"
free -g | sed -n 2p; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
