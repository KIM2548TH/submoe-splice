#!/bin/bash
# Full pipeline; log to /content/run.log. Usage: nohup bash colab/run_all.sh > /content/run.log 2>&1 &
set -euxo pipefail
cd /content/repo
bash colab/setup.sh
bash colab/download.sh
python -u colab/run_exp14.py
echo ALL_DONE
