#!/bin/bash
# runs Section 5.3 (noise, LM) and then Section 5.2 (optimizers); each step skips results that already exist
cd "$(dirname "$0")"
python3 adding_noise/run_noise_fresh.py > adding_noise/run_noise_fresh_log.txt 2>&1
python3 optimizer_analysis/run_optimizers.py > optimizer_analysis/run_optimizers_log.txt 2>&1
echo ALL DONE
