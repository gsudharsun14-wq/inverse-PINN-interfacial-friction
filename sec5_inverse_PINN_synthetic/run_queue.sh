#!/bin/bash
# usage: run_queue.sh "00:0 05:2 ..."   (noise:seed) — one inverse run at a time, 1 thread
cd "$(dirname "$0")"
for c in $1; do n=${c%%:*}; sd=${c##*:}; nm=LM_noise${n}_seed${sd}
  [ -f data/fresh/runs/$nm.pkl ] && continue
  python3 -c "import sys; sys.path.insert(0,'shared'); from synth_common import synthetic_dataset; print(synthetic_dataset(int('$n')/100, $sd))" >/dev/null
  TORCH_THREADS=1 OPTIMIZER=LM NEP_B=150 EARLY_STOP=1 NET_SEED=1 PARTA_CKPT=$PWD/data/fresh/partA_fresh.pt \
    python3 shared/run_case.py data/synthetic_noise${n}_seed${sd}.pkl data/fresh/runs/$nm.pkl >> data/fresh/runs/${nm}_log.txt 2>&1
done
