#!/bin/bash
# Timing v3: v2 plus chem14 (three bonds apart), interleaved in one run per setting.
cd "$(dirname "$0")/../.."
mkdir -p runs/bench/v3
for m in atcg atat; do
  for dev in cpu mps; do
    for bs in 1 32; do
      ./.venv/bin/python src/bench_eval.py --sweep runs/bench/sweep_$m --device $dev --bs $bs --out runs/bench/v3/${m}_${dev}_bs${bs}.json
    done
  done
done
