#!/bin/bash
# Timing v2: main sweep plus message-size and k=2 models, interleaved in one run per setting.
# Superseded by run_v3.sh: sweep_<mol> now also holds chem14, so rerunning this matches v3, not v2.
cd "$(dirname "$0")/../.."
mkdir -p runs/bench/v2
for m in atcg atat; do
  for dev in cpu mps; do
    for bs in 1 32; do
      ./.venv/bin/python src/bench_eval.py --sweep runs/bench/sweep_$m --device $dev --bs $bs --out runs/bench/v2/${m}_${dev}_bs${bs}.json
    done
  done
done
