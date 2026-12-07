#!/bin/bash
# Time-to-failure screen: Langevin 400 K, up to 5 ps, 3 start frames per model; 6 at a time on CPU.
cd "$(dirname "$0")/.."
jobs_=()
for m in atcg atat; do
  for r in cutoff_rc3 cutoff_rc4 cutoff_rc5 cutoff_rc6 teacher_k4 nearest_k4 all; do
    [ -d runs/edges_blocked/$m/$r ] || continue
    for s in 0 500 1000; do jobs_+=("$m $r $s"); done
  done
done
printf '%s\n' "${jobs_[@]}" | xargs -P 6 -L 1 bash -c './.venv/bin/python src/md.py runs/edges_blocked/$0/$1 --mode langevin --T 400 --ps 5 --start $2 --save 100 --out runs/md/screen/$0_$1_s$2 > /dev/null 2>&1'
