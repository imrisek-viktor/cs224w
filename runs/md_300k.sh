#!/bin/bash
# Time-to-failure screen at 300 K (compare runs/md_stability.sh at 400 K): Langevin, up to 10 ps,
# 3 start frames per model, 6 at a time on CPU. Frames every 20 fs for GIFs.
cd "$(dirname "$0")/.."
jobs_=()
for m in atcg atat; do
  for r in edges_blocked/$m/cutoff_rc3 edges_blocked/$m/cutoff_rc4 edges_blocked/$m/cutoff_rc5 \
           edges_blocked/$m/teacher_k4 edges_blocked/$m/nearest_k4 overnight/$m/msg_k4_s0 \
           overnight/$m/msg_k2_s0 edges_blocked/$m/all; do
    for s in 0 500 1000; do jobs_+=("$m $r $s"); done
  done
done
printf '%s\n' "${jobs_[@]}" | xargs -P 6 -L 1 bash -c 'n=$(basename $1); n=${n%_s0}; ./.venv/bin/python src/md.py runs/$1 --mode langevin --T 300 --ps 10 --start $2 --save 40 --out runs/md/screen300/$0_${n}_s$2 > /dev/null 2>&1'
