#!/bin/bash
# chem14 (three bonds apart) in the 300 K time-to-failure screen; same settings as runs/md_300k.sh.
cd "$(dirname "$0")/.."
for m in atcg atat; do for s in 0 500 1000; do echo "$m overnight2/$m/chem14_s0 $s"; done; done |
  xargs -P 6 -L 1 bash -c 'n=$(basename $1); n=${n%_s0}; ./.venv/bin/python src/md.py runs/$1 --mode langevin --T 300 --ps 10 --start $2 --save 40 --out runs/md/screen300/$0_${n}_s$2 > /dev/null 2>&1'
