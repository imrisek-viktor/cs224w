# Which atoms need to talk? Long-range edges and transfer in SchNet-style force fields (MD22)

CS224W project, Viktor Imrisek and Emiyare Ikwut-Ukwa.

**Demo:** [colab/demo.ipynb](colab/demo.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imrisek-viktor/cs224w/blob/main/colab/demo.ipynb)
walks through the PyTorch Geometric model, builds the three-bonds-apart edge list, evaluates trained
checkpoints, trains a small model and runs a short MD simulation (runs on a free Colab CPU in a few minutes).

> **⚠️ Warning:** results so far use a random frame split of a single MD trajectory, so test frames sit
> 2–3 steps from training frames and absolute errors are optimistic. A blocked split with gaps is
> now implemented (`src/make_split.py`, WRITEUP.md §1.1) and a rerun on it is in progress. `analysis/split_check.py` reproduces the leak numbers.

**Start with [WRITEUP.md](WRITEUP.md)** for the experiments so far, the results, and the proposed
direction (transfer from AT-AT to AT-AT-CG-CG). The original proposal is `CS224W_project__2_.pdf`.

## Layout

```
src/            library and pipeline (everything else imports from here)
analysis/       tables and figures from finished runs
experiments/    sweep launchers (job queues and launch scripts)
runs/           experiment outputs, one directory per run
data/           converted MD22 datasets, fragment labels, splits, selected edge lists
colab/          demo.ipynb (PyG demo, built by build_demo.py); older training notebook
tests/          regression check for refactors
```

**src/**
```
train.py            model (cutoff / dense / gated / pairs) + training loop, checkpoint/resume, shared helpers
prep_md22.py        MD22 .xyz or sGDML .npz -> data/<name>.npz (keys z, R, F, E)
fragments.py        covalent fragments (nucleobases) -> data/<name>_fragments.npy; A/T/C/G labels
make_split.py       blocked train/val/test split with gaps -> data/<name>_split.npz (train.py --split)
blocked_split.py    blocked split used by the transfer runs -> data/md22_AT-AT-CG-CG_split_transfer.npz
                    (a different block layout from make_split.py; to be rerun on that split)
edge_select.py      influence (||dF_i/dr_j||) of teacher/student models -> ranked extra-edge lists
transfer.py         transfer AT-AT -> AT-AT-CG-CG: one scratch / finetune / frozen / zeroshot run at N labels
```

**analysis/**
```
summarize.py           table + validation curves for a run directory
summarize_transfer.py  tables + error-vs-N figure for runs/transfer
plot_atat_curves.py    AT-AT curves figure (runs/atat_val_curves.png)
plot_edges.py          validation curves for an edge-budget sweep (<root>/val_curves.png)
plot_cost.py           AT-AT-CG-CG accuracy vs time per epoch (runs/edges_atcg/cost_vs_error.png)
zeroshot.py            AT-AT model evaluated on AT-AT-CG-CG, errors per nucleobase
influence_explore.py   exploratory influence-by-distance analysis on AT-AT-CG-CG
split_check.py         how close test frames are to training frames under the random split
```

**experiments/** (outputs go to the matching folder in `runs/`)
```
jobqueue.py         shared job queue: per-device slots (MPS / CPU), skips finished runs, resumable
edges_atat.py       AT-AT edge-budget sweep (runs/edges_atat/)
edges_atcg.py       AT-AT-CG-CG edge-budget sweep (runs/edges_atcg/)
edges_blocked.py    both edge sweeps on the blocked split, teachers and edge selection included (runs/edges_blocked/)
transfer_sweep.py   transfer sweep (runs/transfer/, results in runs/transfer/RESULTS.md)
*.sh                earlier launch scripts: launch_overnight.sh (runs/h1), sweep_headroom.sh (runs/h2),
                    overnight_atcg.sh (runs/atcg1)
```

**runs/**
```
h1, h2              AT-AT headroom experiments
atcg1               AT-AT-CG-CG headroom + gates (before the distance-encoding fix)
atcg2               AT-AT-CG-CG after the fix (partial, from Colab)
edges_*             edge-budget sweeps
transfer            experiment B (transfer)
```
`data/edges/<molecule>/` holds influence matrices and selected edge lists (`pairs_<method>_k<budget>.npy`).

Each run directory has `args.json` (exact arguments), `log.csv` (per-epoch metrics), `test.json`
(final test metrics, when finished), `best.pt` (best-validation weights), `last.pt` (resume state) and,
for the WSD sweeps, `stable_ep<N>.pt` (full state at epoch N, before the LR decay).
Note: dense/gated checkpoints in `runs/h1`, `runs/h2` and `runs/atcg1` use the old shared distance
encoding and won't load into the current `train.py`; cutoff checkpoints load fine.

## Setup

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
```

The converted datasets are in `data/`. To rebuild them from the original MD22 files
(http://www.sgdml.org/#datasets), download the `.xyz` or `.npz` and run
`./.venv/bin/python src/prep_md22.py <file>`, then `./.venv/bin/python src/fragments.py data/<name>.npz`.

## Examples

```bash
# train a cutoff model on AT-AT-CG-CG (device: cpu, mps or cuda)
./.venv/bin/python src/train.py --data data/md22_AT-AT-CG-CG.npz --mode cutoff --rc 5 \
  --ntrain 2000 --nval 500 --ntest 2000 --sched cosine --max_epochs 300 --device mps --out runs/test_cutoff

# dense / gated: add --mode dense --rl 24, or --mode gated --rl 24 --lam 3
# resume a stopped run: rerun the same command with --resume

./.venv/bin/python analysis/summarize.py runs/atcg1     # table + runs/atcg1/val_curves.png
./.venv/bin/python analysis/zeroshot.py                 # zero-shot transfer table
```

Tested with Python 3.13, PyTorch 2.5, NumPy 2.x on an M4 Pro Mac (MPS) and a Colab T4 (CUDA).

## Reproducing the sweeps

Each launcher is a job queue: rerunning it skips finished runs and resumes unfinished ones, so it is
safe to stop and restart. Run from the repo root, e.g.

```bash
nohup caffeinate -i ./.venv/bin/python experiments/edges_blocked.py >> runs/edges_blocked/queue.log 2>&1 &
./.venv/bin/python experiments/transfer_sweep.py      # then: ./.venv/bin/python analysis/summarize_transfer.py
```

`caffeinate` keeps a Mac awake while the lid is open; closing the lid still sleeps it and stalls the runs.

## Regression check

`tests/regression.py` runs tiny CPU versions of every entry point (training, transfer, edge selection,
data prep, analysis scripts, and the job queues in a dry mode) in a temporary copy of the repo and
compares their outputs with a recorded baseline. Use it to check that a refactor changes nothing:

```bash
./.venv/bin/python tests/regression.py record baseline.json   # before the change
./.venv/bin/python tests/regression.py check baseline.json    # after it (-k train,queues for a subset)
```
