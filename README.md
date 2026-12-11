# Choosing Better Edges for GNN Force Fields

CS224W project by Viktor Imrisek and Emiyare Ikwut-Ukwa.

GNN force fields usually connect every pair of atoms closer than a cutoff radius, and their cost grows
with the number of edges. We keep a cheap 3 Å graph and add a short, fixed list of extra atom pairs
that go through a second message channel. On MD22 AT-AT and AT-AT-CG-CG this beats every plain cutoff
with fewer edges. The best extra edges connect atoms three covalent bonds apart: a learned ranking
(message size) picks mostly these pairs, and a rule that adds all of them, with no training, beats
every learned list of the same size.

**Demo:** [colab/demo.ipynb](colab/demo.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imrisek-viktor/cs224w/blob/main/colab/demo.ipynb)
runs the PyTorch Geometric model, builds the three-bonds-apart list, evaluates trained checkpoints,
trains a small model and runs a short MD simulation. It takes a few minutes on a free Colab CPU.

## Main results

Test force MAE in kcal/mol/Å on a blocked split; mean of two seeds, except the 3 Å cutoff and the
AT-AT same-parameter cutoff (one seed).
Full table, controls and caveats: [STATUS.md](STATUS.md) and [REPORT.md](REPORT.md).

| Model | AT-AT | AT-AT-CG-CG |
|---|---|---|
| cutoff 3 Å | 1.99 | 2.27 |
| cutoff 5 Å | 1.32 | 2.01 |
| cutoff 5 Å, same parameter count as ours | 1.28 | 1.88 |
| 3 Å + 4 extra edges per atom (best learned ranking) | 1.07 | 1.61 |
| 3 Å + all pairs three bonds apart (~2 per atom, no training) | 1.21 | 1.60 |

Training twice as long mostly closes the gap on AT-AT; on AT-AT-CG-CG a clear gap remains. In MD at
300 K every model eventually breaks a bond, and the more accurate models (extra edges, or cutoffs that
are larger or trained longer) tend to fail sooner. A second experiment fine-tunes an AT-AT model
on AT-AT-CG-CG ([runs/transfer/RESULTS.md](runs/transfer/RESULTS.md)).

## Layout

| Path | Contents |
|---|---|
| `src/` | data prep, models, training, edge selection, MD, timing |
| `experiments/` | sweep launchers (resumable job queues) |
| `runs/` | one directory per trained model, plus the later launchers (`runs/overnight*.py`, `runs/md_*.sh`) |
| `analysis/` | tables and figures from finished runs |
| `data/` | converted MD22 datasets, base labels, splits |
| `figs/` | figures |
| `colab/` | the demo notebook and the script that builds it |
| `tests/regression.py` | runs every entry point on tiny inputs and compares with a recorded baseline |

Other documents: [REPORT.md](REPORT.md) (results write-up), [STATUS.md](STATUS.md) (all numbers),
[WRITEUP.md](WRITEUP.md) (early log; its numbers use a random split that leaks between train and
test and are superseded), `milestone/` (milestone report).

Each run directory has `args.json` (exact arguments), `log.csv` (per-epoch metrics), `test.json`
(test metrics) and `best.pt` (best-validation weights); most also have `last.pt` (resume state).
`data/edges/` and `runs/edges_blocked/<mol>/edges/` hold the ranked and selected pair lists
(`pairs_<rule>_k<budget>.npy`).

### Key files

| File | What it does |
|---|---|
| `src/train.py` | model (plain cutoff, or cutoff + extra-pair channel) and training loop |
| `src/pyg_model.py` | the same model written with PyTorch Geometric; loads the same checkpoints |
| `src/pyg_check.py`, `src/test_pyg.py` | check that the PyG model matches `train.py`, and its tests |
| `src/prep_md22.py`, `src/fragments.py`, `src/make_split.py` | MD22 → `data/*.npz`, base labels, blocked split |
| `src/edge_select.py` | influence ranking from a trained large-cutoff model |
| `src/prune_score.py` | message-size ranking from a model given every candidate pair |
| `src/chem_pairs.py` | bond-graph lists: three bonds apart (chem14) and controls |
| `src/edge_stats.py`, `src/analyze_selection.py` | what each rule picks; influence vs distance |
| `src/bench_eval.py` | time one energy + force evaluation |
| `src/md.py`, `src/render_traj.py` | MD with a trained model; render trajectories to GIFs (needs PyMOL) |
| `src/transfer.py`, `src/blocked_split.py` | transfer AT-AT → AT-AT-CG-CG (uses its own blocked split) |
| `src/figures.py`, `analysis/blog_figs.py` | figures |

## Setup

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
```

The converted datasets are in `data/`. To rebuild them, download AT-AT and AT-AT-CG-CG from
[sgdml.org](http://www.sgdml.org/#datasets), then run `src/prep_md22.py <file>`,
`src/fragments.py data/<name>.npz` and `src/make_split.py data/<name>.npz` (see each file's usage line).

Tested with Python 3.13 and PyTorch 2.15 on Apple-silicon Macs (CPU and MPS) and on Colab.

## Reproducing

Run from the repo root with `./.venv/bin/python`. The launchers are job queues: rerunning one skips
finished runs and resumes unfinished ones.

| Result | Command |
|---|---|
| cutoffs, influence / nearest / random lists, all pairs | `experiments/edges_blocked.py` → `runs/edges_blocked/` |
| message-size lists and second seeds | `src/prune_score.py runs/edges_blocked/<mol>`, then `runs/overnight_seeds.py` |
| three bonds apart and its controls | `src/chem_pairs.py`, then `runs/overnight2.py` and `runs/overnight3.py` |
| same-parameter cutoffs, longer training, other bond counts | `runs/overnight4.py`, `runs/overnight5.py` |
| timing | `runs/bench/run_v3.sh` |
| MD time to failure | `runs/md_300k.sh`, `runs/md_300k_chem14.sh`, then `runs/md_summary.py runs/md/screen300` |
| transfer | `experiments/transfer_sweep.py`, then `analysis/summarize_transfer.py` |
| figures | `src/figures.py`, `analysis/blog_figs.py` |

A single model, for example 3 Å plus the three-bonds-apart list on AT-AT-CG-CG
(the arguments of `runs/overnight2/atcg/chem14_s0`):

```bash
./.venv/bin/python src/train.py --data data/md22_AT-AT-CG-CG.npz --split data/md22_AT-AT-CG-CG_split.npz \
  --mode pairs --pairs runs/edges_blocked/atcg/edges/pairs_chem14.npy --rc 3 --rl 7 \
  --sched wsd --max_epochs 800 --decay_epochs 150 --hours 40 --device mps --out runs/my_chem14
```

Every run's `args.json` records its exact arguments; `src/train.py --help` lists them all.

The folders `runs/h1`, `h2`, `atcg1`, `atcg2`, `edges_atat`, `edges_atcg` hold early experiments on a
random split; the results above don't use them.

To check that a code change leaves every entry point's output unchanged:

```bash
./.venv/bin/python tests/regression.py record baseline.json   # before the change
./.venv/bin/python tests/regression.py check baseline.json    # after it
```
