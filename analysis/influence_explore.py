"""Exploratory: how influence ||dF_i/dr_j|| is distributed in the trained 5 Å AT-AT-CG-CG model
(runs/atcg1/cutoff_rc5), over 30 test configurations of the random split. Prints influence by distance
(within vs between bases), how concentrated it is in the 3-5 Å shell a 3 Å graph lacks, how it ranks
against plain distance, and how stable the ranking is across configurations (WRITEUP.md 6.2).

usage: ./.venv/bin/python analysis/influence_explore.py   (run from the project root; CPU, ~1 min)
"""
import sys
from pathlib import Path
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # train.py and friends
import train as T  # noqa: E402
from edge_select import influence_matrices  # noqa: E402

torch.set_num_threads(8)
D = np.load("data/md22_AT-AT-CG-CG.npz")
z = torch.tensor(D["z"])
n = len(z)
tr, _, te = T.random_split(len(D["E"]), 2000, 500, 2000)
m = T.load_trained("runs/atcg1/cutoff_rc5", D, tr)
frag = np.load("data/md22_AT-AT-CG-CG_fragments.npy")
inter = frag[:, None] != frag[None]  # pair in different bases


def spearman(a, b):
    rank = lambda x: np.argsort(np.argsort(x)).astype(float)
    return np.corrcoef(rank(a), rank(b))[0, 1]


t0 = time.time()
conf = D["R"][te[:30]]
I = np.stack(list(influence_matrices(m, z, conf)))  # (k, n, n)
d = np.linalg.norm(conf[:, :, None] - conf[:, None], axis=-1)
k = len(conf)
print(f"{k} configs, {time.time() - t0:.0f} s")

# all pairs i < j, symmetrized influence, pooled over configurations
iu = np.triu_indices(n, 1)
Isym = (I + I.transpose(0, 2, 1)) / 2
Iu, du = Isym[:, iu[0], iu[1]].ravel(), d[:, iu[0], iu[1]].ravel()
iv = np.broadcast_to(inter[iu], (k, len(iu[0]))).ravel()


def mean_or_nan(x):
    return x.mean() if len(x) else float("nan")


print("mean influence by distance (all pairs):")
for lo, hi in [(0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 12), (12, 99)]:
    s = (du >= lo) & (du < hi)
    print(f"  {lo:>2}-{hi:<2} Å  n/cfg {s.sum() / k:6.0f}  mean {Iu[s].mean():8.3f}   "
          f"intra-base {mean_or_nan(Iu[s & ~iv]):8.3f}  inter-base {mean_or_nan(Iu[s & iv]):8.3f}")

# the shell a 3 Å graph lacks but the 5 Å teacher sees directly
s = (du >= 3) & (du < 5)
cs = np.cumsum(np.sort(Iu[s])[::-1]) / Iu[s].sum()
print("3-5 Å shell: share of total influence captured by the top x% of pairs:")
for f in [0.05, 0.1, 0.25, 0.5]:
    print(f"  top {f:4.0%}: {cs[int(f * s.sum()) - 1]:.0%}")
print(f"3-5 Å shell: Spearman(influence, -distance) = {spearman(Iu[s], -du[s]):.2f}")

# per configuration: top 25% of shell pairs by influence vs by distance
ov, interI, interD = [], [], []
for c in range(k):
    Ik, dk = Isym[c][iu], d[c][iu]
    idx = np.nonzero((dk >= 3) & (dk < 5))[0]
    K = len(idx) // 4
    by_infl, by_dist = set(idx[np.argsort(-Ik[idx])[:K]]), set(idx[np.argsort(dk[idx])[:K]])
    ov.append(len(by_infl & by_dist) / K)
    interI.append(inter[iu][list(by_infl)].mean()); interD.append(inter[iu][list(by_dist)].mean())
shell0 = (d[0][iu] >= 3) & (d[0][iu] < 5)
print(f"top-25% of 3-5 Å pairs: overlap influence-vs-nearest {np.mean(ov):.0%}; inter-base share: "
      f"by influence {np.mean(interI):.0%}, by nearest {np.mean(interD):.0%}, all shell pairs {inter[iu][shell0].mean():.0%}")

# stability: do the same atom pairs rank high in every configuration?
Ibar = ((I.mean(0) + I.mean(0).T) / 2)[iu]
sb = (np.median(d, 0)[iu] >= 3) & (np.median(d, 0)[iu] < 5)
ranks = [spearman(Isym[c][iu][sb], Ibar[sb]) for c in range(k)]
print(f"stability: Spearman of per-config influence vs mean influence (fixed pairs, 3-5 Å median distance): {np.mean(ranks):.2f}")
