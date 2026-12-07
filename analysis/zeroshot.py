"""Zero-shot transfer: the AT-AT model (runs/h1/cutoff_rc5) evaluated on AT-AT-CG-CG without retraining,
next to a model trained on AT-AT-CG-CG (runs/atcg1/cutoff_rc5). Prints force errors per nucleobase, A/T
errors by distance to the nearest C/G atom, and the distances between base centroids.

Uses the random split of the original runs (AT-AT-CG-CG test frames = the atcg1 test set).

usage: ./.venv/bin/python analysis/zeroshot.py   (run from the project root; uses MPS)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # train.py and friends
import train as T  # noqa: E402
from fragments import base_labels, base_of_fragment  # noqa: E402

dev = torch.device("mps")
A = np.load("data/md22_AT-AT.npz")
B = np.load("data/md22_AT-AT-CG-CG.npz")
fragB, zB = np.load("data/md22_AT-AT-CG-CG_fragments.npy"), B["z"]
lab = base_labels(zB, fragB)
print("bases per atom:", {b: int((lab == b).sum()) for b in "ATCG"})

trA = T.random_split(len(A["E"]), 3000, 0, 0)[0]
trB, _, te = T.random_split(len(B["E"]), 2000, 500, 2000)  # same split as the atcg1 runs


def per_atom_err(m):
    """|F_pred - F_ref| on the AT-AT-CG-CG test frames, shape (frames, atoms, 3)."""
    z, R, pc, errs = torch.tensor(zB, device=dev), torch.tensor(B["R"], device=dev), {}, []
    for b in range(0, len(te), 16):
        idx = te[b:b + 16]
        _, F, _, _ = T.run_batch(m, z, R, idx, dev, pc, False)
        errs.append(F.detach().cpu().numpy() - B["F"][idx])
    return np.abs(np.concatenate(errs))


ZS, SCRATCH = "AT-AT model, zero-shot (h1 cutoff_rc5)", "ATCG scratch, 2000 cfg (atcg1 cutoff_rc5)"
# each model keeps the energy scale / neighbour norms of its own training data
models = {ZS: T.load_trained("runs/h1/cutoff_rc5", A, trA, device=dev),
          SCRATCH: T.load_trained("runs/atcg1/cutoff_rc5", B, trB, device=dev)}
err = {name: per_atom_err(m) for name, m in models.items()}

print(f"zero-force baseline MAE: {np.abs(B['F'][te]).mean():.2f}")
for name, e in err.items():
    print(f"{name}: all {e.mean():.2f} | " + "  ".join(f"{b} {e[:, lab == b].mean():.2f}" for b in "ATCG")
          + f" | H {e[:, zB == 1].mean():.2f} heavy {e[:, zB != 1].mean():.2f}")

# A/T atoms by distance to the nearest C/G atom (median test geometry)
e0, e1 = err[ZS].mean((0, 2)), err[SCRATCH].mean((0, 2))
Rm = np.median(B["R"][te[:200]], 0)
d = np.linalg.norm(Rm[:, None] - Rm[None], axis=-1)
at = np.isin(lab, ["A", "T"])
dmin = d[:, ~at].min(1)
print("A/T atoms by distance to nearest C/G atom:  zero-shot vs scratch")
for lo, hi in [(0, 3.5), (3.5, 5), (5, 7), (7, 10), (10, 99)]:
    s = at & (dmin >= lo) & (dmin < hi)
    if s.sum():
        print(f"  {lo:>4}-{hi:<3} Å  n={s.sum():2d}  zero-shot {e0[s].mean():.2f}  scratch {e1[s].mean():.2f}")

# how the bases are arranged: distances between fragment centroids
name = {k: f"{base_of_fragment(zB[fragB == k])}{k}" for k in range(fragB.max() + 1)}
cent = {k: Rm[fragB == k].mean(0) for k in name}
print("fragment centroids distance matrix (base labels):")
print("     " + "  ".join(name[k].rjust(4) for k in cent))
for i in cent:
    print(name[i].rjust(4) + " " + "  ".join(f"{np.linalg.norm(cent[i] - cent[j]):4.1f}" for j in cent))
