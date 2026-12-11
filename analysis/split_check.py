"""How close are test frames to training frames under train.py's random split (used before the blocked split)?

Prints, per dataset: distance (in trajectory frames) from each test frame to its nearest training
frame, and how fast forces decorrelate / atoms move with frame lag.

usage: ./.venv/bin/python analysis/split_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # train.py and friends
from train import random_split  # noqa: E402

LAGS = [1, 2, 5, 10, 20, 50]
for name, ntr, nva, nte in [("AT-AT", 3000, 500, 5000), ("AT-AT-CG-CG", 2000, 500, 2000)]:
    D = np.load(f"data/md22_{name}.npz")
    N = len(D["E"])
    tr, _, te = random_split(N, ntr, nva, nte)
    tr = np.sort(tr)
    gap = np.abs(te[:, None] - tr[None]).min(1)
    F = D["F"].reshape(N, -1); F = F - F.mean(0)
    ac = [np.mean(np.sum(F[:-l] * F[l:], 1) / np.sqrt(np.sum(F[:-l] ** 2, 1) * np.sum(F[l:] ** 2, 1))) for l in LAGS]
    R = D["R"]
    rms = [np.sqrt(((R[:-l] - R[l:]) ** 2).sum(-1).mean()) for l in LAGS]
    print(f"{name}: {N} frames; test frame -> nearest training frame: median {np.median(gap):.0f} frames, "
          f"{np.mean(gap <= 1):.0%} adjacent to a training frame, max {gap.max()}")
    print("   lag (frames)       " + " ".join(f"{l:5d}" for l in LAGS))
    print("   force correlation  " + " ".join(f"{a:5.2f}" for a in ac))
    print("   atom RMS move (Å)  " + " ".join(f"{a:5.2f}" for a in rms))
