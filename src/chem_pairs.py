"""Chemistry-only extra-edge lists (no trained model): controls for the learned rankings.

  chem14    every pair three covalent bonds apart (i-a-b-j, sets a torsion angle) that is beyond 3 Å
            in the median training structure. Size is close to the k=2 budget (AT-AT 66 vs 60 pairs,
            AT-AT-CG-CG 126 vs 118).
  chem14hb  chem14 + pairs between H-bonded partner bases at 3-4.5 Å (close to the k=4 budget).
Bonds and base relations as in src/edge_stats.py (median structure over training frames).

usage: ./.venv/bin/python src/chem_pairs.py   (writes runs/edges_blocked/<mol>/edges/pairs_chem14*.npy)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
src = open(Path(__file__).parent / "edge_stats.py").read()
exec(src[:src.index("# ---------------------------------------------------------------- 1.")])  # setup, bond_hops

for m in ("atat", "atcg"):
    D, tr, z, n, frag, dmed, rel, title = setup(m)
    hop = bond_hops(z, dmed)
    iu = np.triu_indices(n, 1)
    d, h, r = dmed[iu], hop[iu], rel[iu]
    c14 = (h == 3) & (d >= 3.0)
    hb = (r == "H-bond partner") & (d >= 3.0) & (d < 4.5)
    out = Path(f"runs/edges_blocked/{m}/edges")
    for name, sel in (("chem14", c14), ("chem14hb", c14 | hb)):
        P = np.stack([iu[0][sel], iu[1][sel]], 1)
        np.save(out / f"pairs_{name}.npy", P)
        print(f"{title:12s} {name:9s} {len(P):4d} pairs (k = {2 * len(P) / n:.1f} per atom), "
              f"median distance {np.median(d[sel]):.2f} Å -> {out / f'pairs_{name}.npy'}")
