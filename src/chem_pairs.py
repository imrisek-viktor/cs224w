"""Extra-edge lists from bond-graph rules (no trained model; chem14msg also adds the message-size picks).

  chem14    every pair three covalent bonds apart (i-a-b-j, sets a torsion angle) that is beyond 3 Å
            in the median training structure. Size is close to the k=2 budget (AT-AT 66 vs 60 pairs,
            AT-AT-CG-CG 126 vs 118).
  chem14hb  chem14 + pairs between H-bonded partner bases at 3-4.5 Å (close to the k=4 budget).
  chem15    pairs three or four bonds apart beyond 3 Å (k ≈ 5 per atom).
  chem14msg chem14 + the message-size k=2 pairs: does the learned ranking add anything past torsions?
  chem4     pairs exactly four bonds apart beyond 3 Å (chem15 without the torsion pairs).
  chem16    pairs three to five bonds apart beyond 3 Å: does widening the bond rule keep helping?
  baserand  random pairs inside one base, beyond 3 Å, NOT three bonds apart, as many as chem14:
            is it the torsion pairs specifically, or any long pair inside a base? (seed 0)
Bonds and base relations as in src/edge_stats.py (median structure over training frames).

usage: ./.venv/bin/python src/chem_pairs.py   (writes runs/edges_blocked/<mol>/edges/pairs_<name>.npy for each list)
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
    c15 = ((h == 3) | (h == 4)) & (d >= 3.0)
    msg = np.zeros((n, n), bool); P = np.load(f"runs/edges_blocked/{m}/edges/pairs_msg_k2.npy")
    msg[P[:, 0], P[:, 1]] = msg[P[:, 1], P[:, 0]] = True
    pool = np.nonzero((r == "same base") & (d >= 3.0) & (h != 3))[0]
    rnd = np.zeros(len(d), bool); rnd[np.random.default_rng(0).choice(pool, c14.sum(), replace=False)] = True
    c4 = (h == 4) & (d >= 3.0)
    c16 = (h >= 3) & (h <= 5) & (d >= 3.0)
    for name, sel in (("chem14", c14), ("chem14hb", c14 | hb), ("chem15", c15), ("chem14msg", c14 | msg[iu]),
                      ("baserand", rnd), ("chem4", c4), ("chem16", c16)):
        P = np.stack([iu[0][sel], iu[1][sel]], 1)
        np.save(out / f"pairs_{name}.npy", P)
        print(f"{title:12s} {name:9s} {len(P):4d} pairs (k = {2 * len(P) / n:.1f} per atom), "
              f"median distance {np.median(d[sel]):.2f} Å -> {out / f'pairs_{name}.npy'}")
