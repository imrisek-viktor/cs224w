"""What does the teacher's influence ranking add beyond distance? -> printed tables (+ optional json).

Uses runs/edges_blocked/<mol>/edges/influence.npz (teacher influence I_ij, median distances, candidate pool)
written by src/edge_select.py, and covalent fragments (bases) from src/fragments.py.

  1. how well distance predicts influence on the candidate pool (Spearman, fit of log I on d);
  2. spread of influence at a fixed distance (0.25 Å bins);
  3. at each budget, the pairs only the teacher picks vs only nearest picks: distance, intra/inter-base,
     H-bonded partner base vs stacked base, element pairs, influence they carry;
  4. which pair types carry more influence than their distance predicts (residual of the fit).

usage: ./.venv/bin/python src/analyze_selection.py atcg 4 8
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fragments import SYM, fragments  # noqa: E402

mol, budgets = sys.argv[1], [float(b) for b in sys.argv[2:]] or [4.0]
E = Path(f"runs/edges_blocked/{mol}/edges")
f = np.load(E / "influence.npz")
A = json.loads(str(f["args"]))
D = np.load(A["data"])
z = D["z"]; n = len(z)
tr = np.load(A["split"])["tr"]
frag, _ = fragments(z, D["R"][tr])
It, dmed, pool = f["teacher"], f["dmed"], f["pool"]
iu = np.triu_indices(n, 1)
cand = np.nonzero(pool)[0]
I, d = It[iu][cand], dmed[iu][cand]
ii, jj = iu[0][cand], iu[1][cand]

# base-level relation: H-bonded partner (some H...N/O across the two bases < 2.3 Å median) or other (stacked)
hb_partner = set()
for a in range(n):
    for b in range(n):
        if frag[a] != frag[b] and z[a] == 1 and z[b] in (7, 8) and dmed[a, b] < 2.3:
            hb_partner.add(frozenset((frag[a], frag[b])))


def rel(i, j):
    if frag[i] == frag[j]:
        return "intra-base"
    return "H-bond partner" if frozenset((frag[i], frag[j])) in hb_partner else "stacked/other"


def kind(i, j):
    return "".join(sorted(SYM[int(z[i])] + SYM[int(z[j])], key="HCNO".index))


R = np.array([rel(i, j) for i, j in zip(ii, jj)])
K_ = np.array([kind(i, j) for i, j in zip(ii, jj)])
print(f"== {mol}: {n} atoms, {len(np.unique(frag))} bases, {len(cand)} candidate pairs "
      f"({A['pool'][0]}-{A['pool'][1]} Å), teacher {Path(A['teacher']).name}")

# 1. distance as a predictor
rk = lambda x: np.argsort(np.argsort(x)).astype(float)
rho = np.corrcoef(rk(I), rk(-d))[0, 1]
c = np.polyfit(d, np.log(I), 1)
res = np.log(I) - np.polyval(c, d)
r2 = 1 - res.var() / np.log(I).var()
print(f"\n1. Spearman(influence, -distance) = {rho:.2f}; log I = {c[1]:.2f} {c[0]:+.2f} d explains R^2 = {r2:.2f}"
      f"; residual sd = {res.std():.2f} (x{np.exp(res.std()):.1f} in influence)")

# 2. spread at fixed distance
print("\n2. influence within 0.25 Å distance bins (teacher I, arbitrary units)")
print(f"   {'bin':>11s} {'pairs':>5s} {'median':>8s} {'p90/p10':>8s} {'max/min':>8s}")
for lo in np.arange(A["pool"][0], A["pool"][1], 0.25):
    m = (d >= lo) & (d < lo + 0.25)
    if m.sum() >= 5:
        x = I[m]
        print(f"   {lo:.2f}-{lo + .25:.2f} {m.sum():5d} {np.median(x):8.3f} {np.percentile(x, 90) / np.percentile(x, 10):8.1f}"
              f" {x.max() / x.min():8.1f}")

# 3. disagreements
ot, on = np.argsort(-I, kind="stable"), np.argsort(d, kind="stable")
tot = I.sum()
for k in budgets:
    K = int(round(k * n / 2))
    T, N_ = set(ot[:K]), set(on[:K])
    to, no, both = np.array(sorted(T - N_)), np.array(sorted(N_ - T)), np.array(sorted(T & N_))
    print(f"\n3. budget k={k:g} ({K} pairs): shared {len(both)} ({len(both) / K:.0%}), teacher-only {len(to)}, "
          f"nearest-only {len(no)}")
    print(f"   teacher influence covered: teacher {I[list(T)].sum() / tot:.0%}, nearest {I[list(N_)].sum() / tot:.0%}; "
          f"the {len(to)} differing pairs carry {I[to].sum() / tot:.1%} (teacher-only) vs {I[no].sum() / tot:.1%} "
          f"(nearest-only)")
    for name, s in (("shared", both), ("teacher-only", to), ("nearest-only", no)):
        if len(s) == 0:
            continue
        rc = Counter(R[s]); kc = Counter(K_[s]).most_common(5)
        print(f"   {name:13s} dist {d[s].mean():.2f} Å [{d[s].min():.2f}-{d[s].max():.2f}]  median I {np.median(I[s]):.3f}  "
              + "  ".join(f"{r} {rc.get(r, 0) / len(s):.0%}" for r in ("intra-base", "H-bond partner", "stacked/other")))
        print(f"   {'':13s} elements " + ", ".join(f"{e} {c_ / len(s):.0%}" for e, c_ in kc))

# 4. residuals by pair type
print("\n4. influence relative to what distance predicts (geometric mean of I / fit), by pair type, >= 8 pairs")
rows = []
for r in ("intra-base", "H-bond partner", "stacked/other"):
    for e in sorted(set(K_)):
        m = (R == r) & (K_ == e)
        if m.sum() >= 8:
            rows.append((np.exp(res[m].mean()), r, e, m.sum(), d[m].mean()))
for g, r, e, cnt, dm in sorted(rows, reverse=True):
    print(f"   {r:15s} {e:3s} n={cnt:4d}  mean d {dm:.2f} Å  x{g:.2f}")
