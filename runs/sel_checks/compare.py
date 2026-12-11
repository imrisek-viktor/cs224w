"""Compare edge rankings on one molecule: Spearman between scores and top-K overlaps at k=2, 4.
usage: ./.venv/bin/python runs/sel_checks/compare.py atat|atcg   (influence files from infl.py)"""
import sys, json, numpy as np
mol = sys.argv[1]
E = f"runs/edges_blocked/{mol}/edges"; f = np.load(f"{E}/influence.npz"); A = json.loads(str(f["args"]))
z = np.load(A["data"])["z"]; n = len(z); iu = np.triu_indices(n, 1); c = np.nonzero(f["pool"])[0]
d = f["dmed"][iu][c]; heavy = (z[iu[0][c]] > 1) & (z[iu[1][c]] > 1)
S = {"teacher(saved)": f["teacher"][iu][c], "nearest": -d, "nearest-heavy": -(d + 100 * ~heavy)}
import glob
for p in sorted(glob.glob(f"runs/sel_checks/I_{mol}_*_30.npy")):
    S["I " + p.split("_cutoff_")[1][:3]] = np.load(p)[iu][c]
pr = np.load(f"{E}/prune_scores.npz"); S["prune-msg"] = pr["msg"]; S["prune-taylor"] = pr["taylor"]
rk = lambda x: np.argsort(np.argsort(x)).astype(float)
names = list(S)
print(f"{mol}: Spearman between scores ({len(c)} pairs)")
print(" " * 15 + "".join(f"{k[:12]:>13s}" for k in names))
for a in names:
    print(f"{a:15s}" + "".join(f"{np.corrcoef(rk(S[a]), rk(S[b]))[0, 1]:13.2f}" for b in names))
It = S["teacher(saved)"]
for k in (2, 4):
    K = int(round(k * n / 2)); top = {a: set(np.argsort(-S[a], kind="stable")[:K]) for a in names}
    print(f"\nk={k} (K={K}) top-K overlap with saved teacher / with nearest; influence covered; mean dist; heavy-heavy")
    for a in names:
        s = list(top[a])
        print(f"  {a:15s} {len(top[a] & top['teacher(saved)']) / K:5.0%} {len(top[a] & top['nearest']) / K:5.0%}"
              f"   cov {It[s].sum() / It.sum():4.0%}   d {d[s].mean():.2f}   heavy {heavy[s].mean():4.0%}")
