"""Builds colab/demo.ipynb (the PyG demo). usage: python colab/build_demo.py colab/demo.ipynb"""
import json
import sys

REPO = "https://github.com/imrisek-viktor/cs224w"
cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

md(f"""
# Which atoms need to talk? A 3 Å graph plus a few extra edges

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imrisek-viktor/cs224w/blob/main/colab/demo.ipynb)

Demo for our CS224W project (Viktor Imrisek, Emiyare Ikwut-Ukwa). Code: [{REPO}]({REPO}).

A GNN force field is usually a radius graph: atoms closer than $r_c$ exchange messages. Cost grows with the number of edges, roughly as $r_c^3$. We keep a cheap **3 Å graph** and add a **fixed list of extra atom pairs**, which go through their own message channel. The best pairs turn out to be atoms **three covalent bonds apart**, and a one-line rule finds them.

This notebook:
1. loads MD22 AT-AT-CG-CG (118 atoms) and counts edges at different cutoffs;
2. walks through the PyTorch Geometric model;
3. builds the three-bonds-apart list from the bond graph;
4. evaluates our trained checkpoints (3 Å, 5 Å, and 3 Å + three bonds apart);
5. trains a small model from scratch for a few minutes;
6. runs a short MD simulation with the trained model.

Runs on the free Colab CPU; a GPU makes step 5 faster (Runtime → Change runtime type → GPU).
""")

md("## 0. Setup\nInstall PyG and fetch only the files we need from the repo (code, one dataset, three checkpoints).")
code("""
%pip install -q torch_geometric
!git clone -q --depth 1 --filter=blob:none --no-checkout https://github.com/imrisek-viktor/cs224w.git /content/cs224w
%cd /content/cs224w
!git sparse-checkout set --no-cone /src/pyg_model.py /data/md22_AT-AT-CG-CG.npz /data/md22_AT-AT-CG-CG_split.npz \\
    /runs/edges_blocked/atcg/edges/pairs_chem14.npy \\
    /runs/edges_blocked/atcg/cutoff_rc3/ /runs/edges_blocked/atcg/cutoff_rc5/ /runs/overnight2/atcg/chem14_s0/ \\
    '!/runs/**/last.pt' '!/runs/**/stable_ep*.pt'
!git checkout -q main && ls src data
""")
code("""
import sys, time, inspect
import numpy as np
import torch
import matplotlib.pyplot as plt
sys.path.insert(0, "src")
from pyg_model import (ForceField, CFConv, Interaction, extra_graph, energy_and_forces,
                       load_checkpoint, molecule_batch)

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
print("device:", dev, "| torch", torch.__version__)
""")

md("""
## 1. Data and edge counts
MD22 AT-AT-CG-CG: two stacked A–T and two G–C base pairs, 118 atoms, with DFT energies (kcal/mol) and forces (kcal/mol/Å). We use a **blocked split**: the trajectory is cut into time blocks, and whole blocks go to train, validation or test, so test frames are never right next to a training frame.
""")
code("""
D = np.load("data/md22_AT-AT-CG-CG.npz"); S = np.load("data/md22_AT-AT-CG-CG_split.npz")
z, R, F, E = D["z"], D["R"], D["F"], D["E"]
tr, va, te = S["tr"], S["va"], S["te"]
N = len(z)
print(f"{len(R)} frames, {N} atoms, elements {dict(zip(*np.unique(z, return_counts=True)))}")
print(f"train / val / test = {len(tr)} / {len(va)} / {len(te)} frames")

# neighbours per atom at different cutoffs, averaged over 200 training frames
d = np.linalg.norm(R[tr[:200], :, None] - R[tr[:200], None], axis=-1)
for rc in (2.0, 3.0, 4.0, 5.0, 6.0):
    print(f"cutoff {rc:.0f} Å: {((d < rc).sum(-1) - 1).mean():5.1f} neighbours per atom")
""")

md("""
## 2. The model in PyTorch Geometric
A SchNet-style network (3 layers, 64 features). Each layer updates atom $i$ with two sums:

$$\\mathbf h_i \\leftarrow \\mathbf h_i + \\sum_{j:\\, d_{ij}<3\\,\\text{Å}} \\phi(\\mathbf h_j, \\mathrm{rbf}(d_{ij}))\\, f_c(d_{ij}) + \\sum_{j\\in\\mathcal S(i)} \\tilde\\phi(\\mathbf h_j, \\widetilde{\\mathrm{rbf}}(d_{ij}))\\, \\tilde f(d_{ij})$$

The first sum is the usual 3 Å cutoff graph; the second is the fixed extra-pair list $\\mathcal S$, with its own filter and a distance basis on [0, 7] Å. Both use the same `MessagePassing` layer:
""")
code("print(inspect.getsource(CFConv))")
md("The extra edges come from a fixed `(K, 2)` list of atom indices. PyG stacks a batch of molecules into one big graph, so the list is shifted by each molecule's first atom (`data.ptr`):")
code("print(inspect.getsource(extra_graph))")
md("The two channels have separate weights and are added. The extra channel's filter starts at zero, so at initialisation the model *is* the plain 3 Å model:")
code("print(inspect.getsource(Interaction))")
md("Forces are $\\mathbf F_i = -\\partial E / \\partial \\mathbf r_i$, from autograd (`create_graph=True` when we train on forces):")
code("print(inspect.getsource(energy_and_forces))")

md("""
## 3. The three-bonds-apart rule
Atoms one or two bonds apart are always within 3 Å; they fix bond lengths and angles. Atoms **three bonds apart** (i–a–b–j) sit at about 3.0–3.6 Å, and their distance sets the **torsion angle** around the a–b bond, which a distance-only model can't easily see from short edges. Classical force fields have a separate term for exactly these pairs.

The rule: bonds from covalent radii in the median training structure, bonds apart by breadth-first search, keep pairs exactly three bonds apart that are beyond 3 Å.
""")
code("""
R_COV = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}
idx = tr[np.linspace(0, len(tr) - 1, 200).astype(int)]
dmed = np.median(np.linalg.norm(R[idx, :, None] - R[idx, None], axis=-1), axis=0)   # median structure
rcov = np.array([R_COV[int(a)] for a in z])
bonds = (dmed < rcov[:, None] + rcov[None] + 0.4) & ~np.eye(N, dtype=bool)
hops = np.where(np.eye(N, dtype=bool), 0, np.inf)                                  # bonds apart (BFS)
front = np.eye(N, dtype=bool)
for k in range(1, N):
    front = ((front.astype(int) @ bonds.astype(int)) > 0) & np.isinf(hops)
    if not front.any(): break
    hops[front] = k
i, j = np.triu_indices(N, 1)
keep = (hops[i, j] == 3) & (dmed[i, j] >= 3.0)
pairs = np.stack([i[keep], j[keep]], 1)

print(f"{bonds.sum() // 2} covalent bonds, {(hops[i, j] == 3).sum()} pairs three bonds apart, "
      f"{len(pairs)} of them beyond 3 Å  ->  {2 * len(pairs) / N:.1f} extra edges per atom")
print(f"median distance of the kept pairs: {np.median(dmed[i[keep], j[keep]]):.2f} Å")
saved = np.load("runs/edges_blocked/atcg/edges/pairs_chem14.npy")
print("same as the list used in the report:", np.array_equal(pairs, saved))
""")
code("""
# picture: the 3 Å graph of one configuration (grey) and the three-bonds-apart pairs (red)
x = R[te[0]]
col = {1: "white", 6: "dimgray", 7: "royalblue", 8: "orange"}
fig = plt.figure(figsize=(8, 8)); ax = fig.add_subplot(projection="3d")
dx = np.linalg.norm(x[:, None] - x[None], axis=-1)
for a, b in zip(*np.nonzero(np.triu(dx < 3.0, 1))):
    ax.plot(*x[[a, b]].T, color="0.8", lw=0.5)
for a, b in pairs:
    ax.plot(*x[[a, b]].T, color="crimson", lw=1.2)
ax.scatter(*x.T, c=[col[int(t)] for t in z], s=[25 if t == 1 else 60 for t in z], edgecolor="k", lw=0.3)
ax.set_title(f"AT-AT-CG-CG: 3 Å graph (grey) + {len(pairs)} three-bonds-apart pairs (red)")
ax.set_aspect("equal"); ax.view_init(elev=20, azim=-60); ax.set_axis_off()
plt.subplots_adjust(0, 0, 1, 0.95); plt.show()
""")

md("""
## 4. Our trained models
Three checkpoints from the report, all trained 800 epochs on the same 2,000 frames: a plain 3 Å cutoff, a plain 5 Å cutoff, and 3 Å + the three-bonds-apart list. We evaluate test force error, count edges, and time one energy + force evaluation.
""")
code("""
runs = {"cutoff 3 Å": "runs/edges_blocked/atcg/cutoff_rc3",
        "cutoff 5 Å": "runs/edges_blocked/atcg/cutoff_rc5",
        "3 Å + three bonds apart": "runs/overnight2/atcg/chem14_s0"}
sub = te[np.linspace(0, len(te) - 1, 400).astype(int)]          # 400 test frames (the report uses all 1,630)

def n_edges(model, x):
    from pyg_model import radius_graph
    data = molecule_batch(z, x[None])
    e = radius_graph(data.pos, model.rc, data.batch).shape[1]
    if hasattr(model, "pairs"):
        e += extra_graph(model.pairs, data, model.rl).shape[1]
    return e

res = {}
for name, run in runs.items():
    model = load_checkpoint(run, device=dev)
    err = []
    for k in range(0, len(sub), 50):
        _, Fp = energy_and_forces(model, molecule_batch(z, R[sub[k:k + 50]]).to(dev))
        err.append(np.abs(Fp.cpu().numpy().reshape(-1, N, 3) - F[sub[k:k + 50]]).mean())
    one = molecule_batch(z, R[te[:1]]).to(dev)
    threads = torch.get_num_threads()
    if dev == "cpu": torch.set_num_threads(1)                        # time on one CPU thread, as in the report
    for _ in range(3): energy_and_forces(model, one)                 # warm-up
    t0 = time.perf_counter()
    for _ in range(20): energy_and_forces(model, one)
    if dev == "cuda": torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 20 * 1e3
    torch.set_num_threads(threads)
    res[name] = (np.mean(err), n_edges(model, R[te[0]]), sum(p.numel() for p in model.parameters()), ms)
    print(f"{name:26s} force MAE {res[name][0]:.2f} kcal/mol/Å   {res[name][1]:5d} edges   "
          f"{res[name][2]:6d} parameters   {ms:5.1f} ms per evaluation ({'1 CPU thread' if dev == 'cpu' else 'GPU'})")
""")
code("""
fig, ax = plt.subplots(figsize=(6, 4))
for name, (mae, e, _, _) in res.items():
    ax.scatter(e, mae, s=60, color="crimson" if "bonds" in name else "grey", zorder=3)
    ax.annotate(name, (e, mae), textcoords="offset points", xytext=(6, 6))
ax.set_xlabel("edges per configuration"); ax.set_ylabel("test force MAE (kcal/mol/Å)")
ax.set_title("Fewer edges, lower error"); ax.margins(x=0.25, y=0.15); ax.grid(alpha=0.3); plt.show()
""")
md("""
In the report (full test set; two seeds except 3 Å): 3 Å 2.27, 5 Å 2.01, 3 Å + three bonds apart **1.60**, with about half the edges of 5 Å. A 5 Å cutoff widened to the same parameter count reaches 1.88. On one CPU thread, time follows the number of edges, so the three-bonds model is much faster than 5 Å. On a GPU with a single small molecule, kernel-launch overhead dominates and the second channel costs a little extra; with many configurations per batch the edge count matters again. (This PyG version builds the radius graph densely, so its absolute times differ from the report's benchmark.)
""")

md("""
## 5. Training from scratch (a few minutes)
The training loop is short: energy and forces from `energy_and_forces(..., train=True)`, loss on per-atom energy and forces, Adam. We train the plain 3 Å model and 3 Å + three bonds apart for the same number of steps and compare validation force error. This is far shorter than the report's runs (800 epochs), so errors are much higher, but the gap shows up early.
""")
code("""
STEPS, BS, EVAL_EVERY = 1500 if dev == "cuda" else 400, 16, 100
e_scale = float(np.sqrt((F[tr] ** 2).mean()))
E_mean = E[tr].mean()
d3 = np.linalg.norm(R[tr[:200], :, None] - R[tr[:200], None], axis=-1)
norms = (float(((d3 < 3.0).sum(-1) - 1).mean()), 2 * len(pairs) / N)   # average neighbours per channel
va_sub = va[np.linspace(0, len(va) - 1, 100).astype(int)]

def val_mae(model):
    _, Fp = energy_and_forces(model, molecule_batch(z, R[va_sub]).to(dev))
    return np.abs(Fp.detach().cpu().numpy().reshape(-1, N, 3) - F[va_sub]).mean()

def train(extra_pairs):
    torch.manual_seed(0)
    model = ForceField(rc=3.0, rl=7.0, pairs=extra_pairs, e_scale=e_scale, norms=norms).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS, pct_start=0.05)
    Et = torch.tensor(E - E_mean, dtype=torch.float32, device=dev)
    Ft = torch.tensor(F, dtype=torch.float32, device=dev)
    curve, t0 = [], time.time()
    for step in range(1, STEPS + 1):
        b = np.random.choice(tr, BS, replace=False)
        Ep, Fp = energy_and_forces(model, molecule_batch(z, R[b]).to(dev), train=True)
        loss = (((Ep - Et[b]) / N) ** 2).mean() / e_scale ** 2 + ((Fp - Ft[b].reshape(-1, 3)) ** 2).mean() / e_scale ** 2
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % EVAL_EVERY == 0:
            curve.append((step, val_mae(model)))
    print(f"{'3 Å + three bonds apart' if extra_pairs is not None else 'cutoff 3 Å':26s} "
          f"val force MAE {curve[-1][1]:.2f} after {STEPS} steps ({time.time() - t0:.0f} s)")
    return model, np.array(curve)

m3, c3 = train(None)
mc, cc = train(torch.as_tensor(pairs))
""")
code("""
plt.figure(figsize=(6, 4))
plt.plot(*c3.T, "o-", color="grey", label="cutoff 3 Å")
plt.plot(*cc.T, "o-", color="crimson", label="3 Å + three bonds apart")
plt.xlabel("training step (batch of 16)"); plt.ylabel("val force MAE (kcal/mol/Å)")
plt.legend(); plt.grid(alpha=0.3); plt.show()
""")

md("""
## 6. A short MD run
Forces from the trained 3 Å + three-bonds-apart model drive a Langevin simulation at 300 K (0.5 fs steps). Because the extra-pair list is fixed, edges never switch on or off, so the energy stays smooth. We track the largest relative change of any covalent bond length; above 0.5 we call a bond broken. In the report's 300 K screen (10 ps, three starts per model), almost every model, cutoffs included, breaks a bond, some after only 0.1 ps, so treat these models as research models, not production force fields.
""")
code("""
model = load_checkpoint("runs/overnight2/atcg/chem14_s0", device="cpu")
for p in model.parameters(): p.requires_grad_(False)
MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}
KB, ACC, T, GAMMA, DT, PS = 0.0019872041, 418.4, 300.0, 1.0, 0.5e-3, 0.5     # kcal/mol/K, Å/ps² conv., K, 1/ps, ps
m = np.array([MASS[int(a)] for a in z])[:, None]
bi, bj = np.nonzero(np.triu(bonds, 1)); b0 = dmed[bi, bj]
rng = np.random.default_rng(0)

def forces(x):
    E, Fx = energy_and_forces(model, molecule_batch(z, x[None]))
    return float(E), Fx.numpy().astype(np.float64)

x = R[te[0]].astype(np.float64)
v = rng.normal(size=x.shape) * np.sqrt(KB * T / m * ACC); v -= (m * v).sum(0) / m.sum()
c1 = np.exp(-GAMMA * DT); c2 = np.sqrt((1 - c1 ** 2) * KB * T / m * ACC)
Ep, Fx = forces(x); log = []
t0 = time.time()
for s in range(int(PS / DT)):                                  # BAOAB Langevin integrator
    v += 0.5 * DT * ACC * Fx / m; x += 0.5 * DT * v
    v = c1 * v + c2 * rng.normal(size=v.shape); x += 0.5 * DT * v
    Ep, Fx = forces(x); v += 0.5 * DT * ACC * Fx / m
    if s % 10 == 0:
        temp = (m * v ** 2).sum() / ACC / (3 * N * KB)
        stretch = np.abs(np.linalg.norm(x[bi] - x[bj], axis=1) / b0 - 1).max()
        log.append((s * DT, temp, stretch))
log = np.array(log)
print(f"{PS} ps in {time.time() - t0:.0f} s; final temperature {log[-1, 1]:.0f} K; "
      f"largest bond stretch {log[:, 2].max():.2f} ({'broken' if log[:, 2].max() > 0.5 else 'all bonds intact'})")
""")
code("""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
a1.plot(log[:, 0], log[:, 1], color="crimson"); a1.axhline(T, color="grey", ls="--")
a1.set_xlabel("time (ps)"); a1.set_ylabel("temperature (K)")
a2.plot(log[:, 0], log[:, 2], color="crimson"); a2.axhline(0.5, color="grey", ls="--", label="broken")
a2.set_xlabel("time (ps)"); a2.set_ylabel("largest relative bond change"); a2.legend()
plt.tight_layout(); plt.show()
""")

md(f"""
## Where to go next
- Full training script, all edge rankings and the experiments in the report: [{REPO}]({REPO}) (`src/train.py`, `src/chem_pairs.py`, `REPORT.md`).
- `src/pyg_check.py` checks that this PyG model gives the same energies and forces as our training code on every checkpoint.
""")

nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for t, s in cells:
    c = {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True)}
    if t == "code":
        c.update(execution_count=None, outputs=[])
    nb["cells"].append(c)
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(len(cells), "cells")
