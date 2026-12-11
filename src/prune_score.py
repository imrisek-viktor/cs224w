"""Score every extra edge of a trained all-pairs model (3 Å + every candidate pair in the extra channel).

Each candidate pair p gets a multiplier w_p (= 1 in the trained model) on its extra-channel messages.
  msg    mean size of the pair's messages, ||phi~(h_j, rbf(d)) f~(d)|| / norm, summed over both directions and layers >= 2
  taylor first-order estimate of how much the training force loss rises if the pair is removed,
         -dL/dw_p at w = 1 (L = mean squared force error); positive = the model relies on it
Averaged over `nconf` training configurations. Writes <edges>/prune_scores.npz and pairs_<score>_k<b>.npy.

usage: ./.venv/bin/python src/prune_score.py runs/edges_blocked/atcg --budgets 2 4
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train import Model, cosine_cutoff, make_pairs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("sweep")
ap.add_argument("--budgets", type=float, nargs="+", default=[2, 4])
ap.add_argument("--nconf", type=int, default=200)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)

run = Path(a.sweep) / "all"
A = json.load(open(run / "args.json")); Tj = json.load(open(run / "test.json"))
if A.get("pairs") and not Path(A["pairs"]).exists():  # args.json may hold another machine's absolute path
    A["pairs"] = "runs" + A["pairs"].split("/runs", 1)[1]
D = np.load(A["data"]); tr = np.load(A["split"])["tr"]
P = np.load(A["pairs"]); n = len(D["z"]); npair = len(P)
pm = np.zeros((n, n), bool); pm[P[:, 0], P[:, 1]] = pm[P[:, 1], P[:, 0]] = True
pid = -np.ones((n, n), int); pid[P[:, 0], P[:, 1]] = pid[P[:, 1], P[:, 0]] = np.arange(npair)
m = Model("pairs", A["rc"], A["rl"], A["F"], A["L"], e_scale=1.0, pairs=pm)
m.load_state_dict(torch.load(run / "best.pt", map_location="cpu")); m.eval()
m.norms = tuple(Tj["norms"])
for q in m.parameters():
    q.requires_grad_(False)
pid_t = torch.as_tensor(pid)
z = torch.tensor(D["z"])
# e_scale is not in the state dict: recover it the way train.py does
e_scale = float(np.sqrt((D["F"][tr] ** 2).mean()))


def forward(pos, src, dst, batch, B, w):
    """Model.forward for pairs mode, with per-pair multipliers w and per-edge message sizes."""
    d = (pos[src] - pos[dst]).norm(dim=-1)
    s = d < m.rc
    se = (src[s], dst[s], m.rbf(d[s]), cosine_cutoff(d[s], m.rc))
    l = m.pairmask[src % n, dst % n] & (d < m.rl)
    ls, ld, ldist = src[l], dst[l], d[l]
    p = pid_t[ls % n, ld % n]
    lrbf, lw = m.lrbf(ldist), cosine_cutoff(ldist, m.rl) * w[p]
    h = m.emb(z.repeat(B))
    msize = torch.zeros(npair)
    for k, layer in enumerate(m.layers):
        ss, sd, rbf, wgt = se
        agg = torch.zeros_like(h).index_add_(0, sd, layer.short.message(h, ss, rbf) * wgt[:, None]) / m.norms[0]
        if k > 0:
            msg = layer.long.message(h, ls, lrbf) * lw[:, None] / m.norms[1]
            msize += torch.zeros(npair).index_add_(0, p, msg.detach().norm(dim=-1))
            agg = agg + torch.zeros_like(h).index_add_(0, ld, msg)
        h = h + layer.out(agg)
    E = torch.zeros(B).index_add_(0, batch, m.readout(h).squeeze(-1)) * e_scale
    return E, msize


idx = tr[np.linspace(0, len(tr) - 1, a.nconf).astype(int)]
msg_s, tay_s = np.zeros(npair), np.zeros(npair)
for b in range(0, len(idx), a.bs):
    ib = idx[b:b + a.bs]; B = len(ib)
    src, dst, batch = make_pairs(n, B, "cpu")
    pos = torch.tensor(D["R"][ib], dtype=torch.float32).reshape(-1, 3).requires_grad_(True)
    w = torch.ones(npair, requires_grad=True)
    E, msize = forward(pos, src, dst, batch, B, w)
    if b == 0:  # same energies as the trained model's own forward pass
        E_ref = m(z.repeat(B), pos, src, dst, batch, B)[0] * e_scale
        assert torch.allclose(E, E_ref, atol=1e-3 * E_ref.abs().max().item() + 1e-3), (E, E_ref)
    F = -torch.autograd.grad(E.sum(), pos, create_graph=True)[0]
    L = ((F - torch.tensor(D["F"][ib], dtype=torch.float32).reshape(-1, 3)) ** 2).mean()
    g = torch.autograd.grad(L, w)[0]
    msg_s += msize.numpy()  # summed over the batch's configurations
    tay_s += -g.numpy() * B
    print(f"{b + B}/{len(idx)}", flush=True, end="\r")
msg_s /= len(idx)
tay_s /= len(idx)

E_ = Path(A["pairs"]).parent
inf = np.load(E_ / "influence.npz")
iu = np.triu_indices(n, 1)
cand = np.nonzero(inf["pool"])[0]
assert np.array_equal(np.stack([iu[0][cand], iu[1][cand]], 1), P), "pairs_all order differs from the pool"
np.savez(E_ / "prune_scores.npz", msg=msg_s, taylor=tay_s)
print(f"\nwrote {E_ / 'prune_scores.npz'}; taylor > 0 for {np.mean(tay_s > 0):.0%} of pairs")
for name, s in (("msg", msg_s), ("taylor", tay_s)):
    o = np.argsort(-s, kind="stable")
    for k in a.budgets:
        K = int(round(k * n / 2))
        np.save(E_ / f"pairs_{name}_k{k:g}.npy", P[o[:K]])
print("saved pairs_msg_k*, pairs_taylor_k*")
