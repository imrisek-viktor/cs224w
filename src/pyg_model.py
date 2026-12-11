"""PyTorch Geometric version of the force field in the report: a 3 Å graph plus a fixed extra-edge list.

Same model as src/train.py (modes "cutoff" and "pairs"), written with PyG building blocks, and it loads
the same checkpoints. src/pyg_check.py verifies it gives the same energies and forces.

  short channel  h_i += sum_{j: d_ij < rc}            phi(h_j, rbf(d_ij))  fc(d_ij; rc)   (every layer)
  extra channel       + sum_{(i,j) in list, d_ij < rl} phi~(h_j, rbf~(d_ij)) fc(d_ij; rl)  (layers >= 2)

The extra list is a fixed set of atom pairs, chosen once per molecule (e.g. all pairs three bonds
apart, or the top pairs by message size); it is the same for every configuration, so building the graph
per MD step costs one distance computation.

usage:
    model = load_checkpoint("runs/overnight/atcg/msg_k2_s0")
    data = Batch.from_data_list([Data(z=z, pos=pos) for pos in configs])
    E, F = energy_and_forces(model, data)
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter


# ---------------------------------------------------------------- distance features
class RBF(nn.Module):
    """Gaussian radial basis on [0, rmax]."""

    def __init__(self, rmax, n=50):
        super().__init__()
        self.register_buffer("mu", torch.linspace(0.0, rmax, n))
        self.gamma = 0.5 / (rmax / (n - 1)) ** 2

    def forward(self, d):
        return torch.exp(-self.gamma * (d[:, None] - self.mu) ** 2)


def cosine_cutoff(d, rc):
    """Smooth envelope: 1 at d = 0, 0 at d >= rc (keeps energy and forces continuous)."""
    return 0.5 * (torch.cos(math.pi * d / rc) + 1.0) * (d < rc)


# ---------------------------------------------------------------- graphs
def radius_graph(pos, r, batch):
    """Edges (j -> i) between atoms of the same molecule closer than r.
    Same as torch_geometric.nn.radius_graph (which needs pyg-lib / torch-cluster); dense distances are
    fine for molecules of ~100 atoms."""
    d = torch.cdist(pos, pos)
    same = batch[:, None] == batch[None, :]
    keep = same & (d < r)
    keep.fill_diagonal_(False)
    i, j = keep.nonzero(as_tuple=True)
    return torch.stack([j, i])  # row 0 = source j, row 1 = target i (PyG convention)


def extra_graph(pairs, data, rl):
    """The fixed extra-edge list, repeated for every molecule in the batch, both directions, d < rl.
    pairs: (K, 2) atom indices within one molecule."""
    off = data.ptr[:-1].repeat_interleave(len(pairs))                   # first atom of each molecule
    p = pairs.repeat(data.num_graphs, 1) + off[:, None]
    ei = torch.cat([p.T, p.T.flip(0)], dim=1)                            # i->j and j->i
    d = (data.pos[ei[0]] - data.pos[ei[1]]).norm(dim=-1)
    return ei[:, d < rl]


# ---------------------------------------------------------------- layers
class CFConv(MessagePassing):
    """SchNet continuous-filter convolution: m_ij = W h_j * filter(rbf(d_ij)) * envelope(d_ij), summed."""

    def __init__(self, F, nrbf):
        super().__init__(aggr="add")
        self.filt = nn.Sequential(nn.Linear(nrbf, F), nn.Softplus(), nn.Linear(F, F))
        self.lin_in = nn.Linear(F, F, bias=False)

    def forward(self, h, edge_index, rbf, env):
        return self.propagate(edge_index, x=self.lin_in(h), rbf=rbf, env=env)

    def message(self, x_j, rbf, env):
        return x_j * self.filt(rbf) * env[:, None]


class Interaction(nn.Module):
    """One update: short-channel messages, plus extra-channel messages with their own filter."""

    def __init__(self, F, nrbf, extra, global_node=False):
        super().__init__()
        self.short = CFConv(F, nrbf)
        self.long = CFConv(F, nrbf) if extra else None
        if extra:  # extra channel starts switched off: at init the model *is* the 3 Å model
            nn.init.zeros_(self.long.filt[-1].weight); nn.init.zeros_(self.long.filt[-1].bias)
        # optional global node (ablation): an MLP of the molecule's mean atom state, sent to every atom
        self.glob = nn.Sequential(nn.Linear(F, F), nn.Softplus(), nn.Linear(F, F)) if global_node else None
        if global_node:
            nn.init.zeros_(self.glob[-1].weight); nn.init.zeros_(self.glob[-1].bias)
        self.out = nn.Sequential(nn.Linear(F, F), nn.Softplus(), nn.Linear(F, F))

    def forward(self, h, short, extra, norms, batch=None):
        # each sum is divided by a fixed average neighbour count (like avg_num_neighbors in NequIP/MACE)
        agg = self.short(h, *short) / norms[0]
        if self.long is not None:
            agg = agg + self.long(h, *extra) / norms[1]
        if self.glob is not None:
            agg = agg + self.glob(scatter(h, batch, dim=0, reduce="mean"))[batch]
        return h + self.out(agg)


# ---------------------------------------------------------------- model
class ForceField(nn.Module):
    """Energy model; forces come from autograd (energy_and_forces).
    pairs=None gives the plain cutoff model; otherwise pairs is the (K, 2) extra-edge list."""

    def __init__(self, rc=3.0, rl=7.0, F=64, L=3, nrbf=50, pairs=None, e_scale=1.0, norms=(1.0, 1.0),
                 global_node=False):
        super().__init__()
        self.rc, self.rl, self.e_scale, self.norms = rc, rl, e_scale, norms
        self.emb = nn.Embedding(20, F)
        self.rbf = RBF(rc, nrbf)
        extra = pairs is not None
        if extra:
            self.register_buffer("pairs", torch.as_tensor(pairs, dtype=torch.long))
            self.lrbf = RBF(rl, nrbf)
        self.layers = nn.ModuleList([Interaction(F, nrbf, extra=extra and l > 0, global_node=global_node and l > 0)
                                     for l in range(L)])
        self.readout = nn.Sequential(nn.Linear(F, F // 2), nn.Softplus(), nn.Linear(F // 2, 1))

    def forward(self, data):
        pos, batch = data.pos, data.batch
        # short channel: every pair within rc
        ei = radius_graph(pos, self.rc, batch)
        d = (pos[ei[0]] - pos[ei[1]]).norm(dim=-1)
        short = (ei, self.rbf(d), cosine_cutoff(d, self.rc))
        # extra channel: the fixed list
        extra = None
        if hasattr(self, "pairs"):
            el = extra_graph(self.pairs, data, self.rl)
            dl = (pos[el[0]] - pos[el[1]]).norm(dim=-1)
            extra = (el, self.lrbf(dl), cosine_cutoff(dl, self.rl))
        h = self.emb(data.z)
        for layer in self.layers:
            h = layer(h, short, extra, self.norms, batch)
        e_atom = self.readout(h).squeeze(-1)
        return scatter(e_atom, batch, dim=0, dim_size=data.num_graphs, reduce="sum") * self.e_scale


def energy_and_forces(model, data, train=False):
    """E per molecule and F = -dE/dpos per atom (what one MD step needs).
    train=True keeps the graph so a loss on F can be backpropagated to the weights."""
    pos = data.pos.detach().requires_grad_(True)
    data = data.clone(); data.pos = pos
    E = model(data)
    F = -torch.autograd.grad(E.sum(), pos, create_graph=train)[0]
    return (E, F) if train else (E.detach(), F)


# ---------------------------------------------------------------- loading src/train.py runs
def load_checkpoint(run, device="cpu"):
    """Build a ForceField from a run directory of src/train.py (args.json, test.json, best.pt)."""
    run = Path(run)
    A = json.load(open(run / "args.json")); T = json.load(open(run / "test.json"))
    D = np.load(A["data"]); tr = np.load(A["split"])["tr"]
    e_scale = float(np.sqrt((D["F"][tr] ** 2).mean()))  # train.py's energy scale (not in the checkpoint)
    sd = torch.load(run / "best.pt", map_location=device)
    pairs = None
    if A["mode"] == "pairs":
        pm = sd.pop("pairmask")  # train.py stores the list as an N x N mask
        pairs = torch.triu(pm, 1).nonzero()
        sd["pairs"] = pairs
    model = ForceField(A["rc"], A["rl"], A["F"], A["L"], pairs=pairs, e_scale=e_scale,
                       norms=tuple(T["norms"]), global_node=A.get("global_node", False)).to(device)
    model.load_state_dict(sd)
    return model.eval()


def molecule_batch(z, configs):
    """Batch of configurations of one molecule: z (N,), configs (B, N, 3)."""
    z = torch.as_tensor(z, dtype=torch.long)
    return Batch.from_data_list([Data(z=z, pos=torch.as_tensor(x, dtype=torch.float32)) for x in configs])
