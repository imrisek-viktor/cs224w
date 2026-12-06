"""Tests for the PyG model (src/pyg_model.py). Equivalence with train.py is in src/pyg_check.py.

usage: ./.venv/bin/python src/test_pyg.py [name ...]   (no names = run all)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from pyg_model import (ForceField, energy_and_forces, extra_graph, load_checkpoint,  # noqa: E402
                       molecule_batch, radius_graph)

torch.set_num_threads(4)
RUN = "runs/overnight/atat/msg_k2_s0"          # 3 Å + message-size k=2, AT-AT
RUN_CG = "runs/overnight/atcg/msg_k4_s0"       # 3 Å + message-size k=4, AT-AT-CG-CG
A = json.load(open(Path(RUN) / "args.json"))
D = np.load(A["data"]); TE = np.load(A["split"])["te"]
Z, R = D["z"], D["R"]
MODEL = load_checkpoint(RUN)


def rand_rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))  # proper rotation


def test_radius_graph():
    """Same edges as brute force; no self-loops; no edges between molecules of a batch."""
    data = molecule_batch(Z, R[TE[:3]])
    ei = radius_graph(data.pos, 3.0, data.batch)
    got = set(map(tuple, ei.T.tolist()))
    n, want = len(Z), set()
    for b, x in enumerate(R[TE[:3]]):
        d = np.linalg.norm(x[:, None] - x[None], axis=-1)
        want |= {(j + b * n, i + b * n) for i, j in zip(*np.nonzero((d < 3.0) & ~np.eye(n, dtype=bool)))}
    assert got == want, (len(got), len(want))
    assert (ei[0] != ei[1]).all() and (data.batch[ei[0]] == data.batch[ei[1]]).all()


def test_extra_graph():
    """Every listed pair, both directions, in every molecule, only when d < rl; nothing else."""
    data = molecule_batch(Z, R[TE[:3]])
    ei = extra_graph(MODEL.pairs, data, MODEL.rl)
    n, P = len(Z), MODEL.pairs.numpy()
    want = set()
    for b, x in enumerate(R[TE[:3]]):
        for i, j in P:
            if np.linalg.norm(x[i] - x[j]) < MODEL.rl:
                want |= {(i + b * n, j + b * n), (j + b * n, i + b * n)}
    assert set(map(tuple, ei.T.tolist())) == want and ei.shape[1] == len(want)


def test_batch_independence():
    """A configuration gets the same E and F alone or inside a batch."""
    idx = TE[[0, 700, 1400, 2100]]
    Eb, Fb = energy_and_forces(MODEL, molecule_batch(Z, R[idx]))
    Fb = Fb.reshape(len(idx), -1, 3)
    for k, t in enumerate(idx):
        E1, F1 = energy_and_forces(MODEL, molecule_batch(Z, R[[t]]))
        assert abs(E1.item() - Eb[k].item()) < 1e-3 and (F1 - Fb[k]).abs().max() < 1e-4


def test_rotation_translation():
    """E is invariant and F rotates with the molecule."""
    x = R[TE[123]]
    E0, F0 = energy_and_forces(MODEL, molecule_batch(Z, [x]))
    for s in range(3):
        Q = rand_rotation(s)
        E1, F1 = energy_and_forces(MODEL, molecule_batch(Z, [x @ Q.T + np.array([5.0, -3.0, 1.0])]))
        assert abs((E1 - E0).item()) < 1e-3, (E1, E0)
        # float32 rounding: forces reach ~90 kcal/mol/Å here, so allow 1e-4 of that
        assert (F1 - F0 @ torch.tensor(Q.T, dtype=torch.float32)).abs().max() < 1e-4 * F0.abs().max()


def test_permutation():
    """Relabelling the atoms (and the extra-edge list with them) changes nothing."""
    x = R[TE[456]]; n = len(Z)
    perm = np.random.default_rng(0).permutation(n); inv = np.argsort(perm)  # new atom k = old atom perm[k]
    m2 = load_checkpoint(RUN)
    m2.pairs = torch.as_tensor(inv[MODEL.pairs.numpy()])
    E0, F0 = energy_and_forces(MODEL, molecule_batch(Z, [x]))
    E1, F1 = energy_and_forces(m2, molecule_batch(Z[perm], [x[perm]]))
    assert abs((E1 - E0).item()) < 1e-3 and (F1 - F0[perm]).abs().max() < 1e-4


def test_forces_finite_difference():
    """F = -dE/dx: autograd forces match central differences (in float64)."""
    m = load_checkpoint(RUN).double()
    x = torch.tensor(R[TE[789]], dtype=torch.float64)
    data = molecule_batch(Z, [x.numpy()]); data.pos = data.pos.double()
    _, F = energy_and_forces(m, data)
    h = 1e-4
    for atom, ax in [(0, 0), (7, 1), (30, 2), (59, 0)]:
        e = []
        for sgn in (1, -1):
            dd = data.clone(); dd.pos = x.clone(); dd.pos[atom, ax] += sgn * h
            e.append(m(dd).item())
        fd = -(e[0] - e[1]) / (2 * h)
        assert abs(fd - F[atom, ax].item()) < 1e-5 * max(1.0, abs(fd)), (atom, ax, fd, F[atom, ax].item())


def test_energy_smooth_across_cutoffs():
    """No jumps when a pair crosses rc or rl: E changes continuously along a pulled-apart path."""
    x = R[TE[10]].copy()
    # move atom 0 away from the rest in small steps; the energy curve must have no jump
    dirn = x[0] - x.mean(0); dirn /= np.linalg.norm(dirn)
    path = [x.copy() for _ in range(400)]
    for k, p in enumerate(path):
        p[0] += dirn * k * 0.01
    E, _ = energy_and_forces(MODEL, molecule_batch(Z, path))
    dE = E.diff().abs()
    assert dE.max() < 20 * dE.median() + 0.05, dE.max()


def test_zero_init():
    """A freshly built 3 Å + extra-edge model equals the plain 3 Å model (extra channel starts at zero)."""
    torch.manual_seed(0)
    plain = ForceField(rc=3.0, F=32, L=3)
    extra = ForceField(rc=3.0, rl=7.0, F=32, L=3, pairs=MODEL.pairs)
    missing = extra.load_state_dict(plain.state_dict(), strict=False).missing_keys
    assert all(".long." in k or k in ("pairs", "lrbf.mu") for k in missing), missing
    data = molecule_batch(Z, R[TE[:2]])
    assert torch.allclose(plain(data), extra(data))


def test_global_node_zero_init():
    """The global node also starts switched off: a fresh model equals the same model without it."""
    torch.manual_seed(0)
    base = ForceField(rc=3.0, rl=7.0, F=32, L=3, pairs=MODEL.pairs)
    glob = ForceField(rc=3.0, rl=7.0, F=32, L=3, pairs=MODEL.pairs, global_node=True)
    missing = glob.load_state_dict(base.state_dict(), strict=False).missing_keys
    assert missing and all(".glob." in k for k in missing), missing
    data = molecule_batch(Z, R[TE[:2]])
    assert torch.allclose(base(data), glob(data))


def test_training():
    """Force-matching training works: every weight gets a gradient and the loss drops."""
    torch.manual_seed(0)
    tr = np.load(A["split"])["tr"][:64]
    e_scale = float(np.sqrt((D["F"][tr] ** 2).mean()))
    m = ForceField(rc=3.0, rl=7.0, F=32, L=3, pairs=MODEL.pairs, e_scale=e_scale, norms=MODEL.norms)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    Fref = torch.tensor(D["F"][tr], dtype=torch.float32).reshape(-1, 3)
    data = molecule_batch(Z, R[tr])
    losses = []
    for step in range(150):
        _, F = energy_and_forces(m, data, train=True)
        loss = ((F - Fref) ** 2).mean()
        opt.zero_grad(); loss.backward()
        if step == 1:  # after one update the zero-initialised extra filters are no longer zero
            # the last readout bias is a constant energy offset: forces don't depend on it
            dead = [k for k, p in m.named_parameters()
                    if k != "readout.2.bias" and (p.grad is None or p.grad.abs().sum() == 0)]
            assert not dead, dead
        opt.step(); losses.append(loss.item())
    print(f"    force MSE {losses[0]:.1f} -> {losses[-1]:.1f}")
    assert losses[-1] < 0.5 * losses[0]


def test_md_nve():
    """Velocity Verlet with the PyG model conserves total energy over 0.1 ps (AT-AT-CG-CG, k=4)."""
    m = load_checkpoint(RUN_CG)
    Dc = np.load(json.load(open(Path(RUN_CG) / "args.json"))["data"])
    te = np.load(json.load(open(Path(RUN_CG) / "args.json"))["split"])["te"]
    z = Dc["z"]; mass = np.array([{1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}[int(t)] for t in z])[:, None]
    KB, ACC, dt = 0.0019872041, 418.4, 0.5e-3
    x = Dc["R"][te[0]].astype(np.float64)
    v = np.random.default_rng(0).normal(size=x.shape) * np.sqrt(KB * 300 / mass * ACC)

    def ef(x):
        E, F = energy_and_forces(m, molecule_batch(z, [x]))
        return E.item(), F.numpy().astype(np.float64)
    E, F = ef(x); etot = []
    for _ in range(200):
        v += 0.5 * dt * ACC * F / mass; x += dt * v
        E, F = ef(x); v += 0.5 * dt * ACC * F / mass
        etot.append(E + 0.5 * (mass * v ** 2).sum() / ACC)
    ek = 0.5 * (mass * v ** 2).sum() / ACC
    print(f"    total energy spread {np.ptp(etot):.3f} kcal/mol (kinetic {ek:.1f})")
    assert np.ptp(etot) < 0.02 * ek


def test_mps():
    """Same forces on the Apple GPU as on the CPU."""
    if not torch.backends.mps.is_available():
        print("    (no MPS, skipped)"); return
    data = molecule_batch(Z, R[TE[:4]])
    _, F0 = energy_and_forces(MODEL, data)
    _, F1 = energy_and_forces(load_checkpoint(RUN, "mps"), data.to("mps"))
    assert (F1.cpu() - F0).abs().max() < 1e-3


if __name__ == "__main__":
    names = sys.argv[1:] or [k for k in list(globals()) if k.startswith("test_")]
    failed = []
    for k in names:
        t0 = time.time()
        try:
            globals()[k](); print(f"PASS {k} ({time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            failed.append(k); print(f"FAIL {k}: {type(e).__name__}: {e}")
    print(f"{len(names) - len(failed)}/{len(names)} passed")
    sys.exit(1 if failed else 0)
