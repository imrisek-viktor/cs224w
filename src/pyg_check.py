"""Check that the PyG model (src/pyg_model.py) reproduces src/train.py on trained checkpoints.

For each run: same energies and forces on 8 test configurations, plus the PyG model's force MAE on
200 test frames.

usage: ./.venv/bin/python src/pyg_check.py runs/overnight/atcg/msg_k2_s0 runs/edges_blocked/atcg/cutoff_rc4
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from pyg_model import energy_and_forces, load_checkpoint, molecule_batch  # noqa: E402
from train import Model, run_batch  # noqa: E402

torch.set_num_threads(4)
for run in map(Path, sys.argv[1:]):
    A = json.load(open(run / "args.json")); T = json.load(open(run / "test.json"))
    if A.get("pairs") and not Path(A["pairs"]).exists():  # args.json may hold another machine's absolute path
        A["pairs"] = "runs" + A["pairs"].split("/runs", 1)[1]
    D = np.load(A["data"]); S = np.load(A["split"])
    z, R, Fref = D["z"], D["R"], D["F"]
    idx = S["te"][np.linspace(0, len(S["te"]) - 1, 200).astype(int)]

    pyg = load_checkpoint(run)
    pm = np.load(A["pairs"]) if A["mode"] == "pairs" else None
    if pm is not None:
        mask = np.zeros((len(z), len(z)), bool); mask[pm[:, 0], pm[:, 1]] = mask[pm[:, 1], pm[:, 0]] = True
        pm = mask
    ref = Model(A["mode"], A["rc"], A["rl"], A["F"], A["L"], e_scale=pyg.e_scale, pairs=pm,
                global_node=A.get("global_node", False))
    ref.load_state_dict(torch.load(run / "best.pt", map_location="cpu")); ref.eval()
    ref.norms = tuple(T["norms"])

    # identical outputs on a batch of 8 configurations
    b = idx[:8]
    E1, F1 = energy_and_forces(pyg, molecule_batch(z, R[b]))
    E0, F0, _, _ = run_batch(ref, torch.tensor(z), torch.tensor(R, dtype=torch.float32), b, "cpu", {}, False)
    dE = (E1 - E0.detach()).abs().max().item()
    dF = (F1.reshape(F0.shape) - F0).abs().max().item()
    # test force MAE from the PyG model alone
    err = []
    for k in range(0, len(idx), 20):
        _, F = energy_and_forces(pyg, molecule_batch(z, R[idx[k:k + 20]]))
        err.append((F.reshape(-1, len(z), 3).numpy() - Fref[idx[k:k + 20]]).__abs__().mean())
    print(f"{str(run):40s} max|dE| {dE:.2e}  max|dF| {dF:.2e}  "
          f"PyG force MAE (200 test frames) {np.mean(err):.3f}  vs train.py full test {T['f_mae']:.3f}")
    assert dE < 1e-3 and dF < 1e-3, "PyG model differs from train.py"
print("PyG model matches train.py")
