"""Influence of one cutoff model on nconf training configs (same spacing as edge_select) -> npy.
usage: ./.venv/bin/python runs/sel_checks/infl.py <run dir> <out.npy> <nconf>"""
import sys, json, numpy as np, torch
sys.path.insert(0, "src")
import edge_select as ES
run, out, nconf = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(2)
a = json.load(open(f"{run}/args.json")); D = np.load(a["data"]); tr = np.load(a["split"])["tr"]
conf = D["R"][tr[np.linspace(0, len(tr) - 1, nconf).astype(int)]]
np.save(out, ES.influence(ES.load_model(run, D, tr), torch.tensor(D["z"]), conf))
