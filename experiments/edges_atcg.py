"""AT-AT-CG-CG (118 atoms) edge-budget sweep: 3 Å graph + k selected extra edges vs plain 3/4/5/6 Å cutoffs.

Edge lists come from src/edge_select.py with teacher runs/atcg1/cutoff_rc6 (no student: on AT-AT the
influence gap lost to raw teacher influence and nearest, so only teacher / nearest / random here),
candidate pool = pairs with median distance 3-6 Å.
All runs: 3 layers, 2000 train configs (same random split as atcg1), WSD schedule over 800 epochs
(constant 5e-4, linear decay to 1e-6 over the last 150), stable checkpoints at 200 and 400.
Redone on the blocked split in experiments/edges_blocked.py.

Runs on experiments/jobqueue.py. Each job has a fixed device: expensive graphs on MPS (3 at a time), cheap
ones on the CPU (2 at a time). Re-running skips finished runs and resumes unfinished ones.

usage: nohup caffeinate -i ./.venv/bin/python experiments/edges_atcg.py >> runs/edges_atcg/queue.log 2>&1 &
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from jobqueue import ROOT, Job, run  # noqa: E402

OUT = ROOT / "runs/edges_atcg"
EDGES = "data/edges/AT-AT-CG-CG"
EPOCHS, DECAY = 800, 150
COMMON = ["--data", "data/md22_AT-AT-CG-CG.npz", "--ntrain", "2000", "--nval", "500", "--ntest", "2000",
          "--L", "3", "--lr", "5e-4", "--sched", "wsd", "--max_epochs", str(EPOCHS), "--decay_epochs", str(DECAY),
          "--lr_min", "1e-6", "--save_at", "200", "400", "--hours", "40", "--resume", "--seed", "0"]


def cutoff(rc, dev):
    return Job(f"s0/cutoff_rc{rc}", COMMON + ["--mode", "cutoff", "--rc", str(rc)], dev)


def pairs(meth, k, dev):
    return Job(f"s0/{meth}_k{k}", COMMON + ["--mode", "pairs", "--rc", "3", "--rl", "7",
                                            "--pairs", f"{EDGES}/pairs_{meth}_k{k}.npy"], dev)


jobs = [  # most expensive first within each device
    cutoff(6, "mps"), cutoff(5, "mps"), pairs("teacher", 4, "mps"), cutoff(4, "mps"),
    pairs("teacher", 8, "mps"), pairs("nearest", 8, "mps"), pairs("random", 4, "mps"),
    cutoff(3, "cpu"), pairs("nearest", 4, "cpu"),
]

if __name__ == "__main__":
    run(jobs, OUT, caps={"mps": 3, "cpu": 2}, threads={"mps": "2", "cpu": "5"})
