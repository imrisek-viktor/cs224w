"""AT-AT edge-selection sweep: 3 Å graph + K selected extra edges vs plain 3/4/5 Å cutoff graphs.

Edge lists come from src/edge_select.py (teacher runs/h1/cutoff_rc5, student runs/h1/cutoff_rc3).
All runs: 3 layers, 3000 train configs, same (random) split. Redone on the blocked split in
experiments/edges_blocked.py.
LR schedule: warmup-stable-decay (WSD) over 1200 epochs: constant 5e-4, then a linear decay to 1e-6 over
the last 200 epochs. Full training state is also kept at epochs 200/400/800 (stable_ep<N>.pt) so shorter
budgets can be "finished" later with their own short decay.
(History: the first 6 runs started on a 400-epoch cosine schedule and were stopped at epochs 57-236;
they resume here under WSD, so their LR jumps back to 5e-4 at the resume point.)
Phase 1 = seed 0, k = 2 and 4 (11 runs). Set ALL = True for seed 1 and k = 1 as well.

Runs on experiments/jobqueue.py: up to 3 jobs on the GPU (MPS) and 4 on the CPU, each job on whichever
device frees up first. Re-running skips finished runs and resumes unfinished ones (--resume).

usage: nohup caffeinate -i ./.venv/bin/python experiments/edges_atat.py > runs/edges_atat/queue.log 2>&1 &
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from jobqueue import ROOT, Job, run  # noqa: E402

OUT = ROOT / "runs/edges_atat"
EDGES = "data/edges/AT-AT"
EPOCHS = 1200
ALL = False
COMMON = ["--data", "data/md22_AT-AT.npz", "--ntrain", "3000", "--nval", "500", "--ntest", "5000",
          "--L", "3", "--lr", "5e-4", "--sched", "wsd", "--max_epochs", str(EPOCHS), "--decay_epochs", "200",
          "--lr_min", "1e-6", "--save_at", "200", "400", "800", "--hours", "40", "--resume"]

jobs = []
for seed in ([0, 1] if ALL else [0]):
    for rc in [3, 4, 5]:
        jobs.append(Job(f"s{seed}/cutoff_rc{rc}", COMMON + ["--mode", "cutoff", "--rc", str(rc), "--seed", str(seed)]))
    for k in ([2, 4, 1] if ALL else [2, 4]):
        for meth in ["gap", "nearest", "teacher", "random"]:
            jobs.append(Job(f"s{seed}/{meth}_k{k}",
                            COMMON + ["--mode", "pairs", "--rc", "3", "--rl", "7",
                                      "--pairs", f"{EDGES}/pairs_{meth}_k{k}.npy", "--seed", str(seed)]))

if __name__ == "__main__":
    run(jobs, OUT, caps={"mps": 3, "cpu": 4}, threads={"mps": "2", "cpu": "3"})
