"""Edge-budget sweep on the blocked split (src/make_split.py), both molecules, as one dependency-aware queue.

Why: the earlier sweeps (runs/edges_atat, runs/edges_atcg) used a random frame split that leaks between
train and test, and their edge lists came from teachers trained on that split. Here everything is redone
on the blocked split, including the teachers:
  1. plain cutoff models (these also serve as teacher / student),
  2. edge selection from the new teacher, as soon as it has finished (src/edge_select.py --split),
  3. 3 Å + selected edges, plus the "all" control (every candidate pair in the extra-edge channel).

AT-AT:       cutoff 3/4/5 Å, 1200 epochs WSD (decay 200); teacher rc5, student rc3, pool 3-5 Å;
             k = 4 for gap / teacher / nearest / random, plus all.
AT-AT-CG-CG: cutoff 3/4/5/6 Å, 800 epochs WSD (decay 150); teacher rc6, no student, pool 3-6 Å;
             teacher / nearest at k = 4, 8; random at k = 4; plus all.

Runs on experiments/jobqueue.py; edge selection is a queue hook. Each job has a fixed device (3 slots each on
MPS and CPU). Re-running skips finished jobs and does not duplicate jobs already running.

usage: nohup caffeinate -i ./.venv/bin/python experiments/edges_blocked.py >> runs/edges_blocked/queue.log 2>&1 &
"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from jobqueue import ROOT, Job, run  # noqa: E402

OUT = ROOT / "runs/edges_blocked"

MOL = {
    "atat": dict(data="data/md22_AT-AT.npz", split="data/md22_AT-AT_split.npz", epochs=1200, decay=200,
                 save=["200", "400", "800"], teacher="cutoff_rc5", student="cutoff_rc3", pool=["3", "5"],
                 budgets=["4"]),
    "atcg": dict(data="data/md22_AT-AT-CG-CG.npz", split="data/md22_AT-AT-CG-CG_split.npz", epochs=800, decay=150,
                 save=["200", "400"], teacher="cutoff_rc6", student=None, pool=["3", "6"], budgets=["4", "8"]),
}


def common(m):
    c = MOL[m]
    return ["--data", c["data"], "--split", c["split"], "--L", "3", "--lr", "5e-4", "--sched", "wsd",
            "--max_epochs", str(c["epochs"]), "--decay_epochs", str(c["decay"]), "--lr_min", "1e-6",
            "--save_at", *c["save"], "--hours", "40", "--resume", "--seed", "0"]


def edges(m):
    return OUT / m / "edges"


def cutoff(m, rc, dev):
    return Job(f"{m}/cutoff_rc{rc}", common(m) + ["--mode", "cutoff", "--rc", str(rc)], dev)


def pairs(m, meth, k, dev):
    """3 Å graph + the selected extra edges; meth "all" = every candidate pair."""
    f = edges(m) / (f"pairs_{meth}_k{k}.npy" if meth != "all" else "pairs_all.npy")
    name = f"{m}/{meth}_k{k}" if meth != "all" else f"{m}/all"
    return Job(name, common(m) + ["--mode", "pairs", "--rc", "3", "--rl", "7", "--pairs", str(f)], dev, needs=f)


jobs = [  # teachers / students first; priority order within each device
    cutoff("atcg", 6, "mps"), cutoff("atat", 5, "mps"), cutoff("atat", 3, "mps"),
    cutoff("atcg", 5, "mps"), cutoff("atcg", 4, "mps"),
    pairs("atcg", "teacher", 4, "mps"), pairs("atcg", "all", 0, "mps"), pairs("atcg", "nearest", 4, "mps"),
    pairs("atcg", "random", 4, "mps"), pairs("atcg", "teacher", 8, "mps"),
    pairs("atat", "teacher", 4, "mps"), pairs("atat", "nearest", 4, "mps"),
    cutoff("atcg", 3, "cpu"), cutoff("atat", 4, "cpu"),
    pairs("atat", "gap", 4, "cpu"), pairs("atat", "random", 4, "cpu"), pairs("atat", "all", 0, "cpu"),
    pairs("atcg", "nearest", 8, "cpu"),
]


def done(name):
    return (OUT / name / "test.json").exists()


selecting = {}  # molecule -> Popen of edge_select


def maybe_select(m):
    """Start edge selection for molecule m once its teacher (and student) have finished."""
    c = MOL[m]
    if (edges(m) / "pairs_all.npy").exists() or m in selecting:
        return
    if not done(f"{m}/{c['teacher']}") or (c["student"] and not done(f"{m}/{c['student']}")):
        return
    cmd = [sys.executable, "src/edge_select.py", "--data", c["data"], "--split", c["split"],
           "--teacher", str(OUT / m / c["teacher"]), "--pool", *c["pool"], "--budgets", *c["budgets"],
           "--nconf", "100", "--threads", "4", "--out", str(edges(m))]
    if c["student"]:
        cmd += ["--student", str(OUT / m / c["student"])]
    edges(m).mkdir(parents=True, exist_ok=True)
    selecting[m] = subprocess.Popen(cmd, stdout=open(OUT / m / "edge_select.log", "a"), stderr=subprocess.STDOUT, cwd=ROOT)
    print(time.strftime("%H:%M"), "edge selection started for", m, flush=True)


def select_edges(pending):
    """Queue hook: reap finished edge selections (on failure drop the jobs that need its edges), start new ones."""
    for m, p in list(selecting.items()):
        if p.poll() is not None:
            print(time.strftime("%H:%M"), "edge selection finished for", m, "exit", p.returncode, flush=True)
            del selecting[m]
            if p.returncode != 0:
                print("edge selection failed; see", OUT / m / "edge_select.log", flush=True)
                pending[:] = [j for j in pending if not (j.needs and str(j.needs).startswith(str(edges(m))))]
    for m in MOL:
        maybe_select(m)
    return len(selecting)


if __name__ == "__main__":
    run(jobs, OUT, caps={"mps": 3, "cpu": 3}, threads={"mps": "2", "cpu": "4"}, hook=select_edges)
