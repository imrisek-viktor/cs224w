"""Regression check: run every entry point on tiny inputs and compare against a recorded baseline.

Use it around refactors: record a baseline before, check after. Nothing in the repo is modified: the
repo (minus .git and .venv) is copied to a temporary workspace and every script runs there.

  ./.venv/bin/python tests/regression.py record /tmp/baseline.json
  ./.venv/bin/python tests/regression.py check  /tmp/baseline.json      # exit 1 on any difference
  ./.venv/bin/python tests/regression.py check  /tmp/baseline.json -k train   # only checks matching "train" (comma-separate several)
  add --keep to leave the temporary workspace in place for inspection

Training runs are tiny (a few epochs on 16-32 configurations, CPU, fixed threads), so their metrics are
bit-reproducible on one machine; numbers are compared with a relative tolerance of 1e-6. Wall-clock
fields are ignored. Baselines are machine-specific: record and check on the same computer.
Job-queue scripts run in a dry mode: subprocess launches are recorded instead of executed.
"""
import csv
import json
import shutil
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")

# where each entry point lives (update together with any file move)
P = dict(
    train="src/train.py", transfer="src/transfer.py", edge_select="src/edge_select.py",
    prep="src/prep_md22.py", fragments="src/fragments.py", make_split="src/make_split.py",
    blocked_split="src/blocked_split.py", summarize="analysis/summarize.py",
    summarize_transfer="analysis/summarize_transfer.py", plot_atat="analysis/plot_atat_curves.py",
    plot_edges="analysis/plot_edges.py", plot_cost="analysis/plot_cost.py", split_check="analysis/split_check.py",
    zeroshot="analysis/zeroshot.py", influence="analysis/influence_explore.py",
    q_atat="experiments/edges_atat.py", q_atcg="experiments/edges_atcg.py", q_blocked="experiments/edges_blocked.py",
    q_transfer="experiments/transfer_sweep.py", notebook="colab/make_notebook.py",
)
TIME_KEYS = {"time_h", "epoch_s", "time_s"}
TINY = ["--ntrain", "32", "--nval", "16", "--ntest", "16", "--device", "cpu", "--threads", "1",
        "--bs", "8", "--hours", "10"]


def sh(ws, *cmd, ok=True):
    r = subprocess.run([str(c) for c in cmd], cwd=ws, capture_output=True, text=True)
    if ok and r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def read_csv(path):
    rows = list(csv.DictReader(open(path)))
    return [{k: v for k, v in r.items() if k not in TIME_KEYS} for r in rows]


def read_json(path):
    d = json.load(open(path))
    return {k: v for k, v in d.items() if k not in TIME_KEYS}


def arrays(path):
    if str(path).endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        return {k: z[k].tolist() for k in sorted(z.files) if k != "args"}
    return np.load(path).tolist()


def numbers_in(text):
    """Output text with wall-clock numbers removed (lines mentioning seconds/hours are dropped)."""
    keep = [l for l in text.splitlines() if not re.search(r"\b\d+(\.\d+)?\s*s\b|\bs,|time|hours|wrote|plot:", l)]
    return "\n".join(keep)


# ---------------------------------------------------------------- checks
def check_train(ws):
    out = {}
    runs = {
        "cutoff_plateau": ["--mode", "cutoff", "--rc", "5", "--max_epochs", "3"],
        "dense_cosine": ["--mode", "dense", "--rc", "5", "--rl", "20", "--sched", "cosine", "--max_epochs", "3"],
        "gated_wsd": ["--mode", "gated", "--rc", "5", "--rl", "20", "--lam", "0.1", "--lam_ramp_epochs", "2",
                      "--sched", "wsd", "--decay_epochs", "2", "--max_epochs", "3", "--save_at", "2"],
        "pairs_wsd": ["--mode", "pairs", "--rc", "3", "--rl", "7", "--pairs", "data/edges/AT-AT/pairs_teacher_k2.npy",
                      "--sched", "wsd", "--decay_epochs", "2", "--max_epochs", "3"],
    }
    for name, extra in runs.items():
        o = f"t/{name}"
        sh(ws, PY, P["train"], *TINY, *extra, "--out", o)
        out[name] = {"log": read_csv(ws / o / "log.csv"), "test": read_json(ws / o / "test.json")}
        if name == "gated_wsd":
            out[name]["save_at"] = (ws / o / "stable_ep2.pt").exists()
    # resume: 2 epochs, then continue to 4 under the same cosine schedule
    o = "t/resume"
    sh(ws, PY, P["train"], *TINY, "--sched", "cosine", "--max_epochs", "2", "--out", o)
    sh(ws, PY, P["train"], *TINY, "--sched", "cosine", "--max_epochs", "4", "--resume", "--out", o)
    out["resume"] = {"log": read_csv(ws / o / "log.csv"), "test": read_json(ws / o / "test.json")}
    # blocked split from a split file (full training set, so a single epoch)
    o = "t/blocked"
    sh(ws, PY, P["train"], "--data", "data/md22_AT-AT.npz", "--split", "data/md22_AT-AT_split.npz", "--rc", "3",
       "--max_epochs", "1", "--device", "cpu", "--threads", "4", "--bs", "64", "--eval_bs", "64", "--out", o)
    out["blocked_split"] = {"log": read_csv(ws / o / "log.csv"), "test": read_json(ws / o / "test.json")}
    return out


def check_transfer(ws):
    out = {}
    for m, steps in [("zeroshot", 0), ("scratch", 12), ("finetune", 12), ("frozen", 12)]:
        o = f"t/tr_{m}"
        sh(ws, PY, P["transfer"], "--method", m, "--ntrain", "25", "--nval", "16", "--steps", steps,
           "--eval_every", "6", "--device", "cpu", "--threads", "4", "--out", o)
        out[m] = {"log": read_csv(ws / o / "log.csv"), "test": read_json(ws / o / "test.json")}
    return out


def check_edge_select(ws):
    o = ws / "t/edges"
    txt = sh(ws, PY, P["edge_select"], "--data", "data/md22_AT-AT.npz", "--teacher", "runs/h1/cutoff_rc5",
             "--student", "runs/h1/cutoff_rc3", "--nconf", "2", "--budgets", "1", "2", "--threads", "1", "--out", o)
    files = {p.name: arrays(p) for p in sorted(o.glob("*.np*"))}
    return {"files": files, "stdout": numbers_in(txt)}


def check_data_prep(ws):
    out = {}
    # prep_md22: round-trip 3 frames of AT-AT through a synthetic extended-xyz file
    D = np.load(ws / "data/md22_AT-AT.npz")
    sym = {1: "H", 6: "C", 7: "N", 8: "O"}
    lines = []
    for k in range(3):
        lines += [str(len(D["z"])), f"Energy={float(D['E'][k])!r} Properties=species:S:1:pos:R:3:forces:R:3"]
        lines += [f"{sym[int(a)]} " + " ".join(repr(float(x)) for x in (*r, *f))
                  for a, r, f in zip(D["z"], D["R"][k], D["F"][k])]
    (ws / "tiny.xyz").write_text("\n".join(lines) + "\n")
    sh(ws, PY, P["prep"], "tiny.xyz")
    out["prep_md22"] = arrays(ws / "data/tiny.npz")
    for name in ["md22_AT-AT", "md22_AT-AT-CG-CG"]:
        sh(ws, PY, P["fragments"], f"data/{name}.npz")
        out[f"fragments_{name}"] = arrays(ws / f"data/{name}_fragments.npy")
    sh(ws, PY, P["make_split"], "data/md22_AT-AT.npz", "--ntrain", "3000", "--nval", "500")
    out["make_split"] = arrays(ws / "data/md22_AT-AT_split.npz")
    sh(ws, PY, P["blocked_split"], "data/md22_AT-AT-CG-CG.npz")
    out["blocked_split"] = arrays(ws / "data/md22_AT-AT-CG-CG_split_transfer.npz")
    out["split_check"] = numbers_in(sh(ws, PY, P["split_check"]))
    return out


def check_analysis(ws):
    out = {}
    out["summarize_h1"] = numbers_in(sh(ws, PY, P["summarize"], "runs/h1"))
    out["summarize_transfer"] = numbers_in(sh(ws, PY, P["summarize_transfer"]))
    for k in ["plot_atat", "plot_cost"]:
        sh(ws, PY, P[k]); out[k] = "ran"
    for root in ["runs/edges_atat", "runs/edges_atcg"]:
        sh(ws, PY, P["plot_edges"], root); out[f"plot_edges {root}"] = "ran"
    out["zeroshot"] = numbers_in(sh(ws, PY, P["zeroshot"]))
    out["influence_explore"] = numbers_in(sh(ws, PY, P["influence"]))
    sh(ws, PY, P["notebook"])
    nb = json.load(open(ws / "colab/atcg2_colab.ipynb"))
    embedded = [c["source"] for c in nb["cells"] if c["source"].startswith("%%writefile /content/src/train.py")]
    out["notebook_embeds_train"] = embedded == ["%%writefile /content/src/train.py\n" + (ws / P["train"]).read_text().strip("\n")]
    return out


QUEUE_DRIVER = r'''
import json, multiprocessing, runpy, subprocess, sys, time
from pathlib import Path
REC = sys.argv[2]
def record(cmd):
    cmd = [str(c) for c in cmd]
    with open(REC, "a") as f:
        f.write(json.dumps(cmd) + "\n")
    out = Path(cmd[cmd.index("--out") + 1]) if "--out" in cmd else None
    if out is not None and any(c.endswith("edge_select.py") for c in cmd):
        out.mkdir(parents=True, exist_ok=True)
        for b in cmd[cmd.index("--budgets") + 1:cmd.index("--budgets") + 3]:
            for m in ["gap", "teacher", "nearest", "random"]:
                (out / f"pairs_{m}_k{b}.npy").touch()
        (out / "pairs_all.npy").touch()
    elif out is not None:
        out.mkdir(parents=True, exist_ok=True); (out / "test.json").write_text("{}")
class FakePopen:
    def __init__(self, cmd, *a, **k):
        record(cmd); self.returncode = 0; self.pid = 0
    def poll(self):
        return 0
def fake_call(cmd, *a, **k):
    record(cmd); return 0
class FakeRun:
    def __init__(self, *a, **k):
        self.stdout = ""; self.returncode = 0
subprocess.Popen, subprocess.call, subprocess.run = FakePopen, fake_call, FakeRun
time.sleep = lambda s: None
multiprocessing.set_start_method("fork")
runpy.run_path(sys.argv[1], run_name="__main__")
'''


def check_queues(ws):
    driver = ws / "queue_driver.py"
    driver.write_text(QUEUE_DRIVER)
    # the finished sweeps' outputs are in the copy: remove them so every job is pending again
    for d in ["runs/edges_atat", "runs/edges_atcg", "runs/edges_blocked", "runs/transfer"]:
        shutil.rmtree(ws / d, ignore_errors=True)
    out = {}
    for k in ["q_atat", "q_atcg", "q_blocked", "q_transfer"]:
        rec = ws / f"{k}.jsonl"
        sh(ws, PY, driver, P[k], rec)
        cmds = [json.loads(l) for l in rec.read_text().splitlines()] if rec.exists() else []
        norm = []
        for c in cmds:
            c = [s.replace(str(ws.resolve()), "<ROOT>").replace(str(ws), "<ROOT>").replace(PY, "<PY>") for s in c]
            c = ["<PY>" if s.endswith("python") or s.endswith("python3") else s for s in c]
            c = [s[len("<ROOT>/"):] if s.startswith("<ROOT>/") else s for s in c]  # absolute vs relative paths
            if k == "q_transfer":  # 4 workers race for jobs: device/threads per job is not deterministic
                for flag in ["--device", "--threads"]:
                    if flag in c:
                        i = c.index(flag); del c[i:i + 2]
            norm.append(c)
        out[k] = sorted(norm) if k == "q_transfer" else norm
    return out


CHECKS = dict(train=check_train, transfer=check_transfer, edge_select=check_edge_select,
              data_prep=check_data_prep, analysis=check_analysis, queues=check_queues)


# ---------------------------------------------------------------- compare
NUM = re.compile(r"-?\d+(?:\.(\d+))?")


def same_line(x, y):
    """Printed lines match if their text matches and each number differs by at most one unit in its last
    printed digit (multithreaded autograd sums are not bit-reproducible, so rounding can flip)."""
    if x == y:
        return True
    if NUM.sub("#", x) != NUM.sub("#", y):
        return False
    for mx, my in zip(NUM.finditer(x), NUM.finditer(y)):
        unit = 10.0 ** -len(mx.group(1) or "")
        if abs(float(mx.group()) - float(my.group())) > 1.01 * unit:
            return False
    return True


def diff(a, b, path=""):
    """List of differences between two JSON-like values (numbers compared with rel. tolerance 1e-6)."""
    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}.{k}: only in baseline" for k in a if k not in b]
        out += [f"{path}.{k}: new key" for k in b if k not in a]
        for k in a:
            if k in b:
                out += diff(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{path}[{i}]")]
    if isinstance(a, str) and isinstance(b, str) and ("\n" in a or "\n" in b):
        la, lb = a.splitlines(), b.splitlines()
        return [f"{path} line {i}: {x!r} != {y!r}" for i, (x, y) in enumerate(zip(la, lb)) if not same_line(x, y)] + \
               ([f"{path}: {len(la)} lines != {len(lb)}"] if len(la) != len(lb) else [])
    fa, fb = num(a), num(b)
    if fa is not None and fb is not None and not isinstance(a, bool):
        if math.isclose(fa, fb, rel_tol=1e-6, abs_tol=1e-9) or (math.isnan(fa) and math.isnan(fb)):
            return []
    elif a == b:
        return []
    return [f"{path}: {a!r} != {b!r}"]


def main():
    mode, path = sys.argv[1], Path(sys.argv[2])
    only = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    ws = Path(tempfile.mkdtemp(prefix="cs224w-regression-"))
    subprocess.run(["rsync", "-a", "--exclude", ".git", "--exclude", ".venv", f"{ROOT}/", f"{ws}/"], check=True)
    res = {}
    try:
        for name, fn in CHECKS.items():
            if only and not any(k in name for k in only.split(",")):
                continue
            t = time.time()
            res[name] = fn(ws)
            print(f"{name}: done in {time.time() - t:.0f} s", flush=True)
    finally:
        if "--keep" not in sys.argv:
            shutil.rmtree(ws, ignore_errors=True)
    if mode == "record":
        json.dump(res, open(path, "w"), indent=1)
        print("recorded", path)
        return
    base = json.load(open(path))
    problems = [d for name in res for d in diff(base.get(name), res[name], name)]
    for p in problems[:60]:
        print("DIFF", p)
    print(f"{len(problems)} difference(s)" if problems else "all checks match the baseline")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
