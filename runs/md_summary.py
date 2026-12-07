"""Summarise an MD screen directory: time to first bond break per model (start frames as columns).
usage: ./.venv/bin/python runs/md_summary.py runs/md/screen300"""
import glob, json, sys, collections
d = sys.argv[1]
R = collections.defaultdict(dict)
for f in sorted(glob.glob(f"{d}/*.json")):
    s = json.load(open(f)); name = f.split("/")[-1][:-5]
    key, start = name.rsplit("_s", 1)
    R[key][int(start)] = (s["broken_at_ps"], s["ps_done"], s["ms_per_step"])
for k, v in sorted(R.items()):
    cells = [f">{v[s][1]:.0f}" if v[s][0] is None else f"{v[s][0]:.2f}" for s in sorted(v)]
    ok = sum(v[s][0] is None for s in v)
    print(f"{k:22s} " + "  ".join(f"{c:>6s}" for c in cells) + f"   stable {ok}/{len(v)}   ms/step {min(x[2] for x in v.values()):.1f}")
