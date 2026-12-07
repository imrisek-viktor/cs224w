"""Render an .xyz trajectory (one frame per block) to a GIF with PyMOL, bases coloured by covalent fragment.

Runs PyMOL headless (pymol -cq) to ray-trace each frame to PNG, then stitches the PNGs with Pillow.
Carbons are coloured per base (fragment from src/fragments.py), other elements by type; optional
--highlight draws the given atom pairs as dashed lines (e.g. the selected extra edges).

usage: ./.venv/bin/python src/render_traj.py runs/md/x.xyz --data data/md22_AT-AT-CG-CG.npz --out figs/x.gif
       [--every 2] [--size 640 480] [--highlight pairs.npy] [--fps 20] [--still figs/x.png]
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from fragments import fragments  # noqa: E402

PYMOL = "/Applications/PyMOL.app/Contents/bin/pymol"
BASE_COLORS = ["0x4C78A8", "0xF58518", "0x54A24B", "0xB279A2", "0x72B7B2", "0xEECA3B", "0x9D755D", "0xBAB0AC"]

ap = argparse.ArgumentParser()
ap.add_argument("xyz")
ap.add_argument("--data", required=True, help="dataset, to find the bases (fragments)")
ap.add_argument("--out", required=True)
ap.add_argument("--every", type=int, default=1, help="use every N-th frame")
ap.add_argument("--max_frames", type=int, default=200)
ap.add_argument("--size", type=int, nargs=2, default=[640, 480])
ap.add_argument("--fps", type=int, default=20)
ap.add_argument("--highlight", default=None, help=".npy of atom pairs (0-based) to draw as dashes")
ap.add_argument("--still", default=None, help="also save the first frame as a high-res PNG")
a = ap.parse_args()

D = np.load(a.data)
frag, _ = fragments(D["z"], D["R"][:: max(1, len(D["R"]) // 200)])
tmp = Path(tempfile.mkdtemp())
# subsample the trajectory into a new xyz
blocks, lines = [], open(a.xyz).read().splitlines()
n = int(lines[0]); nf = len(lines) // (n + 2)
keep = list(range(0, nf, a.every))[: a.max_frames]
with open(tmp / "traj.xyz", "w") as f:
    for k in keep:
        f.write("\n".join(lines[k * (n + 2): (k + 1) * (n + 2)]) + "\n")

pairs = np.load(a.highlight) if a.highlight else np.zeros((0, 2), int)
W, H = a.size
script = f"""
from pymol import cmd
cmd.load(r"{tmp / 'traj.xyz'}", "mol")
cmd.hide("everything")
cmd.show("sticks"); cmd.show("spheres")
cmd.set("sphere_scale", 0.22); cmd.set("stick_radius", 0.12)
cmd.set("sphere_scale", 0.15, "elem H")
cmd.bg_color("white"); cmd.set("ray_opaque_background", 1)
cmd.set("ray_shadows", 0); cmd.set("antialias", 2); cmd.set("specular", 0.2)
cmd.color("white", "elem H"); cmd.color("0xE45756", "elem O"); cmd.color("0x3A5FCD", "elem N")
frag = {frag.tolist()}
cols = {BASE_COLORS}
for i, fr in enumerate(frag):
    cmd.color(cols[fr % len(cols)], f"mol and index {{i + 1}} and elem C")
for k, (i, j) in enumerate({pairs.tolist()}):
    cmd.distance(f"e{{k}}", f"mol and index {{i + 1}}", f"mol and index {{j + 1}}")
cmd.hide("labels"); cmd.set("dash_color", "0x888888"); cmd.set("dash_radius", 0.03); cmd.set("dash_gap", 0.25)
cmd.orient("mol", state=1); cmd.zoom("mol", 1.0, state=1)
cmd.set("ray_trace_frames", 1)
nst = cmd.count_states("mol")
for s in range(1, nst + 1):
    cmd.frame(s)
    cmd.png(r"{tmp}/f%04d.png" % s, width={W}, height={H}, dpi=150, ray=1)
"""
(tmp / "render.py").write_text(script)
subprocess.run([PYMOL, "-cq", str(tmp / "render.py")], check=True)
frames = sorted(tmp.glob("f*.png"))
assert frames, "PyMOL wrote no frames"
imgs = [Image.open(p).convert("RGB") for p in frames]
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
if a.still:
    imgs[0].save(a.still)
print(f"wrote {out} ({len(imgs)} frames)")
