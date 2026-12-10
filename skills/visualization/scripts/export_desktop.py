"""Write the structures, headless PyMOL ray-traced renders and PyMOL sessions (.pse) for the dashboard.
Run through build_dashboard.py. usage: export_desktop.py <collected.json> <out_dir>   -> <out_dir>/exports/*, <out_dir>/renders/*.png
PyMOL is run headless (ray tracing)."""

import sys
import os
import json
import subprocess

data = json.load(open(sys.argv[1]))
S = data["S"]
out = os.path.abspath(sys.argv[2])
PYMOL_CMD = [
    sys.executable,
    "-m",
    "pymol",
]  # PyMOL from this skill's venv (pip: pymol-open-source)
ex, rd = f"{out}/exports", f"{out}/renders"
os.makedirs(ex, exist_ok=True)
os.makedirs(rd, exist_ok=True)
renders = {}


def rng(v):  # residue list -> "a+b+c"
    return "+".join(str(x) for x in v)


for sid, s in S.items():
    pdbp = f"{ex}/{sid}.pdb"
    open(pdbp, "w").write(s["pdb"])
    b = s["binder"]
    fr = s.get("frames")
    ib, it = s.get("iface_binder", []), s.get("iface_target", [])
    # --- PyMOL (session script + headless ray-traced renders)
    tgt = f"not chain {b}"
    pml = [
        f"load {pdbp}, m",
        "hide everything",
        "show cartoon",
        f"color marine, chain {b}",
        f"color gray70, {tgt}",
        "set cartoon_fancy_helices, 1",
        "set ray_shadow, 0",
        "set antialias, 2",
        "bg_color white",
        "set ray_opaque_background, on",
    ]
    if ib:
        pml += [
            f"show sticks, chain {b} and resi {rng(ib)}",
            f"util.cnc chain {b} and resi {rng(ib)}",
            "set stick_radius, 0.18",
        ]
    if it:
        pml += [f"show lines, ({tgt}) and resi {rng(it)}"]
    pml += ["orient", f"png {rd}/{sid}_complex.png, 1100, 820, dpi=150, ray=1"]
    if sid.startswith(
        "fold"
    ):  # ESMFold2 writes pLDDT in the B-factor column (RFD3 and MD files do not)
        pml += [
            "hide sticks",
            "hide lines",
            "spectrum b, red_white_blue, all, minimum=40, maximum=95",
            "orient",
            f"png {rd}/{sid}_plddt.png, 1100, 820, dpi=150, ray=1",
        ]
    pml += [f"save {ex}/{sid}.pse"]
    open(f"{ex}/{sid}.pml", "w").write("\n".join(pml) + "\n")
    r = subprocess.run(
        PYMOL_CMD + ["-cq", f"{ex}/{sid}.pml"], capture_output=True, text=True
    )
    imgs = {}
    for k in ("complex", "plddt"):
        p = f"{rd}/{sid}_{k}.png"
        if os.path.exists(p):
            imgs[k] = f"renders/{sid}_{k}.png"
    renders[sid] = imgs
json.dump(renders, open(f"{out}/renders.json", "w"))
print("exported", len(S), "structures; renders:", sum(len(v) for v in renders.values()))
