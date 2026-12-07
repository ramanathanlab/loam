"""Build the interactive campaign dashboard (single HTML + exports/ + renders/ + kg/) from a Loam experiment directory.
usage: build_dashboard.py <experiment_dir> <out_dir> [--title "..."]      (normally via the launcher: visualization <experiment_dir> <out_dir>)"""

import sys
import os
import json
import subprocess
import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths  # noqa: E402
import collect  # noqa: E402

if len(sys.argv) < 3 or sys.argv[1].startswith("-"):
    raise SystemExit(__doc__)
exp = os.path.abspath(sys.argv[1])
out = os.path.abspath(sys.argv[2])
os.makedirs(out, exist_ok=True)
title = (
    sys.argv[sys.argv.index("--title") + 1]
    if "--title" in sys.argv
    else "Campaign dashboard"
)
cj = f"{out}/collected.json"
collect.collect(exp, cj)
subprocess.run([sys.executable, f"{HERE}/export_desktop.py", cj, out], check=True)
d = json.load(open(cj))
if d["D"].get("kg"):
    import kg_embed

    for g in d["D"]["kg"]["graphs"]:
        kg_embed.build(
            f"{exp}/kg/graphs/{g['name']}.jsonl",
            f"{out}/kg/{g['name']}.html",
            g["name"],
        )
        g["html"] = f"kg/{g['name']}.html"
d["D"]["title"] = title
d["D"]["generated"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
d["RENDERS"] = json.load(open(f"{out}/renders.json"))
js_path = _paths.ASSETS / "3Dmol-min.js"
if not js_path.exists():
    raise SystemExit(f"missing {js_path}: run setup.sh (it downloads 3Dmol.js)")
tpl = open(f"{HERE}/dashboard_template.html").read()
js = js_path.read_text().replace("</script", "<\\/script")
blob = json.dumps(d).replace("</", "<\\/")
open(f"{out}/dashboard.html", "w").write(
    tpl.replace("__3DMOL__", js).replace("__DATA__", blob)
)
os.remove(cj)
os.remove(f"{out}/renders.json")
print(
    "dashboard:",
    f"{out}/dashboard.html",
    round(os.path.getsize(f"{out}/dashboard.html") / 1e6, 1),
    "MB",
)
