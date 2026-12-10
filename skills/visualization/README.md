# visualization (Loam skill)

Builds an interactive dashboard (one HTML file) from a **Loam experiment**: KPI overview, a 3D structure viewer (3Dmol.js plus PyMOL ray-traced renders and `.pse` sessions),
MD trajectory playback, an interactive 3D knowledge-graph tab (when the kg skills were used), and an agent-trace explorer (timeline of every code-generator run, Jnana tournament
matches, claim ledger, steering). It only reads what Loam and its skills wrote.

## Setup (once per machine)

Needs `python3` >= 3.10 with `venv` (or [`uv`](https://docs.astral.sh/uv/)), `curl`, and internet. No conda.

```bash
bash <skills_dir>/visualization/scripts/setup.sh
```

This creates `$LOAM_SOFTWARE_ROOT/visualization/.venv` (numpy, biotite, mdtraj, PyMOL), downloads 3Dmol.js to `$LOAM_SOFTWARE_ROOT/visualization/assets/`, and links the launcher at
`$LOAM_SOFTWARE_ROOT/bin/visualization`. `$LOAM_SOFTWARE_ROOT` defaults to `~/.local/share/loam`; if you use another root, export it in the shell that launches `python -m loam`
(the same variable the kg skills use).

The **Knowledge graph** tab also needs the `kg-memory-system` checkout that the kg skills' `setup.sh` creates (`$LOAM_SOFTWARE_ROOT/kg-memory-system`, or set `KG_MEMORY_SRC=<checkout>/src`).
Without it that tab is skipped with a message; everything else works.

## Use

```bash
$LOAM_SOFTWARE_ROOT/bin/visualization <experiment_dir> <out_dir> --title "My campaign"
```
Open `<out_dir>/dashboard.html` in a WebGL browser, keeping it next to `exports/`, `renders/` and `kg/`. The 3D knowledge-graph pages load three.js from a CDN, so they need internet when opened.

## Files
```
SKILL.md  README.md  requirements.txt
scripts/visualization   launcher        scripts/setup.sh   install
scripts/build_dashboard.py  collect.py  export_desktop.py  kg_embed.py  dashboard_template.html  _paths.py
```
