# kg-typed-construction (Loam skill)

Literature-extraction stage for a campaign: live PubMed/Europe PMC retrieval, typed and stance-labelled triples with verbatim quotes, a concept layer with a 20-entity fan-out cap, hypothesis frontier, reversible delete, report and 3D HTML.

A **Loam skill**, discovered from a `skills_dirs` entry and read by agents through `read_skill`. It is a thin Loam-specific command-line layer over
[architvasan/kg-memory-system](https://github.com/architvasan/kg-memory-system), branch `protein-typed-kg`, which is installed by `setup.sh` and never modified. Query the finished graph with the companion skill **kg-memory** (same store, same checkout).

## Install (once, by whoever deploys Loam)

Prerequisites: `git`, `python3` >= 3.10 with `venv` (or [`uv`](https://docs.astral.sh/uv/)), network access.

```bash
# 1. place this folder under a directory listed in your campaign's skills_dirs (e.g. <loam>/skills/)
# 2. install (idempotent; re-run to update)
bash <skills_dir>/kg-typed-construction/scripts/setup.sh
# 3. check
bash <skills_dir>/kg-typed-construction/tests/smoke.sh
```

`setup.sh` follows Loam's software-root convention (skills find software only through `$LOAM_SOFTWARE_ROOT`):

| What | Where |
|---|---|
| Checkout of kg-memory-system (shared by both KG skills) | `$LOAM_SOFTWARE_ROOT/kg-memory-system` |
| Python venv (networkx, numpy, scipy, requests from `requirements.txt`) | `$LOAM_SOFTWARE_ROOT/kg-memory-system/.venv` |
| Launcher the agent calls (symlink to `scripts/kg`) | `$LOAM_SOFTWARE_ROOT/bin/kg-typed-construction` |

`$LOAM_SOFTWARE_ROOT` defaults to `~/.local/share/loam` when unset. If you use another root, `export LOAM_SOFTWARE_ROOT=...` in the shell that launches `python -m loam`
(Loam's shell tool inherits the environment, so no campaign-YAML edit is needed). The checkout is deliberately outside the skills tree: Loam indexes every `SKILL.md` under
`skills_dirs`, and the repo ships its own.

Overrides: `KG_REPO_URL`, `KG_BRANCH`, or `KG_SKIP_CLONE=1 KG_MEMORY_SRC=<your clone>/src` to use an existing checkout.

## How it fits Loam
- **Graph location:** `<experiment>/kg/` (found by walking up from the agent's run directory to the folder holding `work/` and `state/`), otherwise `./kg`; override with `KG_HOME`. All hypotheses of an experiment share it and it persists across rounds.
- **Per-call graph:** `--graph NAME` (no global "active graph"); `graph {"action":"ensure"}` creates or reuses, so concurrent validators converge on one graph.
- **Run-directory outputs:** each call saves its full result to `./kg_outputs/` (reviewers can only attest files in the run directory) and prints a compact view (Loam truncates `run_shell` output).
- **Audit log:** `<experiment>/kg/audit.jsonl` (read by the visualization skill's dashboard).
- **Timeouts:** long steps are bounded and resumable (Loam's tool timeout defaults to 900 s).
- **Claims:** cite exactly one saved file inside the run directory (see SKILL.md).

## Layout
```
kg-typed-construction/
  SKILL.md  README.md  requirements.txt
  scripts/kg          launcher (follows symlinks; venv under $LOAM_SOFTWARE_ROOT)
  scripts/kgtool.py   the CLI (loads the repo's plugin with stand-ins for three Hermes symbols)
  scripts/skill.json  role of this skill (same branch for both)
  scripts/setup.sh    clone + venv + launcher link
  tests/smoke.sh      small functional test
```

## Troubleshooting
| Message | Meaning |
|---|---|
| `not set up: run .../setup.sh` | venv missing at `$LOAM_SOFTWARE_ROOT/kg-memory-system/.venv` |
| `kg-memory-system checkout not found` | run `setup.sh` or set `KG_MEMORY_SRC` |
| launcher not found | `$LOAM_SOFTWARE_ROOT` differs between setup and the Loam process |
| `no graph selected` / `graph ... does not exist` | pass `--graph NAME`; create with `graph {"action":"ensure","name":"..."}` |
