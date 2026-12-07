#!/bin/bash
# One-time install for this skill. Clones architvasan/kg-memory-system (branch protein-typed-kg) to $LOAM_SOFTWARE_ROOT/kg-memory-system, builds its .venv,
# and links this skill's launcher at $LOAM_SOFTWARE_ROOT/bin/<skill>. Both KG skills share the checkout; run it for each skill (idempotent).
# $LOAM_SOFTWARE_ROOT defaults to ~/.local/share/loam. Env: KG_REPO_URL (override clone URL), KG_BRANCH, KG_SKIP_CLONE=1 (use an existing checkout at $KG_MEMORY_SRC).
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; S="$(dirname "$D")"; SKILL="$(basename "$S")"
ROOT="${LOAM_SOFTWARE_ROOT:-$HOME/.local/share/loam}"; DEP="$ROOT/kg-memory-system"
BRANCH="${KG_BRANCH:-$(python3 -c "import json;print(json.load(open('$D/skill.json'))['branch'])")}"; REPO="${KG_REPO_URL:-https://github.com/architvasan/kg-memory-system.git}"
mkdir -p "$ROOT/bin"
if [ "${KG_SKIP_CLONE:-0}" != 1 ]; then
  if [ -d "$DEP/.git" ]; then
    echo "[setup] updating $DEP ($BRANCH)"
    git -C "$DEP" fetch -q origin "$BRANCH" && git -C "$DEP" checkout -q "$BRANCH" && git -C "$DEP" merge -q --ff-only "origin/$BRANCH" || echo "[setup] WARNING: could not fast-forward (local changes?); keeping the current checkout"
  else
    echo "[setup] cloning $REPO ($BRANCH) -> $DEP"
    git clone -q --depth 1 -b "$BRANCH" "$REPO" "$DEP" || { echo "[setup] ERROR: clone failed (network? URL? branch?). Set KG_REPO_URL, or clone it yourself and use KG_SKIP_CLONE=1 KG_MEMORY_SRC=<clone>/src" >&2; exit 1; }
  fi
else DEP="$(dirname "${KG_MEMORY_SRC:?set KG_MEMORY_SRC (path of the clone src dir) with KG_SKIP_CLONE=1}")"; fi
# venv at <tool>/.venv (Loam convention): python3 -m venv, else uv (clear any partial dir a failed `venv` leaves)
if [ ! -x "$DEP/.venv/bin/python" ]; then
  rm -rf "$DEP/.venv"
  if ! python3 -m venv "$DEP/.venv" >/dev/null 2>&1; then
    rm -rf "$DEP/.venv"
    if command -v uv >/dev/null 2>&1; then uv venv -q --python 3 "$DEP/.venv"
    else echo "[setup] ERROR: need python3-venv (e.g. apt install python3-venv) or uv" >&2; exit 1; fi
  fi
fi
if "$DEP/.venv/bin/python" -m pip --version >/dev/null 2>&1; then "$DEP/.venv/bin/python" -m pip install -q -r "$S/requirements.txt"
else uv pip install -q --python "$DEP/.venv/bin/python" -r "$S/requirements.txt"; fi
chmod +x "$D/kg" "$D/setup.sh"; ln -sfn "$D/kg" "$ROOT/bin/$SKILL"
"$DEP/.venv/bin/python" -c "import networkx, numpy, scipy, requests" && echo "[setup] OK: $ROOT/bin/$SKILL  (checkout $DEP)"
echo "[setup] Loam finds it through \$LOAM_SOFTWARE_ROOT: export LOAM_SOFTWARE_ROOT=$ROOT before launching loam (not needed if you kept the default)."
