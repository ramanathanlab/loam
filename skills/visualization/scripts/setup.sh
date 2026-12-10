#!/bin/bash
# One-time install: venv with the Python packages (incl. PyMOL, from pip), 3Dmol.js, and a launcher link at $LOAM_SOFTWARE_ROOT/bin/visualization.
# $LOAM_SOFTWARE_ROOT defaults to ~/.local/share/loam. Idempotent.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; S="$(dirname "$D")"
ROOT="${LOAM_SOFTWARE_ROOT:-$HOME/.local/share/loam}"; T="$ROOT/visualization"; V="$T/.venv"
mkdir -p "$T/assets" "$ROOT/bin"
if [ ! -x "$V/bin/python" ]; then   # python3 -m venv, else uv (clear any partial dir a failed `venv` leaves)
  rm -rf "$V"
  if ! python3 -m venv "$V" >/dev/null 2>&1; then
    rm -rf "$V"
    if command -v uv >/dev/null 2>&1; then uv venv -q --python 3 "$V"
    else echo "[setup] ERROR: need python3-venv (e.g. apt install python3-venv) or uv" >&2; exit 1; fi
  fi
fi
echo "[setup] installing Python packages (PyMOL is large; this can take a few minutes)"
if "$V/bin/python" -m pip --version >/dev/null 2>&1; then "$V/bin/python" -m pip install -q -r "$S/requirements.txt"; else uv pip install -q --python "$V/bin/python" -r "$S/requirements.txt"; fi
if [ ! -s "$T/assets/3Dmol-min.js" ]; then
  echo "[setup] downloading 3Dmol.js 2.4.2"
  curl -fsSL https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js -o "$T/assets/3Dmol-min.js" || { rm -f "$T/assets/3Dmol-min.js"; echo "[setup] ERROR: 3Dmol.js download failed" >&2; exit 1; }
fi
chmod +x "$D/visualization" "$D/setup.sh"; ln -sfn "$D/visualization" "$ROOT/bin/visualization"
"$V/bin/python" -c "import numpy, biotite, mdtraj, pymol" && echo "[setup] OK: $ROOT/bin/visualization"
echo "[setup] If you use a non-default root, export LOAM_SOFTWARE_ROOT=$ROOT before launching loam."
