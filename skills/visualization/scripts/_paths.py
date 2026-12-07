"""Where this skill finds things (Loam convention: software under $LOAM_SOFTWARE_ROOT, default ~/.local/share/loam)."""
import os
from pathlib import Path
ROOT = Path(os.environ.get("LOAM_SOFTWARE_ROOT") or Path.home() / ".local" / "share" / "loam")
ASSETS = ROOT / "visualization" / "assets"                                   # 3Dmol-min.js (downloaded by setup.sh)
KG_SRC = Path(os.environ.get("KG_MEMORY_SRC") or ROOT / "kg-memory-system" / "src")   # only the Knowledge graph tab needs it (the kg skills install it)
