"""Write the interactive 3D knowledge-graph page for one graph, using kg-memory-system's own kg_visualize.py (unchanged).
The page loads three.js / 3d-force-graph from a CDN, so it needs internet when opened.
usage (library): kg_embed.build(graph_jsonl, out_html, title=None)  ->  (nodes, edges)"""

import sys
import os
import _paths


def build(graph, out, title=None):
    src = str(_paths.KG_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)
    from ragmosis.construction import kg_visualize as kv

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    return kv.build_html(graph, out, title)
