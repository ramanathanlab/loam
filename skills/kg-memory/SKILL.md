---
name: kg-memory
description: >-
  Query and extend the campaign's provenance-backed knowledge graph as memory: citable neighbourhood recall, diffusion-based
  retrieval (BFS / personalized PageRank / heat kernel / superdiffusion, trust-weighted) that surfaces multi-hop connections,
  an auto-context lookup for a hypothesis or instruction, gated write-back of new edges, and "insight" edges that record WHICH
  method produced a finding. Use before choosing a target, mechanism, scaffold, parameter or tool setting, whenever prior
  literature or earlier campaign results could change the decision, and to record what a run learned. The graph itself is built
  by the kg-typed-construction skill. Works on any campaign.
systems: all
---

# Graph memory for campaigns (original RAGmosis kg-memory)

This is the **read-mostly memory** half of the system: a provenance-gated graph where every edge has a handle (`PMID:`, `doi:`,
`arxiv:`, `repo::`, `code::`, `insight::`), real evidence text and a trust level. Retrieval is **graph diffusion over typed edges**,
not text-chunk similarity, so it returns *structure* (what connects to what, with citations). It is the "R" of retrieval-augmented
reasoning: you consume the returned subgraph and cite its edges. Building the graph from literature is the **kg-typed-construction** skill.

## Quick start inside Loam (tested)

Run from your run directory. Full outputs are saved in `./kg_outputs/`; stdout is a short view.
`kg` = `$LOAM_SOFTWARE_ROOT/bin/kg-memory` (Loam's software root; if the variable is unset the default is `$HOME/.local/share/loam`)

```bash
kg="${LOAM_SOFTWARE_ROOT:-$HOME/.local/share/loam}/bin/kg-memory"
$kg graph '{"action":"list"}'                         # which graphs exist for this campaign (shared by all hypotheses)
$kg --graph <slug> stats                              # nodes / edges / papers
$kg --graph <slug> prefetch '{"query":"<your hypothesis or instruction text>"}'   # auto-context: matched concepts + cited edges
$kg --graph <slug> recall '{"query":"<entity>","hops":1,"max_edges":20}'          # 1-2 hop citable neighbourhood
$kg --graph <slug> retrieve '{"seeds":["<entity or concept>","..."],"operator":"heat","topk":15}'   # multi-hop diffusion retrieval
$kg --graph <slug> retrieve '{"seeds":["<entity>"],"operator":"all","topk":10}'   # compare bfs / ppr / heat / hkpr / superheat
```
If `graph list` is empty or the graph has few papers, the literature stage has not been done: use **kg-typed-construction** first
(do not invent knowledge; an empty graph is a finding to report).

## Which operator

| operator | behaviour | use when |
|---|---|---|
| `bfs` | direct k-hop neighbours | "what is directly known about X" |
| `ppr` | random-walk-with-restart | importance around X, still local |
| `heat` | heat kernel exp(-tL), smooth multi-hop | default for a hypothesis neighbourhood |
| `hkpr` | heat-kernel PageRank | like heat, sharper decay |
| `superheat` | fractional Laplacian (Levy tail) | **distant** connections across literatures; propose bridges |

Edges are trust-weighted (validation level 3 -> 1.5, 2 -> 1.0, 1 -> 0.5, 0 -> 0.25), so corroborated literature edges conduct more than
LLM-plausible or proposed ones. Seeds are matched to node names (exact, case-insensitive, then substring); if nothing matches the
tool lists sample node names. `retrieve` returns ranked nodes with scores, `hop_stats`, and the cited `facts` (head, relation, tail,
evidence, paper_id) among the retrieved nodes.

## Using the graph to decide (and showing that you did)

1. Before a design or test decision, `prefetch` with the hypothesis text, then `retrieve` (heat; `superheat` for distant analogies) from the
   concepts it rests on. Look for `refutes` stances and failure-mode edges, not just confirmations.
2. State in your result which edges (head, relation, tail, PMID, quote) informed the choice. A decision with no supporting edge is an
   assumption: say so.
3. If the graph says nothing about a concept the decision depends on, report the gap (and run `frontier` from kg-typed-construction).

## Writing back (gated; honest provenance only)

```bash
# a relation you can support with a real handle and real text (no stubs; placeholder handles are rejected):
$kg --graph <slug> propose '{"edges":[{"head":"A","relation":"<rel>","tail":"B","paper_id":"PMID:<id>","evidence":"<span from that paper>","validation_level":2,"validation_label":"corroborated"}]}'
# what a run concluded, with the method that produced it (belief is capped at level 1 until a real tool call corroborates it):
$kg --graph <slug> insight '{"claim":"<one-sentence finding>","asserts":"<concept it is about>","derived_from":["code::<script>","paper::PMID:<id>"],"used_knowledge":["<concept>"],"confidence":"plausible"}'
# is a candidate link actually co-mentioned in the literature? (Europe PMC AND-query; retry on timeout)
$kg cooccur '{"a":"<term>","b":"<term>"}'
```
Insights are for recording provenance of your own conclusions, not for building the literature graph. Do not write an edge whose evidence you
did not read. `kg --impl` is fixed to the original repo here; the same stores are read by both skills.

## Loam conventions

- Claims that rely on the graph cite ONE file in your run directory (e.g. `outputs/<run_id>/kg_outputs/<n>_retrieve_original.json`), with the
  number and threshold in the claim text. Use `$kg --graph <slug> snapshot` (needs the construction skill's `kg`) for a counts file.
- The store is shared by all hypotheses in the experiment (`<experiment>/kg/graphs/<slug>.jsonl`); every call is audited in `<experiment>/kg/audit.jsonl`.
- Retrieval is deterministic and takes under a second; it never needs a GPU or the LLM.

## Install and requirements

Software is found only through `$LOAM_SOFTWARE_ROOT`. One-time, by the person who deploys Loam (not the agent): `bash <skills_dir>/kg-memory/scripts/setup.sh` clones
`architvasan/kg-memory-system` (branch `protein-typed-kg`) to `$LOAM_SOFTWARE_ROOT/kg-memory-system`, builds its `.venv` (networkx, numpy, scipy, requests) and links
`$LOAM_SOFTWARE_ROOT/bin/kg-memory`. Both KG skills share that checkout. If `kg` is missing or says "not set up" / "checkout not found", setup has not been done:
report `blocked` and say so (do not search the filesystem or install anything). See README.md.

`scripts/kgtool.py` loads the repo's Hermes plugin class with stand-ins for three Hermes symbols (`agent.memory_provider.MemoryProvider`, `tools.registry.tool_error`,
`hermes_constants.get_hermes_home`); the repo is never modified.
Memory quality is bounded by what was extracted (abstracts only; vocabulary tuned to protein/binder engineering). Cross-references: **kg-typed-construction** (build/extend), **visualization** (3D graph tab), and the design skills (use the graph to ground choices; cite PMIDs).
