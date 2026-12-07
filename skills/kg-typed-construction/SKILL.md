---
name: kg-typed-construction
description: >-
  Literature-extraction stage for any campaign: build a typed, provenance-backed knowledge graph from live PubMed/Europe PMC
  searches (specific mechanistic relations, every edge carrying a verbatim quote, PMID and a supports/refutes stance), connect
  papers through shared concepts, and report coverage gaps. Use at the START of a campaign, or whenever a decision (target,
  mechanism, modality, known failure modes, prior art) needs grounding in the literature, before designing or testing. The graph
  is shared by all hypotheses of a campaign and persists across rounds; query it afterwards with the kg-memory skill and view it
  in the visualization dashboard. Needs network access and the LLM endpoint (LOAM_API_KEY).
systems: all
---

# Typed literature knowledge graph (kg-memory-system fork)

You build a **typed relational knowledge graph**: every edge names a specific relationship (`binds_epitope`, `inhibits`,
`limited_by`, ...), carries a **verbatim quote** from the paper, a resolvable handle (`PMID:...`) and a **stance** (`supports` /
`refutes`). Negative results are first-class edges. Nothing is written without provenance: the store has a mechanical gate
(schema, real handle, no stubs, no-launder trust cap) and this wrapper adds a **verbatim-evidence check** (the quote must occur in
the fetched abstract). The graph does not know your campaign; **you derive everything from the campaign prompt**.

## Quick start inside Loam (tested)

Run from your run directory (shell cwd). Full outputs always land in `./kg_outputs/` (a reviewer can read them); stdout is a short
view. `kg` = `$LOAM_SOFTWARE_ROOT/bin/kg-typed-construction` (Loam's software root; if the variable is unset the default is `$HOME/.local/share/loam`).

```bash
kg="${LOAM_SOFTWARE_ROOT:-$HOME/.local/share/loam}/bin/kg-typed-construction"
$kg graph '{"action":"list"}'                       # graphs of this campaign (store: <experiment>/kg/graphs, shared by all hypotheses)
$kg graph '{"action":"ensure","name":"<campaign-slug>"}'   # create-or-reuse ONE shared graph; slug from the campaign title
$kg --graph <campaign-slug> stats                   # nodes/edges/papers + connectivity, relations, stances, concept coverage, queries done
$kg vocab                                           # relation vocabulary with definitions (read it once)

# 1. Write plan.json (your queries, see "Seeds"), then run it. Resumable: finished queries are skipped.
$kg --graph <slug> build @plan.json                 # fetch -> LLM extraction -> verbatim-checked write -> concept assignment
$kg --graph <slug> frontier '{"concepts":["<c1>","<c2>"]}'      # where is the graph thin / absent / lacking refutes?
$kg --graph <slug> snapshot                         # copies store + stats into ./kg_outputs/ (cite THAT file in claims)
```

`plan.json`:
```json
{"context": "<the campaign question in one sentence>",
 "queries": [{"query": "\"<term>\"[tiab] AND \"<term>\"[tiab]", "family": "<angle>", "limit": 8}, ...],
 "max_seconds": 780}
```
`build` stops at `max_seconds` (default 780 s, below the 900 s tool timeout) and reports `remaining_queries`; call it again with
the same plan to continue. ~1 min per 8 papers (extraction runs 3 papers in parallel). Add `"conceptualize": false` to skip concept
assignment inside a call and run `$kg --graph <slug> conceptualize '{"context":"..."}'` yourself when you are done fetching.

## Seeds: derive them from the campaign prompt (this is your job)

Read the goal, constraints and success criteria and list the concepts the campaign turns on, grouped by axis, one line of
justification each, before querying:

| Axis | Question | 
|---|---|
| System / target | what molecules, structures, organisms or materials does this act on? |
| Mechanism | what physical or biological process must be exploited or disrupted? |
| Modality / method | which classes of intervention, engineering or design methods exist? |
| Constraints / failure modes | what must be achieved or avoided, and how does it fail (resistance, toxicity, aggregation, selectivity)? |
| Cross-context | the same mechanism in another species/target; measurement methods |

Seed ALL sides: bridges between separate literatures are the interesting result and only form if each side is represented.
Prefer terms the literature indexes on (MeSH/keywords); if a seed returns little, use the established synonym.
Examples of the *method* from unrelated campaigns: quorum-sensing inhibitors (LasR receptor; autoinducer binding; antivirulence
strategy; efflux-mediated resistance) or enzyme thermostability (consensus design; disulfide engineering; expression in a host).

**Use PubMed field syntax** — plain prose drifts: `"<feature>"[tiab] AND "<target>"[tiab]`, `"<method>"[tiab] AND "<modality>"[tiab]`,
`"<class>"[MeSH Terms] AND "<context>"[tiab]`, `... AND 2015:2026[dp]`. Tag each query with a `family`: target_structure,
cross_species, mechanism_analogue, scaffold_campaigns, engineering_methods, developability, safety_toxicity, resistance,
negative_results, measurement. A query that returns nothing is not a dead corpus: change the angle (and the family), not just the wording.
`fetch` only returns papers NOT already in the graph, so repeating a good query goes deeper.

## Stages (scale = what the campaign prompt says; if it states none, aim for >=30 papers in 2a and >=10 NEW papers in 2b)

**2a — breadth.** One `build` plan covering every seed and the pairs where the combination is the subject. Check `stats`
(papers) and the `concepts.connectivity` block (`largest_component_pct` should approach 100).

**2b — depth around hypotheses.** Write down the candidate hypotheses/proposals you will test (the number the campaign asks for),
list the concepts each rests on, then `frontier`. `absent`/`thin` concepts are where the hypothesis is least supported by what is
known: run another `build` aimed at (1) what else has been tried in that direction, (2) the same mechanism elsewhere, and (3) **what
failed** ("limitations", "did not", "no significant" — record as `refutes`). A graph that only confirms cannot judge a hypothesis.
Stage 2b must add papers the graph does not have (`fetch` already excludes known ones).

**Connectivity.** Typed extraction alone fragments (two papers connect only if they name the same entity). `build` runs concept
assignment (`entity is_a intermediate is_a broad`, reusing existing concepts; a concept may hold <= 20 entities, over-full ones are
split automatically). Run `conceptualize` again after any later `write`. Check `remaining_unconceptualized == 0`.

## Doing it by hand (small batches, or when you want to author triples yourself)

```bash
$kg --graph <slug> fetch '{"query":"...","limit":8,"family":"..."}'     # compact list + paths; full abstracts in the saved file
$kg paper '{"pmid":"<id>"}'                                              # one cached abstract
$kg --graph <slug> write '{"triples":[{"head":"A","relation":"binds_epitope","tail":"B","stance":"supports","evidence":"<VERBATIM span>","paper_id":"PMID:<id>"}]}'
$kg --graph <slug> extract '{"from":"./kg_outputs/<fetch file>.json","context":"<campaign question>"}'   # LLM drafts + writes a fetched batch
$kg --graph <slug> concepts            # existing concepts, stragglers, connectivity;  concepts '{"assignments":[{"entity":"..","intermediate":"..","broad":".."}]}'
$kg --graph <slug> split '{"concept":"<over-full concept>"}'             # then again with {"mapping": {"new concept": [entities]}}
```
Rules enforced (store + wrapper): the quote must occur in the abstract of its PMID (fetched on demand if not cached; a triple whose paper text cannot be obtained is rejected, `allow_unverified:true` only for sources you read yourself); a relation outside the vocabulary is rejected; `stance` is required per triple (no default); evidence must
be a **verbatim** span (copy, do not paraphrase); `paper_id` per triple. Prefer the most specific relation the text supports
(`binds_epitope` over `binds`); `associated_with` only when the text names no mechanism. **Nodes are entities, not findings**
(put "25-fold improved selectivity" in the quote, not in a node). Normalized ids (`UniProt:`, `Gene:`, `MeSH:`) only when sure.

## Reading and reporting

```bash
$kg --graph <slug> recall '{"query":"<entity>","hops":1,"max_edges":20}'      # neighbourhood with citations
$kg --graph <slug> report '{"html":"graph.html"}'                             # size, components, trust, hubs + standalone 3D HTML (needs internet to open)
$kg --graph <slug> freeze '{"label":"before-round-2"}'                        # point-in-time copy
$kg --graph <slug> delete '{"edges":[["h","rel","t"]],"dry_run":true}'        # reversible; criteria are OR-ed, so use ONE criterion per call; restore: {"restore":true}
```
Deliverable of a literature stage: graph name; `snapshot` file; counts (papers in 2a vs 2b, triples, rejects and why); relation and stance
histograms with `low_information_pct`; concepts and any splits; the most informative edges with quote + PMID; and what the graph does
**not** support (campaign constraints no edge speaks to).

## Loam conventions

- **Claims**: cite exactly ONE file per claim, inside your run directory, e.g. a saved `stats` output (`outputs/<run_id>/kg_outputs/<n>_kg_stats_fork.json`, which carries nodes, edges, papers,
  connectivity, relation/stance histograms and concept coverage) or `<graph>.stats.json` / the snapshot JSONL from `snapshot`. Every number in the claim must appear in that file (a reviewer checks) (not the shared store, which lives outside the run). Put the number and its threshold in the claim text.
- Several hypotheses share one graph: `ensure`, do not re-create; extend with disjoint queries. Store writes are locked, and concurrent `build` calls claim queries so the same query is never run twice (a skipped query is reported as "in progress in another build" or "already done"). If the graph already meets the campaign's scale, reuse it (`stats`, `frontier`, `recall`) and only extend where your hypothesis is thin.
- Every call is appended to `<experiment>/kg/audit.jsonl` (tool, graph, cwd, result summary): that is how the dashboard shows which run used the KG.
- Long steps (`build`, `conceptualize`) are bounded; re-issue the same command to continue.
- The LLM used for extraction/concepts is `nemotron-35-super-vl` via `LOAM_API_KEY` (override: `KG_LLM_MODEL`, `KG_LLM_BASE_URL`). Extraction quality is
  bounded by abstracts (full text is not fetched). The relation vocabulary is binder/protein-engineering oriented; for other fields it still works but
  will lean on generic relations (`low_information_pct` warns).

## Install and requirements

Software is found only through `$LOAM_SOFTWARE_ROOT`. One-time, by the person who deploys Loam (not the agent): `bash <skills_dir>/kg-typed-construction/scripts/setup.sh` clones
`architvasan/kg-memory-system` (branch `protein-typed-kg`) to `$LOAM_SOFTWARE_ROOT/kg-memory-system`, builds its `.venv` (networkx, numpy, scipy, requests) and links
`$LOAM_SOFTWARE_ROOT/bin/kg-typed-construction`. Both KG skills share that checkout. If `kg` is missing or says "not set up" / "checkout not found", setup has not been done:
report `blocked` and say so (do not search the filesystem or install anything). See README.md.

`scripts/kgtool.py` loads the repo's Hermes plugin class with stand-ins for three Hermes symbols (`agent.memory_provider.MemoryProvider`, `tools.registry.tool_error`,
`hermes_constants.get_hermes_home`); the repo is never modified.
Europe PMC/PubMed calls can time out intermittently: re-issue. Cross-references: **kg-memory** (retrieval, insights, diffusion operators), **visualization** (3D graph tab), and the design skills (use the graph to ground choices; cite PMIDs).
