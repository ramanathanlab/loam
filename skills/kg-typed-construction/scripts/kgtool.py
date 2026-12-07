#!/usr/bin/env python3
"""kgtool — Loam-facing CLI over architvasan/kg-memory-system (used as installed by setup.sh; never modified).

Both skills run on ONE checkout, branch protein-typed-kg (a superset of main); scripts/skill.json picks the role:
  "fork"      typed literature extraction, multi-graph, concepts, report            (skill kg-typed-construction)
  "original"  memory role: recall / prefetch / retrieve / propose / insight / cooccur (skill kg-memory)
Paths: checkout $LOAM_SOFTWARE_ROOT/kg-memory-system (override: $KG_MEMORY_SRC = its src/ dir), venv $LOAM_SOFTWARE_ROOT/kg-memory-system/.venv;
$LOAM_SOFTWARE_ROOT defaults to ~/.local/share/loam.

Both repos ship a Hermes MemoryProvider plugin whose tool logic lives in `handle_tool_call`. Loam agents have no native
tool calls (they run shell commands), so this wrapper loads the REAL plugin class with minimal stand-ins for the three Hermes
symbols it imports (`agent.memory_provider.MemoryProvider`, `tools.registry.tool_error`, `hermes_constants.get_hermes_home`) and dispatches the same tool names.
Added around that (never inside the repos):
  * a campaign graph home (KG_HOME, else <loam experiment root>/kg) holding graphs/<name>.jsonl, papers/ cache, audit.jsonl
  * explicit per-call --graph (the plugin's global "active graph" would be shared by concurrent validators)
  * file locking on every mutating call, an audit log of every call, full outputs saved under ./kg_outputs/ in the cwd
    (Loam only attests files inside the agent's run directory) and a truncated copy on stdout (Loam truncates stdout at 8 kB)
  * a VERBATIM-EVIDENCE check on kg_write_triples: the quote must occur in the fetched paper text (the fork only checks that
    some evidence string exists)
  * `extract` / `conceptualize`: optional LLM helpers (OpenAI-compatible endpoint from env) for volume work
  * `retrieve`: the original repo's diffusion operators (bfs / ppr / heat / hkpr / superheat), trust-weighted
usage:  kgtool.py [--graph NAME] [--home DIR] <tool> [--args JSON | --args-file FILE | @FILE]
"""

from __future__ import annotations
import argparse
import concurrent.futures as cf
import fcntl
import json
import os
import re
import sys
import time
import types
import urllib.request
import urllib.error
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent  # <skill>/scripts
SKILL_DIR = HERE.parent
CFG = json.loads(
    (HERE / "skill.json").read_text()
)  # {"impl": "fork"|"original", "branch": ...}
# Loam convention: software lives under $LOAM_SOFTWARE_ROOT (tool venvs at $LOAM_SOFTWARE_ROOT/<tool>/.venv). Outside the skills tree on purpose.
SOFTWARE_ROOT = Path(
    os.environ.get("LOAM_SOFTWARE_ROOT") or Path.home() / ".local" / "share" / "loam"
)
SRC_DIR = Path(
    os.environ.get("KG_MEMORY_SRC") or SOFTWARE_ROOT / "kg-memory-system" / "src"
)
ALIASES = {
    "graph": "kg_graph",
    "stats": "kg_stats",
    "fetch": "kg_fetch_papers",
    "write": "kg_write_triples",
    "concepts": "kg_typed_concepts",
    "split": "kg_split_concept",
    "frontier": "kg_hypothesis_frontier",
    "recall": "kg_recall",
    "report": "kg_report",
    "freeze": "kg_freeze",
    "delete": "kg_delete",
    "insight": "kg_emit_insight",
    "propose": "kg_propose_edges",
}
MUTATING = {
    "kg_graph",
    "kg_write_triples",
    "kg_typed_concepts",
    "kg_split_concept",
    "kg_delete",
    "kg_emit_insight",
    "kg_propose_edges",
    "kg_freeze",
}
NEEDS_GRAPH = {
    "kg_stats",
    "kg_fetch_papers",
    "kg_write_triples",
    "kg_typed_concepts",
    "kg_split_concept",
    "kg_hypothesis_frontier",
    "kg_recall",
    "kg_report",
    "kg_freeze",
    "kg_delete",
    "kg_emit_insight",
    "kg_propose_edges",
    "retrieve",
    "extract",
    "conceptualize",
    "prefetch",
    "build",
    "snapshot",
}  # vocab / paper need no graph
MAX_STDOUT = 6000


# ----------------------------------------------------------------------------- home / boot
def find_home(arg=None) -> Path:
    if arg:
        return Path(arg).expanduser().resolve()
    if os.environ.get("KG_HOME"):
        return Path(os.environ["KG_HOME"]).expanduser().resolve()
    p = Path.cwd().resolve()
    for q in [
        p,
        *p.parents,
    ]:  # a Loam experiment: <root>/{work,state}; agents run in <root>/work/<hid>/outputs/<run>
        if (q / "work").is_dir() and (q / "state").is_dir():
            return q / "kg"
    return Path.cwd().resolve() / "kg"  # not inside a Loam experiment: ./kg


def boot(impl, home):
    if not (SRC_DIR / "ragmosis" / "plugin" / "__init__.py").exists():
        raise SystemExit(
            json.dumps(
                {
                    "error": f"kg-memory-system checkout not found at {SRC_DIR}. Run {HERE}/setup.sh (clones branch {CFG['branch']} into $LOAM_SOFTWARE_ROOT) or set KG_MEMORY_SRC to its src/ directory."
                }
            )
        )
    sys.path.insert(0, str(SRC_DIR))
    hc = types.ModuleType("hermes_constants")
    hc.get_hermes_home = lambda: Path(home)  # only used to expand $HERMES_HOME in paths
    sys.modules["hermes_constants"] = hc
    agent = types.ModuleType("agent")
    mp = types.ModuleType("agent.memory_provider")

    class MemoryProvider:  # stand-in for the Hermes base class (the plugins only subclass it)
        pass

    mp.MemoryProvider = MemoryProvider
    tools = types.ModuleType("tools")
    reg = types.ModuleType("tools.registry")
    reg.tool_error = lambda msg, **kw: json.dumps({"error": str(msg)})
    sys.modules.update(
        {
            "agent": agent,
            "agent.memory_provider": mp,
            "tools": tools,
            "tools.registry": reg,
        }
    )
    import importlib

    return importlib.import_module("ragmosis.plugin")


class Ctx:
    def __init__(self, impl, graph, home):
        self.impl, self.graph_name, self.home = impl, graph, find_home(home)
        (self.home / "graphs").mkdir(parents=True, exist_ok=True)
        (self.home / "papers").mkdir(exist_ok=True)
        self.default = self.home / "graphs" / "_default.jsonl"
        self.P = boot(impl, self.home)
        self.prov = self.P.KGMemoryProvider(config={"triples_path": str(self.default)})
        self.prov.initialize("loam-kgtool")
        self.path = self.graph_path(graph) if graph else None
        if self.path:
            self.prov._path = self.path

    def graph_path(self, name):
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$", name or ""):
            raise SystemExit(
                json.dumps(
                    {
                        "error": f"invalid graph name {name!r} (letters, digits, . - _; max 64)"
                    }
                )
            )
        return self.home / "graphs" / f"{name}.jsonl"

    held = False

    def raw(self, tool, args):
        """Dispatch to the plugin. Mutating plugin tools take the graph lock only for the duration of the call (never across LLM/network waits)."""
        if tool in MUTATING and not self.held:
            with locked(self, self.graph_name or "graphs"):
                self.held = True
                try:
                    return json.loads(self.prov.handle_tool_call(tool, args))
                finally:
                    self.held = False
        return json.loads(self.prov.handle_tool_call(tool, args))


@contextmanager
def locked(ctx, name="graphs"):
    f = open(ctx.home / f".{name}.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


# ----------------------------------------------------------------------------- paper cache + evidence check
def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def cache_papers(ctx, recs):
    for r in recs:
        pid = str(r.get("pmid") or "")
        if pid:
            (ctx.home / "papers" / f"{pid}.json").write_text(
                json.dumps(
                    {
                        "pmid": pid,
                        "title": r.get("title", ""),
                        "text": r.get("text", ""),
                        **{k: v for k, v in r.items() if k not in ("text",)},
                    }
                )
            )


def paper_text(ctx, paper_id):
    m = re.search(r"(\d+)$", str(paper_id or ""))
    p = ctx.home / "papers" / f"{m.group(1)}.json" if m else None
    if p and p.exists():
        return json.loads(p.read_text()).get("text", "")
    return None


def ensure_paper_text(ctx, paper_id):
    """Cached abstract text for a PMID; fetch it on demand (PubMed uid search) when not cached. None if unobtainable."""
    t = paper_text(ctx, paper_id)
    if t is not None:
        return t
    m = re.fullmatch(r"(?:PMID:)?(\d+)", str(paper_id or "").strip())
    if not m:
        return None
    try:
        from ragmosis.construction import typed_live as tl

        recs, _ = tl.fetch_papers(f"{m.group(1)}[uid]", 1, exclude=set())
        recs = [r for r in recs if str(r.get("pmid")) == m.group(1)]
        if recs:
            cache_papers(ctx, recs)
            return recs[0].get("text", "")
    except Exception:
        pass
    return None


def verify_evidence(ctx, triples, default_pid="", allow_unverified=False):
    """Split triples into (ok, rejected). A quote must occur (normalised) in the text of its paper (fetched on demand).
    A triple whose paper text cannot be obtained is REJECTED unless allow_unverified is set (then it is flagged evidence_verified=False)."""
    ok, bad = [], []
    for t in triples or []:
        if not isinstance(t, dict):
            bad.append({"triple": t, "reason": "not an object"})
            continue
        pid = t.get("paper_id") or default_pid
        text = ensure_paper_text(ctx, pid)
        ev = _norm(t.get("evidence", ""))
        if text is None:
            if allow_unverified:
                ok.append(
                    {
                        **t,
                        "evidence_verified": False,
                        "evidence_check": "paper text unavailable (allow_unverified)",
                    }
                )
            else:
                bad.append(
                    {
                        "triple": t,
                        "reason": f"cannot obtain the text of {pid} to verify the quote (not a PubMed id, or it does not exist); pass allow_unverified=true only for sources you have read yourself",
                    }
                )
            continue
        if len(ev) < 12 or ev not in _norm(text):
            bad.append(
                {
                    "triple": t,
                    "reason": f"evidence is not a verbatim quote from {pid} (copy the exact span from the abstract text)",
                }
            )
            continue
        ok.append({**t, "evidence_verified": True})
    return ok, bad


# ----------------------------------------------------------------------------- LLM helper
def llm(messages, max_tokens=12000, retries=5):
    base = os.environ.get(
        "KG_LLM_BASE_URL",
        "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
    ).rstrip("/")
    model = os.environ.get("KG_LLM_MODEL", "nemotron-35-super-vl")
    key = os.environ.get(os.environ.get("KG_LLM_API_KEY_ENV", "LOAM_API_KEY"), "none")
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.1,
        }
    ).encode()
    err = ""
    for k in range(retries):
        try:
            req = urllib.request.Request(
                base + "/chat/completions",
                body,
                {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            d = json.load(urllib.request.urlopen(req, timeout=420))
            c = (d["choices"][0]["message"].get("content") or "").strip()
            if c:
                return c
            max_tokens = min(
                max_tokens * 2, 32000
            )  # reasoning model spent the budget thinking: retry larger
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            KeyError,
        ) as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(8 * (k + 1))
    raise RuntimeError(
        f"LLM call failed after {retries} tries; last error: {err or 'empty content (reasoning exhausted max_tokens)'}"
    )


def json_array(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    a, b = text.find("["), text.rfind("]")
    if a < 0 or b < a:
        return []
    try:
        return json.loads(text[a : b + 1])
    except json.JSONDecodeError:
        return []


# ----------------------------------------------------------------------------- tools
def t_fetch(ctx, args):
    r = ctx.raw("kg_fetch_papers", args)
    cache_papers(ctx, r.get("papers", []))
    return r


def compact(tool, res, saved):
    """Short stdout view (Loam truncates run_shell output at 8 kB); the full result is always in `saved`."""
    if tool == "kg_fetch_papers" and isinstance(res, dict) and "papers" in res:
        out = {k: v for k, v in res.items() if k not in ("papers", "extraction_prompt")}
        out["papers"] = [
            {
                "pmid": r.get("pmid"),
                "title": (r.get("title") or "")[:140],
                "chars": len(r.get("text", "")),
                "abstract_start": (r.get("text") or "")[:220].replace("\n", " "),
            }
            for r in res["papers"]
        ]
        out["how_to_extract"] = (
            'either `kgtool.py --graph G extract \'{"from": "'
            + str(saved)
            + "\"}'` (LLM drafts triples, quotes are verified against the abstracts) "
            'or read each abstract with `kgtool.py paper \'{"pmid": "<id>"}\'`, author triples yourself (relations: `kgtool.py vocab`) and submit with `write`'
        )
        return out
    return None


def t_build(ctx, args):
    """Resumable literature-extraction driver. The AGENT supplies the plan (queries chosen from the campaign question); this runs
    fetch -> LLM extract -> verbatim-checked write per query, then concept assignment. Stops at max_seconds so one shell call stays
    inside Loam's tool timeout; call again with the same plan to continue (finished queries are skipped via the query log)."""
    t0 = time.time()
    budget = float(args.get("max_seconds", 780))
    done_q = {}
    qlog = ctx.path.with_name(f"{ctx.path.stem}.queries.done.json")
    if qlog.exists():
        done_q = json.loads(qlog.read_text())
    plan = args.get("queries", [])
    rows = []
    ctxt = args.get("context", "")
    ipf = ctx.path.with_name(f"{ctx.path.stem}.queries.inprogress.json")

    def claim(key):
        """Atomically mark a query in progress so a concurrent build (another hypothesis) skips it instead of duplicating the work."""
        with locked(ctx, (ctx.graph_name or "g") + ".claims"):
            ip = json.loads(ipf.read_text()) if ipf.exists() else {}
            fresh = {k: v for k, v in ip.items() if time.time() - v < 1500}
            if key in fresh:
                return False
            fresh[key] = time.time()
            ipf.write_text(json.dumps(fresh))
            return True

    for q in plan:
        key = q["query"]
        if qlog.exists():
            done_q = json.loads(
                qlog.read_text()
            )  # another build may have finished it meanwhile
        if key in done_q and not args.get("redo"):
            rows.append({"query": key, "skipped": "already done", **done_q[key]})
            continue
        if not claim(key) and not args.get("redo"):
            rows.append(
                {
                    "query": key,
                    "skipped": "in progress in another build (not duplicated)",
                }
            )
            continue
        if time.time() - t0 > budget:
            rows.append({"query": key, "skipped": "time budget; call build again"})
            continue
        f = ctx.raw(
            "kg_fetch_papers",
            {
                "query": key,
                "limit": int(q.get("limit", 8)),
                "family": q.get("family", ""),
                **({"target": q["target"]} if q.get("target") else {}),
            },
        )
        cache_papers(ctx, f.get("papers", []))
        if not f.get("papers"):
            rec = {"fetched": 0, "note": f.get("note", "no new papers")}
            rows.append({"query": key, **rec})
            done_q[key] = rec
            continue
        ex = t_extract(
            ctx,
            {
                "papers": f["papers"],
                "context": ctxt,
                "field": args.get("field"),
                "concurrency": args.get("concurrency", 3),
            },
        )
        rec = {
            "fetched": len(f["papers"]),
            "drafted": ex["triples_drafted"],
            "written": ex["write"].get("written"),
            "verbatim_rejects": ex["write"].get("verbatim_rejects"),
        }
        rows.append({"query": key, "family": q.get("family"), **rec})
        done_q[key] = rec
        with locked(ctx, (ctx.graph_name or "g") + ".claims"):
            cur = json.loads(qlog.read_text()) if qlog.exists() else {}
            cur.update({key: rec})
            qlog.write_text(json.dumps(cur))
            done_q = cur
    left = [r for r in rows if r.get("skipped", "").startswith("time")]
    out = {
        "queries": rows,
        "remaining_queries": len(left),
        "elapsed_s": round(time.time() - t0),
    }
    if not left and args.get("conceptualize", True) and time.time() - t0 < budget + 400:
        c = t_conceptualize(
            ctx, {"context": ctxt, "field": args.get("field"), "max_rounds": 10}
        )
        out["concepts"] = {
            "written": c["edges_written"],
            "remaining_unconceptualized": c["remaining_unconceptualized"],
            "connectivity": c["connectivity"],
            "must_split": c["must_split"],
        }
    st = ctx.raw("kg_stats", {})
    out["stats"] = st
    return out


def t_stats(ctx):
    """Plugin stats plus connectivity / relation / stance / concept-coverage numbers, so one saved file attests everything a claim about the graph needs."""
    from ragmosis.construction import typed_live as tl

    base = ctx.raw("kg_stats", {})
    rel = tl.relation_summary(ctx.path)
    conn = tl.connectivity(ctx.path)
    concepts = ctx.raw("kg_typed_concepts", {}) if ctx.path.exists() else {}
    qf = ctx.path.with_name(f"{ctx.path.stem}.queries.done.json")
    return {
        **base,
        "connectivity": conn,
        "relations": rel.get("relations"),
        "stances": rel.get("stances"),
        "low_information_pct": rel.get("low_information_pct"),
        "entities_not_yet_conceptualized": len(
            concepts.get("entities_not_yet_conceptualized", [])
        ),
        "concept_count": len(concepts.get("existing_concepts", [])),
        "must_split": concepts.get("must_split"),
        "queries_completed": len(json.loads(qf.read_text())) if qf.exists() else 0,
        "evidence_verified_edges": sum(
            1
            for line in ctx.path.read_text().splitlines()
            if line.strip() and json.loads(line).get("evidence_verified") is True
        ),
    }


def t_snapshot(ctx, args):
    """Copy the store + a stats file into ./kg_outputs so a reviewer can verify claims about the graph from inside the run directory."""
    outdir = Path.cwd() / "kg_outputs"
    outdir.mkdir(exist_ok=True)
    dst = outdir / f"{ctx.graph_name}.snapshot.jsonl"
    dst.write_bytes(ctx.path.read_bytes())
    info = {
        "graph": ctx.graph_name,
        "snapshot": str(dst),
        "stats": ctx.raw("kg_stats", {}),
    }
    if ctx.impl == "fork":
        from ragmosis.construction import typed_live as tl

        info.update(
            {
                "connectivity": tl.connectivity(ctx.path),
                "relations": tl.relation_summary(ctx.path),
                "concept_fanout": tl.concept_fanout(ctx.path)["concepts"][:30],
            }
        )
        qf = ctx.path.with_name("query_log.json")
        if qf.exists():
            info["query_log_entries"] = (
                len(json.loads(qf.read_text())) if qf.read_text().strip() else 0
            )
    (outdir / f"{ctx.graph_name}.stats.json").write_text(
        json.dumps(info, indent=1, default=str)
    )
    return info


def t_vocab(ctx, args):
    from ragmosis.construction.bio_relations import describe, RELATIONS, STANCES

    return {
        "relations": sorted(RELATIONS),
        "stances": list(STANCES),
        "definitions": describe(),
    }


def t_paper(ctx, args):
    pid = str(args.get("pmid", ""))
    p = ctx.home / "papers" / f"{pid}.json"
    return (
        json.loads(p.read_text())
        if p.exists()
        else {"error": f"PMID {pid} not in the paper cache (fetch it first)"}
    )


def t_write(ctx, args):
    ok, bad = verify_evidence(
        ctx,
        args.get("triples"),
        args.get("paper_id", ""),
        bool(args.get("allow_unverified")),
    )
    a = {k: v for k, v in args.items() if k != "allow_unverified"}
    a["triples"] = ok
    r = (
        ctx.raw("kg_write_triples", a)
        if ok
        else {
            "written": 0,
            "accepted": 0,
            "rejected": [],
            "note": "no triple passed the verbatim-evidence check",
        }
    )
    r["rejected"] = (r.get("rejected") or []) + bad
    r["verbatim_rejects"] = len(bad)
    return r


def t_extract(ctx, args):
    """LLM-draft typed triples for every paper in a saved fetch result, verify the quotes, write through the gate."""
    from ragmosis.construction import typed_live as tl

    recs = (
        args["papers"]
        if args.get("papers")
        else json.loads(Path(args["from"]).read_text()).get("papers", [])
    )
    field = args.get("field") or ctx.graph_name
    ctx_note = args.get("context", "")

    def one(rec):
        pid = f"PMID:{rec.get('pmid')}"
        prompt = tl.build_prompt([rec], int(args.get("max_chars", 6000)))
        if ctx_note:
            prompt = (
                f"Campaign context (extract only what is relevant to it, but still every stated relation of this paper that matters): {ctx_note}\n\n"
                + prompt
            )
        try:
            arr = json_array(
                llm(
                    [{"role": "user", "content": prompt}],
                    int(args.get("max_tokens", 12000)),
                )
            )
        except Exception as e:
            return pid, [], f"LLM failure: {e}"
        for t in arr:
            if isinstance(t, dict):
                t.setdefault("paper_id", pid)
        return pid, arr, ""

    per, drafted = [], []
    with cf.ThreadPoolExecutor(int(args.get("concurrency", 3))) as ex:
        for pid, arr, err in ex.map(one, recs):
            per.append({"paper_id": pid, "drafted": len(arr), "error": err})
            drafted += arr
    res = t_write(ctx, {"triples": drafted, "field": field})
    return {
        "papers": len(recs),
        "triples_drafted": len(drafted),
        "per_paper": per,
        "write": {
            k: res.get(k)
            for k in (
                "written",
                "duplicates",
                "accepted",
                "verbatim_rejects",
                "skipped",
            )
        },
        "rejected_reasons": sorted({r["reason"][:90] for r in res.get("rejected", [])})[
            :8
        ],
        "connectivity": res.get("connectivity"),
        "relations_in_store": res.get("relations_in_store"),
        "stances": res.get("stances"),
        "low_information_pct": res.get("low_information_pct"),
        "model": os.environ.get("KG_LLM_MODEL", "nemotron-35-super-vl"),
    }


def t_conceptualize(ctx, args):
    """Attach un-conceptualized entities to shared is_a concepts (LLM judgment), splitting over-full concepts. Bounded loop."""
    context = args.get("context", "the campaign's research question")
    field = args.get("field") or ctx.graph_name
    log = []
    for it in range(int(args.get("max_rounds", 14))):
        try:
            if _conceptualize_round(ctx, args, context, field, log):
                break
        except Exception as e:  # keep the progress already written; report and stop instead of losing the run
            log.append({"round": it, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            break
    final = ctx.raw("kg_typed_concepts", {})
    return {
        "edges_written": sum(r.get("written", 0) or 0 for r in log),
        "rounds": log,
        "remaining_unconceptualized": len(
            final.get("entities_not_yet_conceptualized", [])
        ),
        "connectivity": final.get("connectivity"),
        "concept_fanout": final.get("concept_fanout"),
        "must_split": final.get("must_split"),
    }


def _conceptualize_round(ctx, args, context, field, log):
    """One round; returns True when nothing is left to do."""
    if True:
        st = ctx.raw("kg_typed_concepts", {})
        if st.get("must_split"):
            c = st["must_split"][0]["concept"]
            mem = ctx.raw("kg_split_concept", {"concept": c})
            prompt = (
                f"Campaign: {context}\nThe concept '{c}' holds {mem['entities']} entities (cap {mem['cap']}). Group EVERY member into 2-4 narrower concepts "
                f"that preserve distinctions relevant to the campaign. Output ONLY JSON: an object {{new_concept_name: [entities]}} covering each member exactly once.\nMembers: {json.dumps(mem['members'])}"
            )
            txt = llm([{"role": "user", "content": prompt}], 8000)
            a, b = txt.find("{"), txt.rfind("}")
            try:
                mapping = json.loads(txt[a : b + 1])
            except Exception:
                log.append({"split": c, "error": "unparseable"})
                return True
            r = ctx.raw(
                "kg_split_concept", {"concept": c, "mapping": mapping, "field": field}
            )
            log.append(
                {
                    "split": c,
                    "into": list(mapping),
                    "unassigned": r.get("unassigned_members"),
                }
            )
            return False
        todo = st.get("entities_not_yet_conceptualized", [])
        if not todo:
            return True
        batch = todo[: int(args.get("batch", 40))]
        existing = [
            f"{c['concept']} ({c['used_by']})" for c in st.get("existing_concepts", [])
        ]
        full = [
            c["concept"]
            for c in st.get("concept_fanout", [])
            if c["entities"] >= st.get("fanout_cap", 20) - 1
        ]
        prompt = (
            f"Campaign: {context}\nAssign each entity to an INTERMEDIATE concept (specific class) and a BROAD concept (field-level class) so entities from "
            f"different papers meet at shared concepts. REUSE existing concepts whenever they fit (fewer, broader reuse is the goal); mint a new one only if none fit. "
            f"Never use a concept in this FULL list: {full}. Keep each concept to at most {st.get('fanout_cap', 20)} entities. Concept names must be 2-5 word noun phrases.\n"
            f"Existing concepts: {existing[:80]}\nEntities: {json.dumps(batch)}\n"
            f'Output ONLY a JSON array: [{{"entity": "...", "intermediate": "...", "broad": "..."}}]'
        )
        arr = json_array(llm([{"role": "user", "content": prompt}], 12000))
        arr = [
            a
            for a in arr
            if isinstance(a, dict)
            and a.get("entity") in batch
            and a.get("intermediate")
            and a.get("broad")
        ]
        if not arr:
            log.append({"error": "no usable assignments"})
            return True
        r = ctx.raw("kg_typed_concepts", {"assignments": arr, "field": field})
        log.append(
            {
                "assigned": len(arr),
                "written": r.get("written"),
                "blocked": [b["concept"] for b in r.get("blocked", [])],
                "largest_component_pct": (r.get("connectivity") or {}).get(
                    "largest_component_pct"
                ),
            }
        )
        return False


def t_retrieve(ctx, args):
    """Original repo's diffusion operators on the graph (trust-weighted). operator: bfs|ppr|heat|hkpr|superheat|all."""
    import importlib

    dr = importlib.import_module("ragmosis.retrieval.diffusion_retrieval")
    G, ev = dr.load_graph(str(ctx.path), trust_weight=args.get("trust_weight", True))
    adj = {n: 1 for n in G.nodes}
    seeds = []
    for s in args.get("seeds") or [args.get("query", "")]:
        seeds += ctx.P._match_nodes(s, adj)[: int(args.get("max_seed_matches", 2))]
    seeds = list(dict.fromkeys(seeds))
    if not seeds:
        return {
            "error": "no graph node matched the seeds",
            "sample_nodes": list(G.nodes)[:15],
            "nodes": G.number_of_nodes(),
        }
    ops = (
        list(dr.OPERATORS)
        if args.get("operator", "heat") == "all"
        else [args.get("operator", "heat")]
    )
    out = {
        "graph": ctx.graph_name,
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "seeds": seeds,
        "results": {},
    }
    for op in ops:
        r = dr.retrieve(
            G,
            ev,
            seeds,
            op,
            topk=int(args.get("topk", 15)),
            **(args.get("params") or {}),
        )
        out["results"][op] = {
            "ranked_nodes": [[n, round(s, 5)] for n, s in r["ranked_nodes"]],
            "hop_stats": r["hop_stats"],
            "facts": r["facts"][: int(args.get("max_facts", 12))],
        }
    return out


def t_cooccur(ctx, args):
    """Original repo: Europe PMC AND-query co-mention count for two terms (the evidence behind a bridge edge)."""
    import importlib

    ls = importlib.import_module("ragmosis.construction.litsources")
    a, b = args["a"], args["b"]
    res = ls.corroborate(a, b, providers=args.get("providers") or ["europepmc"])
    return {
        "a": a,
        "b": b,
        "results": res,
        "note": "count = papers in Europe PMC matching BOTH terms (AND query); the original repo requires >=3 before writing a co-mention edge",
    }


def t_original_write(ctx, tool, args):
    """Original repo's gated write path (kg_write) and insight encoder (kg_insight)."""
    import importlib

    kw = importlib.import_module("ragmosis.construction.kg_write")
    if tool == "kg_propose_edges":
        edges = [
            {
                "field": ctx.graph_name,
                "validation_level": 1,
                "validation_label": "llm-plausible",
                "derived_by": "agent",
                **e,
            }
            for e in args.get("edges", [])
        ]
        r = kw.write_edges(edges, path=ctx.path, verify=False, skip_bad=True)
        r.pop("_edges", None)
        return r
    ki = importlib.import_module("ragmosis.construction.kg_insight")
    r = ki.emit(
        args["claim"],
        args["asserts"],
        derived_from=args.get("derived_from"),
        used_knowledge=args.get("used_knowledge"),
        confidence=args.get("confidence", "plausible"),
        evidence=args.get("evidence", ""),
        suggested_validator=args.get("suggested_validator"),
        field=args.get("field", "insight-method"),
        write=False,
        verify=False,
    )
    edges = r.get("_edges") or r.get("edges") or []
    w = (
        kw.write_edges(edges, path=ctx.path, verify=False, skip_bad=True)
        if edges
        else {"written": 0}
    )
    w.pop("_edges", None)
    r.pop("_edges", None)
    return {**{k: v for k, v in r.items() if k != "edges"}, "gate": w}


def t_graph(ctx, args):
    act = (args.get("action") or "list").lower()
    if (
        act == "ensure"
    ):  # create-or-reuse: lets several validators share ONE campaign graph safely
        name = args.get("name")
        p = ctx.graph_path(name)
        if p.exists():
            return {
                "graph": name,
                "path": str(p),
                "existed": True,
                "edges": sum(1 for line in p.read_text().splitlines() if line.strip()),
            }
        p.write_text("")
        return {"graph": name, "path": str(p), "existed": False, "edges": 0}
    if act == "list":
        d = ctx.home / "graphs"
        rows = []
        for f in sorted(d.glob("*.jsonl")):
            if f.name.startswith("_") or any(
                x in f.name for x in (".frozen-", ".quarantine", ".bak.")
            ):
                continue
            rows.append(
                {
                    "name": f.stem,
                    "edges": sum(1 for line in f.read_text().splitlines() if line.strip()),
                    "modified": time.strftime(
                        "%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime)
                    ),
                }
            )
        return {"graphs": rows, "dir": str(d)}
    if act == "create":
        p = ctx.graph_path(args.get("name"))
        if p.exists():
            return {
                "error": f"graph {args.get('name')!r} exists; use action=ensure or pick another name"
            }
        p.write_text("")
        return {"created": args.get("name"), "path": str(p), "edges": 0}
    return {
        "error": "action must be list|create|ensure (pass --graph NAME on every later call instead of 'use')"
    }


def dispatch(ctx, tool, args):
    if ctx.impl == "original" and tool in ("kg_propose_edges", "kg_emit_insight"):
        return t_original_write(ctx, tool, args)
    if tool == "cooccur":
        return t_cooccur(ctx, args)
    if tool == "kg_graph":
        return t_graph(ctx, args)
    if tool == "kg_fetch_papers":
        return t_fetch(ctx, {"limit": 8, **args})
    if tool == "kg_write_triples":
        return t_write(ctx, args)
    if tool == "extract":
        return t_extract(ctx, args)
    if tool == "conceptualize":
        return t_conceptualize(ctx, args)
    if tool == "retrieve":
        return t_retrieve(ctx, args)
    if tool == "vocab":
        return t_vocab(ctx, args)
    if tool == "build":
        return t_build(ctx, args)
    if tool == "snapshot":
        return t_snapshot(ctx, args)
    if tool == "paper":
        return t_paper(ctx, args)
    if tool == "prefetch":
        return {"context": ctx.prov.prefetch(args.get("query", ""))}
    if tool == "kg_stats" and ctx.impl == "fork":
        return t_stats(ctx)
    return ctx.raw(tool, args)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--impl", default=CFG["impl"], choices=["fork", "original"])
    ap.add_argument("--graph")
    ap.add_argument("--home")
    ap.add_argument("--args")
    ap.add_argument("--args-file")
    ap.add_argument("--max-chars", type=int, default=MAX_STDOUT)
    ap.add_argument("tool")
    ap.add_argument("rest", nargs="*")
    ns = ap.parse_args()
    tool = ALIASES.get(ns.tool, ns.tool)
    raw = ns.args or (Path(ns.args_file).read_text() if ns.args_file else None)
    for r in ns.rest:
        if r.startswith("@"):
            raw = Path(r[1:]).read_text()
        elif raw is None:
            raw = r
    args = json.loads(raw) if raw else {}
    graph = ns.graph or args.pop("graph", None) or os.environ.get("KG_GRAPH")
    if tool == "kg_graph" and args.get("name") and not graph:
        graph = None
    if ns.impl != CFG["impl"]:
        raise SystemExit(
            json.dumps(
                {
                    "error": f"this skill runs the '{CFG['impl']}' flavour (branch {CFG['branch']}); install the other skill for '{ns.impl}'"
                }
            )
        )
    ctx = Ctx(ns.impl, graph if tool != "kg_graph" else None, ns.home)
    if tool in NEEDS_GRAPH and not ctx.path:
        print(
            json.dumps(
                {
                    "error": 'no graph selected: pass --graph NAME (list with: kgtool.py graph \'{"action":"list"}\')'
                }
            )
        )
        sys.exit(2)
    if (
        ctx.path
        and tool
        not in (
            "kg_stats",
            "kg_recall",
            "retrieve",
            "prefetch",
            "kg_report",
            "kg_hypothesis_frontier",
        )
        and not ctx.path.exists()
    ):
        print(
            json.dumps(
                {
                    "error": f'graph {ns.graph!r} does not exist: create it first with kgtool.py graph \'{{"action":"ensure","name":"{graph}"}}\''
                }
            )
        )
        sys.exit(2)
    t0 = time.time()
    try:
        if tool in (
            "kg_graph",
            "kg_write_triples",
            "kg_propose_edges",
            "kg_emit_insight",
            "kg_delete",
            "kg_freeze",
            "kg_split_concept",
            "kg_typed_concepts",
        ):
            with locked(
                ctx, graph or "graphs"
            ):  # short direct mutations: lock the whole command
                ctx.held = True
                res = dispatch(ctx, tool, args)
        else:  # extract / build / conceptualize: locks are taken per write inside raw()
            res = dispatch(ctx, tool, args)
    except SystemExit:
        raise
    except Exception as e:
        res = {"error": f"{type(e).__name__}: {e}"}
    # full output to ./kg_outputs (inside the agent's run directory), truncated copy to stdout
    outdir = Path.cwd() / "kg_outputs"
    outdir.mkdir(exist_ok=True)
    fn = outdir / f"{time.strftime('%H%M%S')}_{tool}_{ctx.impl}.json"
    full = json.dumps(res, ensure_ascii=False, indent=1)
    fn.write_text(full)
    short = compact(tool, res, fn)
    summary = (
        short
        or {
            k: (
                v
                if not isinstance(v, (list, dict)) or len(json.dumps(v)) < 400
                else f"<{type(v).__name__} len {len(v)}>"
            )
            for k, v in res.items()
        }
        if isinstance(res, dict)
        else {"result": res}
    )
    try:
        with open(ctx.home / "audit.jsonl", "a") as a:
            fcntl.flock(a, fcntl.LOCK_EX)
            a.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "impl": ctx.impl,
                        "tool": tool,
                        "graph": graph,
                        "cwd": str(Path.cwd()),
                        "seconds": round(time.time() - t0, 2),
                        "args": {
                            k: (
                                v
                                if len(json.dumps(v)) < 300
                                else f"<{len(json.dumps(v))} chars>"
                            )
                            for k, v in args.items()
                        },
                        "summary": summary,
                        "saved": str(fn),
                    },
                    default=str,
                )
                + "\n"
            )
    except OSError:
        pass
    out = (
        json.dumps(short, ensure_ascii=False, indent=1)
        if short
        else (
            full
            if len(full) <= ns.max_chars
            else json.dumps(summary, ensure_ascii=False, indent=1)[: ns.max_chars]
        )
    )
    print(out + f"\n[full output ({len(full)} chars) saved to {fn}]")


if __name__ == "__main__":
    main()
