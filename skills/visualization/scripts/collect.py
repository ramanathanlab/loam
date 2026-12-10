"""Collect everything the dashboard shows from a Loam experiment directory (state/, work/, run*.log, optional kg/): real artifacts only.
Usually called by build_dashboard.py. usage: collect.py <experiment_dir> <out_json>"""

import os
import sys
import re
import json
import glob
import gzip
import csv
import datetime as dt
import numpy as np
import biotite.structure as bs
import biotite.structure.io.pdbx as pdbx
import biotite.structure.io.pdb as pdb
import mdtraj as md

import _paths

EXCLUDE = {
    "visualizations",
    "dashboard",
    "__pycache__",
}  # directory names never treated as campaign evidence
SKILLS = ["diffusion", "inverse-folding", "folding", "md-simulation"]


def ok(p, root):
    return not (set(os.path.relpath(p, root).split(os.sep)) & EXCLUDE)


def epoch_iso(s):
    return dt.datetime.fromisoformat(s).timestamp()


def j(p):
    return json.load(open(p))


def load_atoms(path):
    fh = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
    if ".cif" in path:
        a = pdbx.get_structure(
            pdbx.CIFFile.read(fh),
            model=1,
            include_bonds=False,
            extra_fields=["b_factor"],
        )
    else:
        a = pdb.PDBFile.read(fh).get_structure(model=1, extra_fields=["b_factor"])
    return a[(a.element != "H") & bs.filter_amino_acids(a)]


# Tool names are read off the path, never assumed: a dashboard that labels a Chai-1
# fold "ESMFold2" is worse than one that says "folded complex". Longest match wins so
# "rfd4" does not shadow "rfdiffusion3".
STRUCTURE_TOOLS = (
    "rfdiffusion3", "rfd4-proteina", "proteina", "esmfold2", "protenix",
    "boltz", "chai-1", "chai", "rfd4", "proteinmpnn",
)


def structure_kind(path, default):
    """Label a structure by the tool whose name appears in its path; else stay generic."""
    hay = str(path).lower()
    hits = [t for t in STRUCTURE_TOOLS if t in hay]
    if not hits:
        return default
    return f"{max(hits, key=len)} {default}"


def to_pdb_text(a):
    import io

    f = pdb.PDBFile()
    pdb.set_structure(f, a)
    s = io.StringIO()
    f.write(s)
    return s.getvalue()


def interface(a, binder, cutoff=4.5):
    """binder residue ids with a heavy atom within cutoff of the other chain(s); and counts."""
    b = a[a.chain_id == binder]
    t = a[a.chain_id != binder]
    if not len(b) or not len(t):
        return [], []
    cl = bs.CellList(t, cutoff)
    hit_b, hit_t = set(), set()
    for i, c in enumerate(b.coord):
        idx = cl.get_atoms(c, cutoff)
        if len(idx):
            hit_b.add(int(b.res_id[i]))
            hit_t.update(int(x) for x in t.res_id[idx])
    return sorted(hit_b), sorted(hit_t)


FORK_SRC = str(_paths.KG_SRC)
KG_TOOLS_CONSTRUCTION = {
    "kg_fetch_papers",
    "kg_write_triples",
    "kg_typed_concepts",
    "kg_split_concept",
    "kg_hypothesis_frontier",
    "extract",
    "conceptualize",
    "build",
    "snapshot",
    "kg_report",
    "kg_graph",
    "kg_freeze",
    "kg_delete",
}


def collect_kg(root):
    """Knowledge-graph data for the dashboard: per-graph stats/edges/concepts and the audit log of KG tool calls per run."""
    kd = f"{root}/kg"
    if not os.path.isdir(f"{kd}/graphs"):
        return None
    if FORK_SRC not in sys.path:
        sys.path.insert(0, FORK_SRC)
    try:
        from ragmosis.construction import kg_visualize as kv, typed_live as tl
    except ImportError:
        print(
            f"[collect] <experiment>/kg exists but kg-memory-system was not found at {FORK_SRC}: skipping the Knowledge graph tab (run the kg skills' setup.sh or set KG_MEMORY_SRC)",
            file=sys.stderr,
        )
        return None
    graphs = []
    for f in sorted(glob.glob(f"{kd}/graphs/*.jsonl")):
        n = os.path.basename(f)
        if n.startswith("_") or any(
            x in n for x in (".frozen-", ".quarantine", ".bak.")
        ):
            continue
        rows = kv.load_triples(f)
        if not rows:
            continue
        summ = kv.summarize(f, top=15)
        rel = tl.relation_summary(f)
        conn = tl.connectivity(f)
        fan = tl.concept_fanout(f)
        titles = {}
        for pid in {str(r.get("paper_id", "")) for r in rows}:
            m = re.search(r"(\d+)$", pid)
            pf = f"{kd}/papers/{m.group(1)}.json" if m else None
            if pf and os.path.exists(pf):
                titles[pid] = json.load(open(pf)).get("title", "")
        lit = [
            r
            for r in rows
            if r.get("relation") != "is_a"
            and not str(r.get("head", "")).startswith(("insight::", "claim::"))
        ]
        lit.sort(
            key=lambda r: (
                -int(r.get("validation_level", 0)),
                r.get("stance") != "refutes",
            )
        )
        top = [
            {
                "head": r["head"],
                "relation": r["relation"],
                "tail": r["tail"],
                "stance": r.get("stance", ""),
                "paper_id": r.get("paper_id", ""),
                "title": titles.get(str(r.get("paper_id", "")), ""),
                "evidence": str(r.get("evidence", ""))[:260],
                "level": int(r.get("validation_level", 0)),
                "verified": r.get("evidence_verified"),
            }
            for r in lit[:140]
        ]
        pc = {}
        for r in lit:
            pc[r.get("paper_id", "")] = pc.get(r.get("paper_id", ""), 0) + 1
        papers = sorted(
            (
                {"paper_id": k, "edges": v, "title": titles.get(k, "")}
                for k, v in pc.items()
            ),
            key=lambda x: -x["edges"],
        )[:40]
        graphs.append(
            {
                "name": n[:-6],
                "edges": len(rows),
                "nodes": summ["nodes"],
                "papers": summ.get("papers", len(pc)),
                "components": summ["components"],
                "trust": summ["trust"],
                "relations": rel.get("relations", {}),
                "stances": rel.get("stances", {}),
                "low_information_pct": rel.get("low_information_pct"),
                "connectivity": conn,
                "fanout": fan["concepts"][:24],
                "fanout_cap": fan["cap"],
                "hubs": summ["top_hubs"][:10],
                "top_edges": top,
                "papers_top": papers,
                "insights": summ.get("insights", 0),
                "evidence_verified": sum(
                    1 for r in rows if r.get("evidence_verified") is True
                ),
                "evidence_unchecked": sum(
                    1 for r in rows if r.get("evidence_verified") is False
                ),
            }
        )
    audit = []
    ap = f"{kd}/audit.jsonl"
    if os.path.exists(ap):
        for line in open(ap):
            try:
                a = json.loads(line)
            except ValueError:
                continue
            m = re.search(r"/work/([0-9a-f-]{36})/outputs/([^/]+)", a.get("cwd", ""))
            audit.append(
                {
                    "t": a["ts"],
                    "impl": a.get("impl"),
                    "tool": a.get("tool"),
                    "graph": a.get("graph"),
                    "seconds": a.get("seconds"),
                    "hid": m.group(1) if m else None,
                    "run": m.group(2) if m else None,
                    "args": str(a.get("args", ""))[:160],
                    "summary": str(a.get("summary", ""))[:220],
                }
            )
    return {"graphs": graphs, "audit": audit}


def collect(root, outjson):
    root = os.path.abspath(root)
    D = {"root": root}
    # ---------------- jnana / tournament
    # A campaign dir with no tournament state has no hypotheses recorded yet: skip the
    # section rather than killing the whole collect (cf. collect_kg, which returns None).
    jnp = f"{root}/state/jnana.json"
    hyps = j(jnp)["hypotheses"] if os.path.exists(jnp) else []
    validated = {os.path.basename(p) for p in glob.glob(f"{root}/state/hypotheses/*")}
    rounds = []
    for p in sorted(glob.glob(f"{root}/state/rounds/round-*.json")):
        r = j(p)
        rounds.append(r)
    thread_round = {}
    for r in rounds:
        for t in r["threads"]:
            thread_round[t["hypothesis"]["id"]] = r["round"]
    H = []
    for h in hyps:
        hid = h["hypothesis_id"]
        H.append(
            {
                "id": hid,
                "short": hid[:6],
                "summary": h.get("summary", ""),
                "content": h.get("content", ""),
                "agent": h.get("agent_id"),
                "created": float(h["created_at"]),
                "elo": round(float(h["elo_rating"]), 1),
                "wins": int(h.get("tournament_wins", 0)),
                "losses": int(h.get("tournament_losses", 0)),
                "validated": hid in validated,
                "round": thread_round.get(hid),
            }
        )
    seen = {}
    for h in hyps:
        for m in h.get("tournament_matches", []):
            seen[m["match_id"]] = m
    M = []
    for mid in sorted(seen, key=float):
        m = seen[mid]
        M.append(
            {
                "t": float(mid),
                "a": m["hypothesis1_id"],
                "b": m["hypothesis2_id"],
                "winner": {
                    "A": "A",
                    "HYPOTHESIS A": "A",
                    "B": "B",
                    "HYPOTHESIS B": "B",
                }.get(str(m.get("overall_winner")).strip().upper(), "tie"),
                "reasoning": m.get("reasoning", ""),
                "adv": m.get("winner_key_advantages", []),
                "weak": m.get("loser_key_weaknesses", []),
                "criteria": [
                    {
                        "criterion": c.get("criterion"),
                        "winner": c.get("winner"),
                        "a": c.get("hypothesis_a_strengths"),
                        "b": c.get("hypothesis_b_strengths"),
                    }
                    for c in (m.get("criteria_comparison") or [])
                ],
            }
        )
    D["hypotheses"], D["matches"] = H, M
    # ---------------- rounds / threads / reviews / claims
    R = []
    for r in rounds:
        threads = []
        for t in r["threads"]:
            rep = t.get("report") or {}
            rv = t.get("review") or {}
            acc_text = {a["claim"] for a in t.get("accepted", [])}
            verdicts = {v["index"]: v for v in rv.get("verdicts", [])}
            claims = []
            for i, c in enumerate(rep.get("claims", [])):
                v = verdicts.get(i, {})
                status = (
                    "ledger"
                    if c["claim"] in acc_text
                    else (
                        "dropped"
                        if v.get("verdict") == "accepted"
                        else (v.get("verdict") or "unreviewed")
                    )
                )
                claims.append(
                    {
                        "i": i,
                        "stance": c.get("stance"),
                        "claim": c["claim"],
                        "source": c.get("source"),
                        "verdict": v.get("verdict"),
                        "verification": v.get("verification"),
                        "checked": v.get("checked"),
                        "status": status,
                    }
                )
            threads.append(
                {
                    "hid": t["hypothesis"]["id"],
                    "outcome": rep.get("outcome"),
                    "score": rep.get("evidence_score"),
                    "next_step": rep.get("next_step"),
                    "ledger_text": rep.get("ledger"),
                    "claims": claims,
                    "error": t.get("error"),
                    "codes": [
                        {
                            "run_id": c["run_id"],
                            "status": c["status"],
                            "code": (c.get("code") or "")[:1500],
                            "result": (c.get("result") or "")[:2500],
                        }
                        for c in t.get("code_results", [])
                    ],
                }
            )
        R.append(
            {
                "round": r["round"],
                "threads": threads,
                "steering": r.get("steering", []),
                "brief": (r.get("brief") or {}).get("report")
                if isinstance(r.get("brief"), dict)
                else r.get("brief"),
                "ranked": [x["id"] for x in r.get("rankings", [])],
            }
        )
    D["rounds"] = R
    # ---------------- phases from logs (local time -> epoch)
    phases = []
    for lg in sorted(glob.glob(f"{root}/run*.log")):
        if "final" in lg:
            continue
        for line in open(lg, errors="replace"):
            m = re.match(
                r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ loam round (\d+): (\w+)", line
            )
            if m:
                phases.append(
                    {
                        "t": dt.datetime.strptime(
                            m.group(1), "%Y-%m-%d %H:%M:%S"
                        ).timestamp(),
                        "round": int(m.group(2)),
                        "phase": m.group(3),
                    }
                )
    seen_p, P = set(), []
    for p in sorted(phases, key=lambda x: x["t"]):
        if (p["round"], p["phase"]) not in seen_p:
            seen_p.add((p["round"], p["phase"]))
            P.append(p)
    D["phases"] = P
    # ---------------- runs
    runs = []
    for f in sorted(glob.glob(f"{root}/state/hypotheses/*/runs/*.json")):
        d = j(f)
        hid = f.split("/")[-3]
        rid = d["run_id"]
        wd = f"{root}/work/{hid}/outputs/{rid}"
        files = []
        if os.path.isdir(wd):
            for p in sorted(glob.glob(wd + "/**", recursive=True)):
                if os.path.isfile(p) and "__pycache__" not in p:
                    files.append((os.path.relpath(p, wd), os.path.getsize(p)))
        names = " ".join(x[0] for x in files)
        txt = (d.get("instruction") or "") + " " + str(d.get("result") or "")
        used = []
        if (
            re.search(r"\.cif\.gz$", names, re.M)
            or "rfd3" in names
            or "run_rfd3" in txt
        ):
            used.append("diffusion")
        if "seqs/" in names or "run_mpnn" in txt or "mpnn" in names:
            used.append("inverse-folding")
        if (
            "metrics.tsv" in names
            or "run_fold" in txt
            or "fold_batch" in txt
            or "folds" in names
        ):
            used.append("folding")
        if "FINAL_RESULTS_MMPBSA" in names or "run_md" in txt or "run_mmgbsa" in txt:
            used.append("md-simulation")
        used = list(dict.fromkeys(used))
        kind = (
            used[-1]
            if used
            else (
                "data"
                if re.search(r"data/|\.pdb|\.fasta|rcsb|uniprot", names + txt, re.I)
                else "analysis"
            )
        )
        runs.append(
            {
                "hid": hid,
                "id": rid,
                "round": int(rid[1:4]),
                "state": d.get("state"),
                "opened": epoch_iso(d["opened"]) if d.get("opened") else None,
                "closed": epoch_iso(d["closed"]) if d.get("closed") else None,
                "error": d.get("error") or "",
                "instruction": (d.get("instruction") or "")[:3500],
                "skills": used,
                "kind": kind,
                "nfiles": len(files),
                "files": files[:60],
                "bytes": sum(x[1] for x in files),
            }
        )
    D["kg"] = collect_kg(root)
    if D["kg"]:
        by = {}
        for a in D["kg"]["audit"]:
            if a["hid"] and a["run"]:
                by.setdefault((a["hid"], a["run"]), []).append(a)
        for r in runs:
            calls = by.get((r["hid"], r["id"]), [])
            r["kg_calls"] = len(calls)
            for a in calls:
                sk = "kg-memory" if a["impl"] == "original" else "kg-typed-construction"
                if (
                    a["tool"]
                    in (
                        "kg_stats",
                        "kg_recall",
                        "retrieve",
                        "prefetch",
                        "cooccur",
                        "kg_propose_edges",
                        "kg_emit_insight",
                    )
                    and a["impl"] == "original"
                ):
                    sk = "kg-memory"
                if sk not in r["skills"]:
                    r["skills"].append(sk)
            if calls and r["kind"] in ("data", "analysis"):
                r["kind"] = r["skills"][0]
    D["runs"] = runs
    # ---------------- structures + candidates
    S = {}
    rows, seen_r = [], set()
    for m in sorted(glob.glob(f"{root}/work/**/metrics.tsv", recursive=True)):
        if not ok(m, root):
            continue
        for r in csv.DictReader(open(m), delimiter="\t"):
            if not r.get("ipTM"):
                continue
            key = (r["name"], r["ipTM"], r["pLDDT"], r["lengths"])
            if key in seen_r:
                continue
            seen_r.add(key)
            cif = os.path.join(os.path.dirname(m), r["name"] + ".cif")
            parts = os.path.relpath(m, root).split(os.sep)
            rows.append(
                {
                    "name": r["name"],
                    "ipTM": float(r["ipTM"]),
                    "pLDDT": float(r["pLDDT"]),
                    "pTM": float(r["pTM"]),
                    "lengths": r["lengths"],
                    "cif": cif if os.path.exists(cif) else None,
                    "hid": parts[1] if len(parts) > 2 else None,
                    "run": parts[3] if len(parts) > 4 else None,
                }
            )

    def grp(n):
        g = re.match(r"([A-Za-z_]+?)(?:_?\d|$)", n)
        g = (g.group(1) if g else n).strip("_")
        g = re.sub(r"^(\w+?)_\1", r"\1", g)
        return g

    for r in rows:
        r["group"] = grp(r["name"])
    rows.sort(key=lambda r: -r["ipTM"])
    md_names = {
        os.path.basename(os.path.dirname(p))[3:]
        for p in glob.glob(f"{root}/work/**/FINAL_RESULTS_MMPBSA.dat", recursive=True)
        if ok(p, root)
    }
    pick = [r for r in rows if r["cif"]][:14] + [
        r for r in rows if r["cif"] and r["name"] in md_names
    ]
    chosen, ids = [], set()
    for r in pick:
        k = (r["name"], r["ipTM"])
        if k not in ids:
            ids.add(k)
            chosen.append(r)
    for r in rows:
        r["sid"] = None
    for n, r in enumerate(chosen):
        a = load_atoms(r["cif"])
        chains = list(dict.fromkeys(a.chain_id))
        binder = chains[0]
        hb, ht = interface(a, binder)
        sid = f"fold{n:02d}"
        r["sid"] = sid
        S[sid] = {
            "pdb": to_pdb_text(a),
            "binder": binder,
            "title": r["name"],
            "kind": structure_kind(r["cif"], "folded complex"),
            "iface_binder": hb,
            "iface_target": ht,
        }
        r["binder_len"] = len(set(a.res_id[a.chain_id == binder]))
        r["n_iface"] = len(hb)
    # RFD3 designs (a few per hypothesis)
    d_by = {}
    for p in sorted(glob.glob(f"{root}/work/**/*.cif.gz", recursive=True)):
        if (
            ok(p, root)
            and os.path.exists(p[:-7] + ".json")
            and "diffused_index_map" in open(p[:-7] + ".json").read()
        ):
            d_by.setdefault(os.path.relpath(p, root).split(os.sep)[1], []).append(p)
    D_list = []
    for hid, ps in d_by.items():
        for p in [ps[int(x)] for x in np.linspace(0, len(ps) - 1, min(3, len(ps)))]:
            a = load_atoms(p)
            chains = list(dict.fromkeys(a.chain_id))
            sid = f"rfd{len(D_list):02d}"
            hb, ht = interface(a, chains[0])
            S[sid] = {
                "pdb": to_pdb_text(a),
                "binder": chains[0],
                "title": os.path.basename(p)[:-7],
                "kind": structure_kind(p, "diffused backbone"),
                "iface_binder": hb,
                "iface_target": ht,
            }
            D_list.append(
                {
                    "sid": sid,
                    "name": os.path.basename(p)[:-7],
                    "hid": hid,
                    "n": len(ps),
                    "binder_len": len(set(a.res_id[a.chain_id == chains[0]])),
                    "n_iface": len(hb),
                }
            )
    D["designs"], D["design_counts"] = D_list, {h: len(v) for h, v in d_by.items()}
    # ---------------- MD
    MDs = []
    for fr in sorted(
        glob.glob(f"{root}/work/**/FINAL_RESULTS_MMPBSA.dat", recursive=True)
    ):
        wd = os.path.dirname(fr)
        if not ok(wd, root) or not os.path.exists(wd + "/dry.nc"):
            continue
        n1 = int(open(wd + "/nres.txt").read().split()[0])
        t = md.load(wd + "/dry.nc", top=wd + "/dry.prmtop")
        top = t.topology
        bb = top.select("backbone")
        tgt = [i for i in bb if top.atom(i).residue.index < n1]
        bnd = [i for i in bb if top.atom(i).residue.index >= n1]
        t.superpose(t, 0, atom_indices=tgt)
        rmsd = (
            (np.sqrt(((t.xyz[:, bnd] - t.xyz[0, bnd]) ** 2).sum(-1).mean(-1)) * 10)
            .round(3)
            .tolist()
        )
        log = np.genfromtxt(wd + "/prod.log", delimiter=",", skip_header=1)
        txt = open(fr).read().split("Differences (Complex - Receptor - Ligand)")[-1]
        terms = {}
        for k in [
            "VDWAALS",
            "EEL",
            "EGB",
            "ESURF",
            "DELTA G gas",
            "DELTA G solv",
            "DELTA TOTAL",
        ]:
            m = re.search(
                r"^" + re.escape(k) + r"\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)",
                txt,
                re.M,
            )
            if m:
                terms[k] = [float(x) for x in m.groups()]
        keep = [i for i in bb] + [a.index for a in top.atoms if a.name == "CB"]
        sub = t[::5].atom_slice(sorted(keep))
        sub.save_pdb(f"/tmp/_md_{os.path.basename(wd)}.pdb")
        sid = "md_" + os.path.basename(wd)
        mdtxt = open(f"/tmp/_md_{os.path.basename(wd)}.pdb").read()
        mdtxt = (
            "\n".join(
                (line[:21] + ("A" if int(line[22:26]) <= n1 else "B") + line[22:])
                if line.startswith(("ATOM", "HETATM"))
                else line
                for line in mdtxt.splitlines()
            )
            + "\n"
        )  # mdtraj writes one chain; receptor = first n1 residues
        S[sid] = {
            "pdb": mdtxt,
            "binder": "B",
            "target": "A",
            "title": os.path.basename(wd) + " trajectory",
            "kind": "MD trajectory (backbone, every 5 ps)",
            "frames": int(sub.n_frames),
        }
        hid = os.path.relpath(wd, root).split(os.sep)[1]
        MDs.append(
            {
                "name": os.path.basename(wd),
                "sid": sid,
                "hid": hid,
                "n_target": n1,
                "rmsd": rmsd,
                "temp_t": log[:, 1].tolist(),
                "temp": log[:, 3].round(1).tolist(),
                "terms": terms,
                "stable": float(np.mean(rmsd)) < 5.0,
                "rmsd_mean": float(np.mean(rmsd)),
                "atoms": int(top.n_atoms),
                "path": os.path.relpath(wd, root),
            }
        )
    D["md"], D["structures_index"] = (
        MDs,
        {k: {kk: vv for kk, vv in v.items() if kk != "pdb"} for k, v in S.items()},
    )
    D["candidates"] = rows
    D["counts"] = {
        "designs": sum(D["design_counts"].values()),
        "mpnn_seqs": sum(
            len(open(p).read().split(">")) - 2
            for p in glob.glob(f"{root}/work/**/seqs/*.fa", recursive=True)
            if ok(p, root)
        ),
        "folds": len(rows),
        "md": len(MDs),
    }
    json.dump({"D": D, "S": S}, open(outjson, "w"))
    print(
        "collected:",
        {
            k: (len(v) if hasattr(v, "__len__") else v)
            for k, v in D.items()
            if k not in ("root",)
        },
        "| structures",
        len(S),
    )


if __name__ == "__main__":
    collect(sys.argv[1], sys.argv[2])
