"""Literature context for hypothesis generation, retrieved from a campaign knowledge graph.

WHY THIS IS NOT A MEMORY TOOL (and why ADR 0001 does not cover it):
ADR 0001 says lesson memory is advice, never evidence, and that no agent gets a memory tool
because agents would then choose when and what to look up. Nothing here gives an agent a tool.
The orchestrator runs one read-only query and appends the result to the research goal, exactly
as `recall_block` already does for lessons on the validator prompt. Mechanically this is the
same thing as writing a better goal file by hand -- automated, and kept current.

Three rules hold the line, and they are the reason this is safe to run unsupervised:
  * READ ONLY. `recall` is not in kgtool's MUTATING set. Nothing in loam writes to the graph, so
    the graph is an input to a campaign and never an output of one.
  * LITERATURE ONLY. Only edges whose provenance is a real publication (PMID/DOI/arXiv) are
    admitted. Campaign-derived edges (`insight::`, `code::`) are dropped, which keeps the
    unresolved kg-memory decision unresolved rather than settling it by implication.
  * SEED, NEVER CONSTRAIN. The block is labelled background evidence. Nothing here re-ranks,
    filters or vetoes a hypothesis; Jnana's tournament and the steering projection still do that.

THE NON-OBVIOUS PART -- why selection is stance-stratified rather than recall's top-k.
`recall` ranks by trust-weighted diffusion, and refutations lose that ranking. Measured on a real
133-node graph holding 6 refutations:

    max_edges=20  -> 0 of 6 refutations, 0 is_a filler
    max_edges=60  -> 2 of 6,             9 is_a
    max_edges=150 -> 3 of 6,            85 is_a

So widening the window buys dissent at the price of burying the block in `is_a` scaffolding, and
at a sane budget a naive call returns *only* supporting edges. Handing a generator a false
consensus is worse than handing it nothing, so refutations get reserved slots and are read from
the store directly instead of competing in the ranking.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

# Provenance prefixes that mark an edge as coming from published literature rather than from a
# campaign's own reasoning. Case-folded before comparison.
LITERATURE_PREFIXES = ('pmid:', 'doi:', 'arxiv:', 'pmc:')

# `is_a` edges are the concept scaffolding. They are LLM-asserted (validation_label
# 'llm-plausible'), they are what make a graph one connected component, and they carry no finding.
# They belong in the graph and not in a prompt.
SCAFFOLD_RELATIONS = frozenset({'is_a'})

OPEN = '<<<CITED LITERATURE CONTEXT'
CLOSE = '>>>'

_HEADER = (
    f'{OPEN} -- retrieved from the campaign knowledge graph.\n'
    'Each edge carries the publication it was extracted from and a verbatim quote.\n'
    'This is BACKGROUND EVIDENCE, not a constraint and not proof. It is not exhaustive,\n'
    'and absence from it is not evidence of absence. Where the literature disagrees, both\n'
    'sides appear below; do not resolve a disagreement by ignoring one side of it.\n'
)


def _is_literature(edge: dict) -> bool:
    return str(edge.get('paper_id') or '').lower().startswith(LITERATURE_PREFIXES)


def _admissible(edge: dict) -> bool:
    """Literature-sourced, evidence-backed, and not scaffolding."""
    return (_is_literature(edge)
            and edge.get('relation') not in SCAFFOLD_RELATIONS
            and edge.get('validation_label') == 'corroborated'
            and bool(edge.get('evidence_verified'))
            and bool(edge.get('head')) and bool(edge.get('tail')))


def _key(edge: dict) -> tuple:
    return (edge.get('head'), edge.get('relation'), edge.get('tail'), edge.get('paper_id'))


def _render(edge: dict, quote_chars: int) -> str:
    quote = ' '.join(str(edge.get('evidence') or '').split())[:quote_chars]
    return (f'- {edge["head"]} --[{edge["relation"]}]--> {edge["tail"]}  ({edge["paper_id"]})\n'
            f'    "{quote}"')


def render_block(supports: list[dict], refutes: list[dict], *, quote_chars: int) -> str:
    """The injected text. Conflicts get their own labelled section so a generator cannot read the
    block as a consensus."""
    lines = [_HEADER, f'SUPPORTED BY THE LITERATURE ({len(supports)}):']
    lines += [_render(e, quote_chars) for e in supports] or ['- (none retrieved)']
    lines += ['', f'REFUTED / CONTRADICTED -- reported as negative findings ({len(refutes)}):']
    lines += [_render(e, quote_chars) for e in refutes] or [
        '- (none retrieved; this means none were found, NOT that the claims above are uncontested)']
    lines += ['', CLOSE]
    return '\n'.join(lines)


def select(edges: list[dict], refutations: list[dict], *, max_edges: int, min_refutations: int
           ) -> tuple[list[dict], list[dict]]:
    """Stance-stratified selection. Refutations are reserved a share of the budget up front so the
    diffusion ranking cannot erase them; supports fill what is left, in rank order."""
    seen: set[tuple] = set()

    def dedup(rows):
        out = []
        for e in rows:
            if _admissible(e) and _key(e) not in seen:
                seen.add(_key(e))
                out.append(e)
        return out

    # Refutations first: they hold their slots regardless of where ranking put them.
    refutes = dedup(e for e in refutations if e.get('stance') == 'refutes')[
        :max(0, min(min_refutations, max_edges))]
    supports = dedup(e for e in edges if e.get('stance') == 'supports')[:max_edges - len(refutes)]
    return supports, refutes


def refutations_from_store(graph: Path, nodes: set[str]) -> list[dict]:
    """Every refuting edge in the store that touches a node the recall actually reached.

    Read directly rather than through `recall` because the diffusion ranking buries dissent (see
    the module docstring). Restricting to `nodes` keeps it on-topic: an unrelated negative finding
    elsewhere in the graph is noise, not a conflict with anything being proposed.
    """
    rows = []
    try:
        with graph.open(encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    edge = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut short by a crash is skipped, as elsewhere in loam
                if edge.get('stance') == 'refutes' and (
                        not nodes or edge.get('head') in nodes or edge.get('tail') in nodes):
                    rows.append(edge)
    except OSError:
        log.warning('knowledge graph %s is unreadable; no refutations injected', graph)
    return rows


async def _run(argv: list[str], cwd: Path, timeout: float) -> dict:
    proc = await asyncio.create_subprocess_exec(
        *argv, cwd=str(cwd), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        raise
    if proc.returncode != 0:
        raise RuntimeError(f'{argv[0]} exited {proc.returncode}: {err.decode()[:400]}')
    # The launcher prints the JSON result and then a human-readable note naming the file it saved
    # the full copy to, so the stream is JSON followed by trailing text. Decode just the leading
    # object; json.loads over the whole stream fails with "Extra data".
    return json.JSONDecoder().raw_decode(out.decode().lstrip())[0]


async def retrieve(kg, goal: str, brief: str) -> tuple[str, dict]:
    """(block, record). The block is '' whenever anything at all goes wrong.

    A campaign is never failed by this: the graph is advisory, and loam already treats its other
    advisory inputs the same way (a failed reasoner keeps the previous brief; a failed lesson
    retain is logged). Losing an allocation block because a background query timed out would be
    a far worse outcome than generating without it.
    """
    # Keyed on the goal, plus the previous round's brief once there is one, so the neighbourhood
    # tracks where the campaign has actually gone rather than a frozen opening query.
    query = f'{goal}\n\n{brief}'.strip() if brief else goal
    record: dict = {'queried': True, 'injected': False, 'edges': 0, 'supports': 0, 'refutes': 0}
    try:
        args = {'query': query, 'hops': kg.hops, 'max_edges': kg.oversample}
        result = await _run(
            [str(kg.launcher_path), '--graph', kg.graph, '--home', str(kg.home),
             '--max-chars', '100000000', 'recall', json.dumps(args)],
            cwd=kg.scratch_path, timeout=kg.timeout)
        edges = result.get('edges') or []
        nodes = {e.get('head') for e in edges} | {e.get('tail') for e in edges}
        nodes.discard(None)
        supports, refutes = select(
            edges, refutations_from_store(kg.graph_path, nodes),
            max_edges=kg.max_edges, min_refutations=kg.min_refutations)
        if not supports and not refutes:
            log.info('knowledge graph %r matched nothing admissible; generating without it', kg.graph)
            return '', record
        block = render_block(supports, refutes, quote_chars=kg.quote_chars)
        record |= {'injected': True, 'edges': len(supports) + len(refutes),
                   'supports': len(supports), 'refutes': len(refutes),
                   'matched': result.get('matched', []),
                   # Derived from the SELECTED edges, never copied from the recall result: the
                   # launcher reports the papers of the whole neighbourhood, which would credit
                   # sources that admission has just rejected (a `concept::` pseudo-paper was
                   # recorded that way on 2026-12-15).
                   'papers': sorted({e['paper_id'] for e in (*supports, *refutes)}),
                   'chars': len(block), 'query_chars': len(query)}
        log.info('knowledge graph %r: injected %d edges (%d supporting, %d refuting)',
                 kg.graph, record['edges'], len(supports), len(refutes))
        return '\n\n' + block + '\n', record
    except Exception as exc:
        # Degrade, never block. Recorded so a round with no context is distinguishable from a
        # round that was never offered any.
        log.warning('knowledge graph %r unavailable (%s); generating without it', kg.graph, exc)
        record['error'] = f'{type(exc).__name__}: {exc}'[:300]
        return '', record
