"""Literature context for generation: admission rules, stance stratification, and degradation."""
from __future__ import annotations

import asyncio
import json

import pytest

from loam import kg_context
from loam.config import KnowledgeGraphConfig


def edge(head='ALKBH1', relation='binds', tail='DNA', *, stance='supports', paper='PMID:1',
         label='corroborated', verified=True, evidence='quote'):
    return {'head': head, 'relation': relation, 'tail': tail, 'stance': stance,
            'paper_id': paper, 'validation_label': label, 'evidence_verified': verified,
            'evidence': evidence}


@pytest.fixture
def kg(tmp_path):
    cfg = KnowledgeGraphConfig(graph='g', home=tmp_path, max_edges=20, min_refutations=6)
    cfg.graph_path.parent.mkdir(parents=True, exist_ok=True)
    return cfg


# --- admission -------------------------------------------------------------------------------

@pytest.mark.parametrize('bad, why', [
    ({'paper': 'insight::run-1'}, 'campaign-derived, not literature'),
    ({'paper': 'code::script.py'}, 'campaign-derived, not literature'),
    ({'relation': 'is_a'}, 'concept scaffolding carries no finding'),
    ({'label': 'llm-plausible'}, 'not corroborated'),
    ({'verified': False}, 'quote never verified'),
])
def test_inadmissible_edges_are_dropped(bad, why):
    supports, refutes = kg_context.select([edge(**bad)], [], max_edges=20, min_refutations=6)
    assert (supports, refutes) == ([], []), why


def test_literature_prefixes_are_admitted():
    for pid in ('PMID:123', 'pmid:123', 'DOI:10.1/x', 'arXiv:2401.1', 'PMC:7'):
        supports, _ = kg_context.select([edge(paper=pid)], [], max_edges=20, min_refutations=6)
        assert len(supports) == 1, pid


# --- stance stratification: the point of the module ---------------------------------------------

def test_refutations_survive_a_flood_of_supports():
    """The defect this module exists to prevent: at max_edges=20 a trust-ranked retriever returned
    20 supports and 0 of 6 refutations, handing the generator a false consensus."""
    floods = [edge(tail=f'target{i}', paper=f'PMID:{i}') for i in range(200)]
    refs = [edge(tail=f'neg{i}', stance='refutes', paper=f'PMID:9{i}') for i in range(6)]
    supports, refutes = kg_context.select(floods, refs, max_edges=20, min_refutations=6)
    assert len(refutes) == 6, 'refutations must hold their reserved slots'
    assert len(supports) == 14
    assert len(supports) + len(refutes) == 20, 'the budget is still respected'


def test_refutations_do_not_starve_supports_when_scarce():
    supports, refutes = kg_context.select([edge()], [], max_edges=20, min_refutations=6)
    assert len(refutes) == 0 and len(supports) == 1


def test_duplicate_edges_are_not_injected_twice():
    supports, _ = kg_context.select([edge(), edge()], [], max_edges=20, min_refutations=6)
    assert len(supports) == 1


# --- the store read ------------------------------------------------------------------------------

def test_refutations_restricted_to_reached_nodes(kg):
    kg.graph_path.write_text('\n'.join(json.dumps(e) for e in [
        edge(head='ALKBH1', tail='base excision repair', stance='refutes'),
        edge(head='UNRELATED', tail='elsewhere', stance='refutes'),
        edge(head='ALKBH1', tail='DNA'),                      # not a refutation
    ]))
    rows = kg_context.refutations_from_store(kg.graph_path, {'ALKBH1'})
    assert [r['tail'] for r in rows] == ['base excision repair']


def test_truncated_final_line_is_skipped_not_fatal(kg):
    kg.graph_path.write_text(json.dumps(edge(stance='refutes')) + '\n{"head": "cut off')
    assert len(kg_context.refutations_from_store(kg.graph_path, set())) == 1


def test_missing_graph_file_is_not_fatal(kg):
    assert kg_context.refutations_from_store(kg.home / 'nope.jsonl', set()) == []


# --- the rendered block ----------------------------------------------------------------------

def test_block_labels_conflicts_and_disclaims_proof():
    block = kg_context.render_block([edge()], [edge(stance='refutes')], quote_chars=240)
    assert 'REFUTED / CONTRADICTED' in block
    assert 'not a constraint and not proof' in block
    assert block.startswith(kg_context.OPEN) and block.rstrip().endswith(kg_context.CLOSE)


def test_empty_refutations_say_so_explicitly():
    """Silence here would read as 'nothing contradicts this', which is exactly the wrong inference."""
    block = kg_context.render_block([edge()], [], quote_chars=240)
    assert 'NOT that the claims above are uncontested' in block


def test_quotes_are_capped_and_whitespace_normalised():
    block = kg_context.render_block([edge(evidence='a\n\n  b' + 'x' * 500)], [], quote_chars=50)
    quote = [ln for ln in block.splitlines() if ln.strip().startswith('"')][0]
    assert len(quote.strip()) <= 54 and 'a b' in quote


# --- degradation -----------------------------------------------------------------------------
# The repo has no async-test plugin, so the coroutines are driven directly.

def test_missing_launcher_degrades_without_raising(tmp_path):
    kg = KnowledgeGraphConfig(graph='g', home=tmp_path, launcher=tmp_path / 'absent')
    block, record = asyncio.run(kg_context.retrieve(kg, 'goal', ''))
    assert block == ''
    assert record['queried'] and not record['injected'] and 'error' in record


def test_empty_graph_degrades_quietly(kg, monkeypatch):
    async def no_edges(*a, **k):
        return {'edges': [], 'matched': []}
    monkeypatch.setattr(kg_context, '_run', no_edges)
    block, record = asyncio.run(kg_context.retrieve(kg, 'goal', ''))
    assert block == '' and record['injected'] is False and 'error' not in record


def test_successful_retrieval_reports_what_it_injected(kg, monkeypatch):
    async def result(*a, **k):
        return {'edges': [edge(), edge(tail='RNA', paper='PMID:2')], 'matched': ['ALKBH1'],
                'papers': ['PMID:1', 'PMID:2']}
    kg.graph_path.write_text(json.dumps(edge(tail='base excision repair', stance='refutes')))
    monkeypatch.setattr(kg_context, '_run', result)
    block, record = asyncio.run(kg_context.retrieve(kg, 'goal', ''))
    assert kg_context.OPEN in block and block.startswith('\n\n')
    assert record == record | {'injected': True, 'supports': 2, 'refutes': 1, 'edges': 3}
    assert record['matched'] == ['ALKBH1']


def test_papers_name_only_what_backs_an_injected_edge(kg, monkeypatch):
    """The record is the campaign's provenance for the round, so it must not credit a
    paper that backs nothing in the block.

    Measured 2026-12-15 on a live Aurora round: the record listed `concept::layer`
    among its papers. The launcher reports the papers of the whole NEIGHBOURHOOD, and
    copying that list through credited sources the literature-only admission rule had
    just thrown out.
    """
    async def result(*a, **k):
        return {'edges': [edge(), edge(tail='RNA', paper='PMID:2'),
                          edge(tail='layer', paper='concept::layer')],
                'matched': ['ALKBH1'], 'papers': ['PMID:1', 'PMID:2', 'concept::layer']}
    monkeypatch.setattr(kg_context, '_run', result)
    _, record = asyncio.run(kg_context.retrieve(kg, 'goal', ''))
    assert record['supports'] == 2, 'the concept:: edge is not admissible'
    assert record['papers'] == ['PMID:1', 'PMID:2']


def test_brief_joins_the_query_only_once_it_exists(kg, monkeypatch):
    seen = {}

    async def capture(argv, *a, **k):
        seen['query'] = json.loads(argv[-1])['query']
        return {'edges': []}
    monkeypatch.setattr(kg_context, '_run', capture)
    asyncio.run(kg_context.retrieve(kg, 'GOAL', ''))
    assert seen['query'] == 'GOAL'
    asyncio.run(kg_context.retrieve(kg, 'GOAL', 'BRIEF'))
    assert 'GOAL' in seen['query'] and 'BRIEF' in seen['query']


def test_trailing_note_after_the_json_is_tolerated(kg, monkeypatch):
    """The real launcher prints the result and then '[full output (N chars) saved to ...]'.
    json.loads over the whole stream raises "Extra data"; only the leading object is ours."""
    class FakeProc:
        returncode = 0

        async def communicate(self):
            payload = json.dumps({'edges': [edge()], 'matched': ['ALKBH1']})
            return (payload + '\n[full output (8862 chars) saved to /x/kg_outputs/1_r.json]\n'
                    ).encode(), b''

    async def fake_exec(*a, **k):
        return FakeProc()
    monkeypatch.setattr(kg_context.asyncio, 'create_subprocess_exec', fake_exec)
    block, record = asyncio.run(kg_context.retrieve(kg, 'goal', ''))
    assert record['injected'] and record['supports'] == 1, record.get('error')
    assert kg_context.OPEN in block
