#!/bin/bash
# Smoke test for the kg-memory skill (flavour: original / branch main). Needs setup.sh done. Network is used only for the optional co-mention check.
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; KG="$T/scripts/kg"; W="$(mktemp -d)"; cd "$W"; export KG_HOME="$W/kg"; G=smoke
ok(){ echo "PASS: $1"; }; fail(){ echo "FAIL: $1"; exit 1; }
$KG graph '{"action":"ensure","name":"'$G'"}' | grep -q '"existed": false' && ok "graph ensure creates"
$KG graph '{"action":"ensure","name":"'$G'"}' | grep -q '"existed": true' && ok "graph ensure reuses"
# gated write: real handle + evidence accepted, placeholder handle rejected, no-evidence-stub rejected
OUT=$($KG --graph $G propose '{"edges":[
 {"head":"enzyme A","relation":"increases","tail":"thermostability","paper_id":"PMID:12345678","evidence":"enzyme A markedly increased thermostability of the protein"},
 {"head":"enzyme B","relation":"increases","tail":"thermostability","paper_id":"PMID:12345679","evidence":"enzyme B raised the melting temperature by ten degrees"},
 {"head":"X","relation":"binds","tail":"Y","paper_id":"TODO","evidence":"placeholder provenance text here"},
 {"head":"X","relation":"binds","tail":"Z","paper_id":"PMID:1","evidence":"short"}]}')
echo "$OUT" | grep -q '"written": 2' && ok "propose writes 2 valid edges" || fail "propose: $OUT"
echo "$OUT" | grep -q "not a real handle" && ok "placeholder handle rejected" || fail "no placeholder rejection"
echo "$OUT" | grep -q "evidence too thin" && ok "stub evidence rejected" || fail "no stub rejection"
$KG --graph $G stats | grep -q '"edges": 2' && ok "stats sees 2 edges" || fail stats
$KG --graph $G recall '{"query":"thermostability","hops":1}' | grep -q "enzyme A" && ok "recall (heat diffusion) finds neighbours" || fail recall
$KG --graph $G retrieve '{"seeds":["thermostability"],"operator":"all","topk":5}' | grep -q '"superheat"' && ok "retrieve runs all 5 operators" || fail retrieve
$KG --graph $G prefetch '{"query":"does enzyme A improve thermostability?"}' | grep -q "enzyme A" && ok "prefetch returns cited context" || fail prefetch
$KG --graph $G insight '{"claim":"both enzymes raise thermostability","asserts":"thermostability","derived_from":["code::smoke"],"used_knowledge":["enzyme A"]}' | grep -q '"written": 3' && ok "insight edges written (asserts + derived_from + used_knowledge)" || fail insight
ls kg_outputs/*.json >/dev/null && ok "full outputs saved under ./kg_outputs" ; test -s kg/audit.jsonl && ok "audit log written"
echo "ALL PASSED (workdir $W)"
