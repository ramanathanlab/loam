#!/bin/bash
# Smoke test for kg-typed-construction (flavour: fork / branch protein-typed-kg). Needs setup.sh done. Network: 1 PubMed query (2 papers). LLM extraction is optional (set SMOKE_LLM=1; needs the endpoint key).
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; KG="$T/scripts/kg"; W="$(mktemp -d)"; cd "$W"; export KG_HOME="$W/kg"; G=smoke
ok(){ echo "PASS: $1"; }; fail(){ echo "FAIL: $1"; exit 1; }
$KG graph '{"action":"ensure","name":"'$G'"}' | grep -q '"existed": false' && ok "graph ensure creates" || fail "graph ensure creates"
$KG vocab | grep -q '"binds_epitope"' && ok "vocabulary loads (21 relations)" || fail "vocabulary loads (21 relations)"
# fetch exercises typed_live.dry_families -> would raise NameError without `import collections`
F=$($KG --graph $G fetch '{"query":"\"thermostability\"[tiab] AND \"consensus design\"[tiab] AND \"enzyme\"[tiab]","limit":2,"family":"engineering_methods"}')
echo "$F" | grep -q "NameError" && fail "collections bug present: $F"
echo "$F" | grep -q '"pmid"' && ok "live PubMed fetch (+ fetch path free of the collections NameError)" || fail "fetch: $F"
PM=$(echo "$F" | python3 -c "import sys,json;t=sys.stdin.read();print(json.loads(t[:t.rindex('}')+1])['papers'][0]['pmid'])")
TXT=$($KG paper '{"pmid":"'$PM'"}' | python3 -c "import sys,json;t=sys.stdin.read();d=json.loads(t[:t.rindex('}')+1]);print(d['text'][40:140])")
# verbatim check: a real span is accepted, an invented one is rejected
# Build the JSON in its own variable first. Nesting $(...) two deep -- $(kg write "$(python3 -c "...")")
# -- makes bash 3.2 (macOS /bin/bash) lose the quote nesting; the python source then goes unquoted and
# bash brace-expands {'head':...,'relation':...} into one word per key. One level of $() is safe.
J1="$(python3 -c "import json,sys;print(json.dumps({'triples':[{'head':'enzyme','relation':'increases','tail':'thermostability','stance':'supports','evidence':sys.argv[1],'paper_id':'PMID:'+sys.argv[2]}]}))" "$TXT" "$PM")"
R1=$($KG --graph $G write "$J1")
echo "$R1" | grep -q '"accepted": 1' && ok "verbatim quote accepted" || fail "write real: $R1"
R2=$($KG --graph $G write '{"triples":[{"head":"a","relation":"binds","tail":"b","stance":"supports","evidence":"completely invented evidence span for this test","paper_id":"PMID:'$PM'"}]}')
echo "$R2" | grep -q "not a verbatim quote" && ok "invented quote rejected" || fail "invented: $R2"
J3="$(python3 -c "import json,sys;print(json.dumps({'triples':[{'head':'a','relation':'binds','tail':'b','evidence':sys.argv[1],'paper_id':'PMID:'+sys.argv[2]}]}))" "$TXT" "$PM")"
R3=$($KG --graph $G write "$J3")
echo "$R3" | grep -q "missing 'stance'" && ok "missing stance rejected" || fail "stance: $R3"
$KG --graph $G concepts | grep -q "entities_not_yet_conceptualized" && ok "concepts listing works" || fail "concepts listing works"
# 3 is_a edges, not 4: both entities share one intermediate, so intermediate->broad dedups (duplicates: 1).
$KG --graph $G concepts '{"assignments":[{"entity":"enzyme","intermediate":"protein stabilization","broad":"protein engineering"},{"entity":"thermostability","intermediate":"protein stabilization","broad":"protein engineering"}]}' | grep -q '"written": 3' && ok "concept assignment writes is_a edges" || fail "concept assignment writes is_a edges"
$KG --graph $G frontier '{"concepts":["thermostability","nonexistent concept"]}' | grep -q '"absent"' && ok "frontier flags absent concept" || fail "frontier flags absent concept"
$KG --graph $G stats | grep -q "largest_component_pct" && ok "stats carries connectivity" || fail "stats carries connectivity"
$KG --graph $G report '{"html":"g.html"}' | grep -q html_written && ok "report + html" || fail "report + html"
$KG --graph $G snapshot | grep -q snapshot && ok "snapshot" || fail "snapshot"
if [ "${SMOKE_LLM:-0}" = 1 ]; then $KG --graph $G extract '{"from":"'$(ls kg_outputs/*fetch*.json|head -1)'","context":"enzyme thermostability"}' | grep -q '"triples_drafted"' && ok "LLM extraction" || fail "LLM extraction"; fi
echo "ALL PASSED (workdir $W)"
