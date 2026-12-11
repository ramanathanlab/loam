"""The visualization skill's collector: label provenance, and tolerance of a sparse campaign dir.

`collect.py` imports biotite and mdtraj, which live in the skill's own venv (built by its
`setup.sh`) and are not CI dependencies. They are stubbed here so the module's pure logic is
covered by `uv run pytest`; no test below touches a real structure file.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'skills' / 'visualization' / 'scripts'
TEMPLATE = SCRIPTS / 'dashboard_template.html'

# Model names that must never be asserted about an artefact the collector did not identify:
# labelling a Chai-1 fold "ESMFold2" puts a false provenance claim in a dashboard read as evidence.
INVENTED_LABELS = ('ESMFold2 complex', 'RFDiffusion3 backbone', 'ESMFold2 complexes',
                   'RFDiffusion3 backbones')


def _stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


@pytest.fixture(scope='module')
def collect():
    """Import skills/visualization/scripts/collect.py with its structure libraries stubbed."""
    saved = {k: sys.modules.get(k) for k in
             ('biotite', 'biotite.structure', 'biotite.structure.io',
              'biotite.structure.io.pdbx', 'biotite.structure.io.pdb', 'mdtraj', '_paths')}
    biotite = _stub('biotite')
    biotite.structure = _stub('biotite.structure')
    biotite.structure.io = _stub('biotite.structure.io')
    biotite.structure.io.pdbx = _stub('biotite.structure.io.pdbx')
    biotite.structure.io.pdb = _stub('biotite.structure.io.pdb')
    _stub('mdtraj')
    # _paths is pure stdlib (it only reads env vars), so import the real one.
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location('_viz_collect', SCRIPTS / 'collect.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        sys.modules.pop('_viz_collect', None)
        if str(SCRIPTS) in sys.path:
            sys.path.remove(str(SCRIPTS))


@pytest.mark.parametrize('path, default, expected', [
    ('work/h01/chai-1/pred.cif', 'folded complex', 'chai-1 folded complex'),
    ('work/h01/esmfold2/out.cif', 'folded complex', 'esmfold2 folded complex'),
    ('work/h03/boltz/complex.cif', 'folded complex', 'boltz folded complex'),
    ('work/h02/rfdiffusion3/d.cif.gz', 'diffused backbone', 'rfdiffusion3 diffused backbone'),
    ('work/CHAI/UPPER.CIF', 'folded complex', 'chai folded complex'),
])
def test_structure_kind_names_the_tool_in_the_path(collect, path, default, expected):
    assert collect.structure_kind(path, default) == expected


def test_structure_kind_stays_generic_when_no_tool_is_identifiable(collect):
    """The whole point: an unidentifiable artefact gets the generic label, never a guessed model."""
    assert collect.structure_kind('work/h04/mystery/out.cif', 'folded complex') == 'folded complex'
    assert collect.structure_kind('', 'diffused backbone') == 'diffused backbone'


def test_structure_kind_prefers_the_longest_matching_tool_name(collect):
    """'rfd4-proteina' contains 'rfd4'; the more specific name must win."""
    assert collect.structure_kind(
        'work/h02/rfd4-proteina/d.cif.gz', 'diffused backbone'
    ) == 'rfd4-proteina diffused backbone'


def test_collect_skips_a_campaign_with_no_tournament_state(collect, tmp_path):
    """A dir without state/jnana.json must collect empty, not raise (cf. collect_kg -> None)."""
    (tmp_path / 'state').mkdir()
    (tmp_path / 'work').mkdir()
    out = tmp_path / 'collected.json'
    collect.collect(str(tmp_path), str(out))
    d = json.loads(out.read_text())
    assert d['D']['hypotheses'] == []
    assert d['D']['kg'] is None


@pytest.mark.parametrize('label', INVENTED_LABELS)
def test_no_invented_model_names_in_the_collector_or_template(label):
    """Guard against re-hardcoding a model name as an artefact's provenance."""
    for f in (SCRIPTS / 'collect.py', TEMPLATE):
        assert label not in f.read_text(), f'{f.name} asserts {label!r} about unidentified output'
