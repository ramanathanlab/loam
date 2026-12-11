"""Check that a skill's requirements.txt installs under a pip that refuses prereleases.

A bare `>=3.0` pin on a distribution PyPI only ships as a prerelease resolves on pip
26 (which falls back to a prerelease when nothing stable satisfies the pin) and fails
on pip 25, which is what `python3 -m venv` gives on Aurora. The failure is not a
warning: every skill's setup.sh runs `set -e`, so the install aborts and the skill is
simply unavailable on the System. Caught 2026-12-11 provisioning `visualization` on
Aurora, where it had passed on a laptop.

PyPI cannot be consulted from a test, so the distributions known to have no stable
release are listed here with the version pip would actually be offered.
"""

from pathlib import Path

import pytest
from packaging.requirements import Requirement

SKILLS = Path(__file__).resolve().parent.parent / 'skills'

# distribution -> the only version PyPI offers. Add an entry when a skill takes a
# dependency that has never had a stable release.
PRERELEASE_ONLY = {'pymol-open-source': '3.2.0a0'}


def requirement_lines(path: Path):
    """The requirement lines of a requirements.txt, without comments or blanks."""
    for line in path.read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if line:
            yield line


@pytest.mark.parametrize('requirements', sorted(SKILLS.rglob('requirements.txt')),
                         ids=lambda path: str(path.relative_to(SKILLS)))
def test_a_prerelease_only_dependency_is_pinned_so_every_pip_accepts_it(requirements):
    for line in requirement_lines(requirements):
        requirement = Requirement(line)
        offered = PRERELEASE_ONLY.get(requirement.name)
        if offered is None:
            continue
        # pip's rule, and the one `contains` does NOT model: a prerelease is
        # installable only when the specifier itself names one. packaging 26's
        # `contains(offered)` returns True even for a bare `>=3.0`, so asking it
        # alone would pass the very pin that broke Aurora.
        admits = bool(requirement.specifier.prereleases) and requirement.specifier.contains(
            offered, prereleases=True)
        assert admits, (
            f'{requirements.relative_to(SKILLS)} pins {line!r}, but the only version '
            f'PyPI ships is {offered}. A specifier that names no prerelease makes pip 25 '
            f'report "No matching distribution found" and abort setup.sh. '
            f'Name a prerelease in the specifier, e.g. >={offered.split("a")[0]}a0.'
        )
