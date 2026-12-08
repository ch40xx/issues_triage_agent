"""Missing-info rubric, shared by human labelling, model labelling, the baseline and the agent.

Bump VERSION whenever the criteria change: labels are stored per version, so old labels
can't silently mix with new ones.
"""

VERSION = "v2"

# v2 follows pytest's own bug template (pytest + OS versions, pip list, "minimal example if
# possible"): python version isn't required, and a repro only has to be attemptable
REPRO = """\
a reproduction a maintainer could attempt without asking: code, a command plus a described
   project layout, or an external repo with steps to run"""
OBSERVED = """\
the observed behaviour: a traceback, error output, or a concrete description of what went
   wrong"""
PYTEST_VERSION = "the pytest version (stated, in `pip list` output, or in a test-session header)"

# the agent checks criterion 3 with code (triage_agent.versions); the text stays identical so the
# baseline prompt hash doesn't move
CRITERIA = f"""\
1. {REPRO},
2. {OBSERVED},
3. {PYTEST_VERSION}.
Python and OS versions are NOT required."""
