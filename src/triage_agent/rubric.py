"""Missing-info rubric, shared by human labelling, model labelling and the baseline prompt.

Bump VERSION whenever the criteria change: labels are stored per version, so old labels
can't silently mix with new ones.
"""

VERSION = "v2"

# v2 follows pytest's own bug template (pytest + OS versions, pip list, "minimal example if
# possible"): python version isn't required, and a repro only has to be attemptable
CRITERIA = """\
1. a reproduction a maintainer could attempt without asking: code, a command plus a described
   project layout, or an external repo with steps to run,
2. the observed behaviour: a traceback, error output, or a concrete description of what went
   wrong,
3. the pytest version (stated, in `pip list` output, or in a test-session header).
Python and OS versions are NOT required."""
