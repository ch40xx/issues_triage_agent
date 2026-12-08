from types import SimpleNamespace

from tests.test_llm_client import make_response
from triage_agent.graph.build import (
    CHECK_MISSING,
    CLASSIFY,
    build_graph,
    triage,
)
from triage_agent.graph.prompts import CLASSIFY_SYSTEM, MISSING_INFO_SYSTEM

COMPLETE_BUG = "pytest 8.3.2\n```python\ndef test(): ...\n```\nTraceback: KeyError"


class ScriptedCompletions:
    """Answers per node, keyed by the system prompt, so tests don't depend on call order."""

    def __init__(self, classify: list[str], missing: list[str] | None = None):
        self.answers = {CLASSIFY_SYSTEM: list(classify), MISSING_INFO_SYSTEM: list(missing or [])}
        self.calls: list[str] = []

    def create(self, **kwargs):
        system = kwargs["messages"][0]["content"]
        self.calls.append(CLASSIFY if system == CLASSIFY_SYSTEM else CHECK_MISSING)
        return make_response(self.answers[system].pop(0))


def run(classify, missing=None, body=COMPLETE_BUG, **kwargs):
    completions = ScriptedCompletions(classify, missing)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return triage("title", body, client=client, **kwargs), completions.calls


def test_non_bug_makes_one_llm_call_and_skips_missing_info():
    result, calls = run(['{"label": "docs", "needs_human": false}'])
    assert calls == [CLASSIFY]
    assert (result.label, result.missing_info, result.route) == ("docs", False, "auto")


def test_complete_bug_runs_both_llm_nodes():
    result, calls = run(
        ['{"label": "bug", "needs_human": false}'],
        ['{"has_repro": true, "has_observed_behaviour": true}'],
    )
    assert calls == [CLASSIFY, CHECK_MISSING]
    assert (result.label, result.missing_info, result.route) == ("bug", False, "auto")


def test_missing_version_found_by_code_overrides_llm_flags():
    result, _ = run(
        ['{"label": "bug", "needs_human": false}'],
        ['{"has_repro": true, "has_observed_behaviour": true}'],
        body="def test(): ...\nTraceback: KeyError",
    )
    assert result.missing_info is True


def test_missing_repro_per_llm():
    result, _ = run(
        ['{"label": "bug", "needs_human": false}'],
        ['{"has_repro": false, "has_observed_behaviour": true}'],
    )
    assert result.missing_info is True


def test_parse_failure_retries_once_then_succeeds():
    result, calls = run(["not json", '{"label": "feature", "needs_human": false}'])
    assert calls == [CLASSIFY, CLASSIFY]
    assert (result.label, result.route) == ("feature", "auto")


def test_parse_failure_twice_routes_to_human():
    result, calls = run(["nope", "still nope"])
    assert calls == [CLASSIFY, CLASSIFY]
    assert result.route == "human"
    assert result.label is None
    assert "invalid" in result.route_reason


def test_needs_human_routes_to_human_and_skips_missing_info():
    result, calls = run(['{"label": "bug", "needs_human": true}'])
    assert calls == [CLASSIFY]
    assert result.route == "human"


def test_missing_info_parse_failure_routes_to_human():
    result, _ = run(['{"label": "bug", "needs_human": false}'], ["garbage"])
    assert result.route == "human"
    assert result.missing_info is None


def test_step_limit_routes_to_human_instead_of_raising():
    result, _ = run(
        ['{"label": "bug", "needs_human": false}'],
        ['{"has_repro": true, "has_observed_behaviour": true}'],
        recursion_limit=2,
    )
    assert (result.route, result.route_reason) == ("human", "step limit reached")


def test_usages_have_one_tagged_entry_per_llm_call():
    result, _ = run(
        ['{"label": "bug", "needs_human": false}'],
        ['{"has_repro": true, "has_observed_behaviour": true}'],
    )
    assert [u["node"] for u in result.usages] == [CLASSIFY, CHECK_MISSING]
    assert all(u["prompt_tokens"] == 10 for u in result.usages)


def test_graph_compiles_with_expected_nodes():
    nodes = set(build_graph().get_graph().nodes)
    assert {"prepare", "classify", "check_version", "check_missing_info", "finalize"} <= nodes
