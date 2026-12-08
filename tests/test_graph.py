from types import SimpleNamespace

from tests.test_llm_client import make_response
from triage_agent.dups.search import Candidate, SearchResult
from triage_agent.graph.build import (
    CHECK_MISSING,
    CLASSIFY,
    CONFIRM_DUP,
    FIND_DUPS,
    build_graph,
    triage,
)
from triage_agent.graph.prompts import (
    CLASSIFY_SYSTEM,
    CONFIRM_DUPLICATE_SYSTEM,
    MISSING_INFO_SYSTEM,
)

COMPLETE_BUG = "pytest 8.3.2\n```python\ndef test(): ...\n```\nTraceback: KeyError"


class ScriptedCompletions:
    """Answers per node, keyed by the system prompt, so tests don't depend on call order."""

    NODES = {
        CLASSIFY_SYSTEM: CLASSIFY,
        MISSING_INFO_SYSTEM: CHECK_MISSING,
        CONFIRM_DUPLICATE_SYSTEM: CONFIRM_DUP,
    }

    def __init__(
        self, classify: list[str], missing: list[str] | None = None, confirm: list[str] = ()
    ):
        self.answers = {
            CLASSIFY_SYSTEM: list(classify),
            MISSING_INFO_SYSTEM: list(missing or []),
            CONFIRM_DUPLICATE_SYSTEM: list(confirm),
        }
        self.calls: list[str] = []

    def create(self, **kwargs):
        system = kwargs["messages"][0]["content"]
        self.calls.append(self.NODES[system])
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
    assert {
        "prepare",
        "find_duplicates",
        "confirm_duplicate",
        "classify",
        "check_version",
        "check_missing_info",
        "budget_exceeded",
        "finalize",
    } <= nodes


class FakeRetriever:
    name = "fake"

    def __init__(self, scores: list[float]):
        self.scores = scores
        self.calls: list[dict] = []

    def search(self, title, body, *, before, k, exclude=None):
        self.calls.append({"before": before, "k": k, "exclude": exclude})
        cands = [
            Candidate(7 + i, f"earlier {7 + i}", "body", "2020-01-01", s)
            for i, s in enumerate(self.scores[:k])
        ]
        usage = {"node": FIND_DUPS, "prompt_tokens": 5, "completion_tokens": 0, "latency_ms": 1.0}
        return SearchResult(cands, usage)


BUG = '{"label": "bug", "needs_human": false}'
COMPLETE = '{"has_repro": true, "has_observed_behaviour": true}'


def run_dups(confirm=(), classify=(BUG,), missing=(COMPLETE,), scores=(0.9, 0.5), **graph_kw):
    completions = ScriptedCompletions(list(classify), list(missing), list(confirm))
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    retriever = FakeRetriever(list(scores))
    graph = build_graph(client, retriever=retriever, **graph_kw)
    result = triage("t", COMPLETE_BUG, created_at="2024-01-01T00:00:00Z", number=99, graph=graph)
    return result, completions.calls, retriever


def test_confirmed_duplicate_names_a_candidate_and_the_rest_still_runs():
    result, calls, retriever = run_dups(['{"reason": "same crash", "duplicate_of": 8}'])
    assert calls == [CONFIRM_DUP, CLASSIFY, CHECK_MISSING]
    assert (result.duplicate_of, result.dup_status, result.dup_reason) == (
        8,
        "confirmed",
        "same crash",
    )
    assert [c["number"] for c in result.dup_candidates] == [7, 8]
    assert "body" not in result.dup_candidates[0]
    assert retriever.calls == [{"before": "2024-01-01T00:00:00Z", "k": 3, "exclude": 99}]
    assert [u["node"] for u in result.usages] == [FIND_DUPS, CONFIRM_DUP, CLASSIFY, CHECK_MISSING]
    assert (result.label, result.route) == ("bug", "auto")


def test_weak_best_match_skips_the_confirm_call():
    result, calls, _ = run_dups(scores=(0.3,), dup_threshold=0.5)
    assert calls == [CLASSIFY, CHECK_MISSING]
    assert (result.duplicate_of, result.dup_status) == (None, "below_threshold")


def test_no_earlier_issues_means_no_confirm_call():
    result, calls, _ = run_dups(scores=())
    assert calls == [CLASSIFY, CHECK_MISSING]
    assert result.dup_status == "no_candidates"


def test_rejection_and_hallucinated_numbers_never_become_proposals():
    result, _, _ = run_dups(['{"reason": "different", "duplicate_of": null}'])
    assert (result.duplicate_of, result.dup_status) == (None, "rejected")
    result, _, _ = run_dups(['{"reason": "see #1234", "duplicate_of": 1234}'])
    assert (result.duplicate_of, result.dup_status) == (None, "invalid")


def test_unparseable_confirm_drops_the_suggestion_but_not_the_run():
    result, calls, _ = run_dups(["not json"])
    assert calls == [CONFIRM_DUP, CLASSIFY, CHECK_MISSING]
    assert (result.duplicate_of, result.dup_status, result.route) == (None, "invalid", "auto")


def test_budget_stops_before_the_next_llm_call_and_keeps_partial_results():
    # fake usage: find 5 tokens, each llm call 12; after confirm + classify = 29 >= 25
    result, calls, _ = run_dups(['{"reason": "r", "duplicate_of": null}'], token_budget=25)
    assert calls == [CONFIRM_DUP, CLASSIFY]
    assert (result.route, result.route_reason) == ("human", "token budget exceeded")
    assert (result.label, result.missing_info, result.dup_status) == ("bug", None, "rejected")


def test_budget_already_spent_makes_no_llm_call_at_all():
    result, calls, _ = run_dups(token_budget=0)
    assert calls == []
    assert (result.route, result.route_reason) == ("human", "token budget exceeded")
    assert (result.label, result.dup_status) == (None, "skipped_budget")


def test_dup_search_is_off_without_a_retriever():
    result, calls = run(['{"label": "docs", "needs_human": false}'])
    assert calls == [CLASSIFY]
    assert (result.dup_status, result.dup_candidates) == ("disabled", [])
