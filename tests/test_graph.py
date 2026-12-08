import json
from types import SimpleNamespace

from tests.test_llm_client import make_response
from triage_agent.dups.search import Candidate, SearchResult
from triage_agent.graph.build import (
    CHECK_MISSING,
    CLASSIFY,
    CONFIRM_DUP,
    DRAFT,
    FIND_DUPS,
    RECURSION_LIMIT,
    build_graph,
    quoted_in,
    triage,
)
from triage_agent.graph.prompts import (
    CLASSIFY_SYSTEM,
    CONFIRM_DUPLICATE_SYSTEM,
    DRAFT_ASK_SYSTEM,
    MISSING_INFO_SYSTEM,
)

COMPLETE_BUG = "pytest 8.3.2\n```python\ndef test(): ...\n```\nTraceback: KeyError"
DEFAULT_ASK = '{"ask": "Could you share the full traceback?"}'


class ScriptedCompletions:
    """Answers per node, keyed by the system prompt, so tests don't depend on call order."""

    NODES = {
        CLASSIFY_SYSTEM: CLASSIFY,
        MISSING_INFO_SYSTEM: CHECK_MISSING,
        CONFIRM_DUPLICATE_SYSTEM: CONFIRM_DUP,
        DRAFT_ASK_SYSTEM: DRAFT,
    }

    def __init__(
        self,
        classify: list[str],
        missing: list[str] | None = None,
        confirm: list[str] = (),
        reasoning: str | None = None,
        draft: list[str] = (),
    ):
        self.reasoning = reasoning
        self.answers = {
            CLASSIFY_SYSTEM: list(classify),
            MISSING_INFO_SYSTEM: list(missing or []),
            CONFIRM_DUPLICATE_SYSTEM: list(confirm),
            DRAFT_ASK_SYSTEM: list(draft),
        }
        self.calls: list[str] = []
        self.kwargs: list[dict] = []

    def create(self, **kwargs):
        system = kwargs["messages"][0]["content"]
        self.calls.append(self.NODES[system])
        self.kwargs.append(kwargs)
        answers = self.answers[system]
        # most tests don't care what the draft sentence says, only that the call happened
        answer = answers.pop(0) if answers or system != DRAFT_ASK_SYSTEM else DEFAULT_ASK
        return make_response(answer, reasoning=self.reasoning)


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
        "draft_reply",
    } <= nodes
    # the human gate exists only in the served graph (ADR 0012)
    assert "human_review" not in nodes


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


def judged(detail: str, verdict: str) -> str:
    return json.dumps({"shared_detail": detail, "verdict": verdict})


def run_dups(confirm=(), classify=(BUG,), missing=(COMPLETE,), scores=(0.9, 0.5), **graph_kw):
    completions = ScriptedCompletions(list(classify), list(missing), list(confirm))
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    retriever = FakeRetriever(list(scores))
    graph = build_graph(client, retriever=retriever, **graph_kw)
    result = triage("t", COMPLETE_BUG, created_at="2024-01-01T00:00:00Z", number=99, graph=graph)
    return result, completions, retriever


def test_each_candidate_gets_its_own_call_and_the_rest_still_runs():
    result, completions, retriever = run_dups([judged("", "related"), judged("KeyError", "same")])
    assert completions.calls == [CONFIRM_DUP, CONFIRM_DUP, CLASSIFY, CHECK_MISSING]
    assert (result.duplicate_of, result.dup_status, result.dup_reason) == (
        8,
        "confirmed",
        "KeyError",
    )
    assert [(c["number"], c["verdict"]) for c in result.dup_candidates] == [
        (7, "related"),
        (8, "same"),
    ]
    # the quote is in the new issue's body, not in the fake candidate's ("body")
    assert (
        result.dup_candidates[1]["detail_in_new"],
        result.dup_candidates[1]["detail_in_candidate"],
    ) == (True, False)
    assert "body" not in result.dup_candidates[0]
    assert retriever.calls == [{"before": "2024-01-01T00:00:00Z", "k": 3, "exclude": 99}]
    assert [u["node"] for u in result.usages] == [
        FIND_DUPS,
        CONFIRM_DUP,
        CONFIRM_DUP,
        CLASSIFY,
        CHECK_MISSING,
    ]
    assert (result.label, result.route) == ("bug", "auto")


def test_confirm_requests_one_candidate_with_the_pair_schema():
    _, completions, _ = run_dups([judged("", "different"), judged("", "different")])
    confirm = [
        k for k, c in zip(completions.kwargs, completions.calls, strict=True) if c == CONFIRM_DUP
    ]
    assert [k["response_format"]["json_schema"]["name"] for k in confirm] == ["PairJudgement"] * 2
    assert all(k["max_tokens"] == 160 for k in confirm)
    assert "Earlier issue #7" in confirm[0]["messages"][1]["content"]
    assert "#8" not in confirm[0]["messages"][1]["content"]


def test_weak_best_match_skips_the_confirm_call():
    result, completions, _ = run_dups(scores=(0.3,), dup_threshold=0.5)
    assert completions.calls == [CLASSIFY, CHECK_MISSING]
    assert (result.duplicate_of, result.dup_status) == (None, "below_threshold")


def test_no_earlier_issues_means_no_confirm_call():
    result, completions, _ = run_dups(scores=())
    assert completions.calls == [CLASSIFY, CHECK_MISSING]
    assert result.dup_status == "no_candidates"


def test_related_is_not_a_proposal():
    result, _, _ = run_dups([judged("fixtures", "related"), judged("", "different")])
    assert (result.duplicate_of, result.dup_status) == (None, "rejected")


def test_two_same_verdicts_resolve_to_the_closer_candidate():
    result, _, _ = run_dups([judged("a", "same"), judged("b", "same")], scores=(0.9, 0.8))
    assert (result.duplicate_of, result.dup_status) == (7, "confirmed")


def test_one_unparseable_judgement_keeps_the_others():
    result, _, _ = run_dups(["not json", judged("KeyError", "same")])
    assert (result.duplicate_of, result.dup_status) == (8, "confirmed")
    assert result.dup_candidates[0]["verdict"] is None


def test_all_judgements_unparseable_drops_the_suggestion_but_not_the_run():
    result, completions, _ = run_dups(["not json", "nope"])
    assert completions.calls == [CONFIRM_DUP, CONFIRM_DUP, CLASSIFY, CHECK_MISSING]
    assert (result.duplicate_of, result.dup_status, result.route) == (None, "invalid", "auto")


def test_budget_stops_before_the_next_llm_call_and_keeps_partial_results():
    # fake usage: find 5 tokens, each llm call 12; after confirm + classify = 29 >= 25
    result, completions, _ = run_dups([judged("", "different")], scores=(0.9,), token_budget=25)
    assert completions.calls == [CONFIRM_DUP, CLASSIFY]
    assert (result.route, result.route_reason) == ("human", "token budget exceeded")
    assert (result.label, result.missing_info, result.dup_status) == ("bug", None, "rejected")


def test_budget_stop_between_candidates_is_not_a_rejection():
    # 5 + 12 = 17 < 20 allows a second confirm; 29 stops before the third
    result, completions, _ = run_dups(
        [judged("", "different"), judged("", "different")], scores=(0.9, 0.8, 0.7), token_budget=20
    )
    assert completions.calls == [CONFIRM_DUP, CONFIRM_DUP]
    assert (result.dup_status, result.duplicate_of) == ("skipped_budget", None)


def test_budget_already_spent_makes_no_llm_call_at_all():
    result, completions, _ = run_dups(token_budget=0)
    assert completions.calls == []
    assert (result.route, result.route_reason) == ("human", "token budget exceeded")
    assert (result.label, result.dup_status) == (None, "skipped_budget")


def test_longest_path_fits_the_step_limit():
    # every candidate judged plus a classify retry: the longest legal run
    result, completions, _ = run_dups(
        [judged("", "different")] * 3, classify=("bad", BUG), scores=(0.9, 0.8, 0.7)
    )
    assert completions.calls.count(CONFIRM_DUP) == 3 and result.route == "auto"
    assert RECURSION_LIMIT >= 10


def test_quoted_detail_must_really_occur_in_the_text():
    assert quoted_in("`--import-mode`", "use --Import-Mode=importlib")
    assert quoted_in("KeyError:   'x'", "raised KeyError: 'x' at")
    assert not quoted_in("", "anything")
    assert not quoted_in("ModuleNotFoundError", "ImportError")


def test_dup_search_is_off_without_a_retriever():
    result, calls = run(['{"label": "docs", "needs_human": false}'])
    assert calls == [CLASSIFY]
    assert (result.dup_status, result.dup_candidates) == ("disabled", [])


def test_thinking_confirm_gets_room_to_reason_and_k_widens_the_search():
    _, completions, retriever = run_dups(
        [judged("", "different")] * 4, scores=(0.9, 0.8, 0.7, 0.6), dup_k=4, confirm_thinking=True
    )
    confirm = [
        k for k, c in zip(completions.kwargs, completions.calls, strict=True) if c == CONFIRM_DUP
    ]
    assert len(confirm) == 4 and retriever.calls[0]["k"] == 4
    assert all(k["max_tokens"] == 2048 and "reasoning_effort" not in k for k in confirm)


def test_budget_counts_thinking_the_server_did_not_report():
    # reported: find 5 + confirm 12 = 17, under 100; the 300 reasoning chars (~100 tokens) are not
    completions = ScriptedCompletions([BUG], [COMPLETE], [judged("", "different")], "x" * 300)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    graph = build_graph(
        client, retriever=FakeRetriever([0.9]), token_budget=100, confirm_thinking=True
    )
    result = triage("t", COMPLETE_BUG, created_at="2024-01-01T00:00:00Z", graph=graph)
    assert completions.calls == [CONFIRM_DUP]
    assert result.route_reason == "token budget exceeded"


def test_dups_only_graph_judges_candidates_and_skips_labelling():
    # duplicate pairs are scored on duplicates alone: their classify/missing-info answers were
    # computed on every eval run and thrown away
    result, completions, _ = run_dups(
        [judged("", "different"), judged("KeyError", "same")], dups_only=True
    )
    assert completions.calls == [CONFIRM_DUP, CONFIRM_DUP]
    assert (result.duplicate_of, result.label) == (8, None)
    result, completions, _ = run_dups(scores=(), dups_only=True)
    assert completions.calls == [] and result.dup_status == "no_candidates"
