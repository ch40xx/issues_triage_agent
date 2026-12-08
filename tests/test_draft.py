"""draft_reply: a code template plus at most one model sentence, only when there is a reason."""

import json
from types import SimpleNamespace

import httpx
import openai

from tests.test_graph import (
    BUG,
    COMPLETE,
    COMPLETE_BUG,
    FakeRetriever,
    ScriptedCompletions,
    judged,
)
from triage_agent.graph.actions import MISSING_ITEMS, clean_ask
from triage_agent.graph.build import (
    CHECK_MISSING,
    CLASSIFY,
    DRAFT,
    build_graph,
    triage,
)
from triage_agent.graph.prompts import DRAFT_ASK_SYSTEM

NO_VERSION_BUG = "```python\ndef test(): ...\n```\nTraceback: KeyError"
ASK = "Could you paste the conftest.py that defines the failing fixture?"


def ask(text: str) -> str:
    return json.dumps({"ask": text})


def run(
    *,
    body=COMPLETE_BUG,
    classify=(BUG,),
    missing=(COMPLETE,),
    confirm=(),
    draft=(),
    scores=None,
    **graph_kw,
):
    completions = ScriptedCompletions(
        list(classify), list(missing), list(confirm), draft=list(draft)
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    retriever = FakeRetriever(list(scores)) if scores is not None else None
    graph = build_graph(client, retriever=retriever, **graph_kw)
    result = triage("t", body, created_at="2024-01-01T00:00:00Z", number=99, graph=graph)
    return result, completions


def draft_prompt(completions) -> str:
    i = completions.calls.index(DRAFT)
    messages = completions.kwargs[i]["messages"]
    assert messages[0]["content"] == DRAFT_ASK_SYSTEM  # issue text never in the system prefix
    return messages[1]["content"]


def test_complete_bug_without_duplicate_gets_no_comment_and_no_call():
    result, completions = run()
    assert completions.calls == [CLASSIFY, CHECK_MISSING]
    assert (result.proposed_comment, result.draft_status) == (None, "none")


def test_non_bug_gets_no_comment():
    result, completions = run(classify=('{"label": "feature", "needs_human": false}',))
    assert completions.calls == [CLASSIFY]
    assert result.proposed_comment is None


def test_human_routed_bug_has_no_missing_info_so_no_comment():
    result, completions = run(classify=('{"label": "bug", "needs_human": true}',))
    assert completions.calls == [CLASSIFY] and result.proposed_comment is None


def test_missing_version_lists_only_the_version_plus_the_tailored_ask():
    result, completions = run(body=NO_VERSION_BUG, draft=[ask(ASK)])
    assert completions.calls == [CLASSIFY, CHECK_MISSING, DRAFT]
    c = result.proposed_comment
    assert MISSING_ITEMS["version"] in c
    assert MISSING_ITEMS["repro"] not in c and MISSING_ITEMS["observed"] not in c
    assert ASK in c and "duplicate" not in c
    assert result.draft_status == "with_ask"
    assert result.usages[-1]["node"] == DRAFT
    assert MISSING_ITEMS["version"] in draft_prompt(completions)


def test_missing_repro_and_observed_per_the_llm_check():
    result, _ = run(missing=('{"has_repro": false, "has_observed_behaviour": false}',))
    c = result.proposed_comment
    assert MISSING_ITEMS["repro"] in c and MISSING_ITEMS["observed"] in c
    assert MISSING_ITEMS["version"] not in c


def test_duplicate_only_points_at_it_and_quotes_the_shared_detail_without_a_call():
    # the template already asks how it differs; a model sentence only repeated that
    result, completions = run(confirm=[judged("KeyError", "same")], scores=(0.9,))
    assert DRAFT not in completions.calls
    c = result.proposed_comment
    assert "possibly a duplicate of #7" in c and "`KeyError`" in c and "how it differs" in c
    assert "we need" not in c  # nothing is missing
    assert result.draft_status == "template_only"


def test_shared_detail_not_in_the_issue_is_left_out_of_the_comment():
    result, _ = run(confirm=[judged("ImportError in conftest", "same")], scores=(0.9,))
    assert "possibly a duplicate of #7." in result.proposed_comment
    assert "mention" not in result.proposed_comment


def test_missing_info_and_duplicate_together():
    result, completions = run(
        body=NO_VERSION_BUG, confirm=[judged("", "same")], scores=(0.9,), draft=[ask(ASK)]
    )
    c = result.proposed_comment
    assert MISSING_ITEMS["version"] in c and "possibly a duplicate of #7" in c and ASK in c
    assert completions.calls[-1] == DRAFT
    assert "#7" not in draft_prompt(completions)  # the ask is about missing info only


def test_rejected_candidates_mean_no_duplicate_line():
    result, completions = run(confirm=[judged("", "related")], scores=(0.9,))
    assert result.proposed_comment is None and DRAFT not in completions.calls


def test_parse_failure_sends_the_template_alone():
    result, _ = run(body=NO_VERSION_BUG, draft=["not json"])
    assert result.draft_status == "ask_invalid"
    assert MISSING_ITEMS["version"] in result.proposed_comment


def test_sentence_failing_a_guard_is_dropped_from_the_comment():
    bad = "See https://docs.pytest.org for how to report."
    result, _ = run(body=NO_VERSION_BUG, draft=[ask(bad)])
    assert result.draft_status == "ask_dropped"
    assert "https" not in result.proposed_comment


def test_over_budget_drafts_the_template_without_a_call():
    # classify 12 + missing 12 = 24: the guard let missing-info run, the draft sentence is skipped
    result, completions = run(body=NO_VERSION_BUG, token_budget=24)
    assert completions.calls == [CLASSIFY, CHECK_MISSING]
    assert result.draft_status == "ask_skipped_budget"
    assert MISSING_ITEMS["version"] in result.proposed_comment


def test_guard_rules():
    assert clean_ask("  Could you   share\nthe output? ", None) == "Could you share the output?"
    assert clean_ask("Is this the same as #7?", 7) == "Is this the same as #7?"
    assert clean_ask("Is this the same as #12?", 7) is None  # a number nobody checked
    assert clean_ask("Is this like #12?", None) is None
    assert clean_ask("Please read www.example.com first.", None) is None
    assert clean_ask("Please see [the docs](docs/x).", None) is None
    assert clean_ask("Could @nicoddemus confirm?", None) is None
    assert clean_ask("Could you share a pytest.ini with addopts?", None) is not None
    assert clean_ask("x" * 301, None) is None
    assert clean_ask("   ", None) is None


def test_guard_drops_what_github_would_turn_into_a_link_or_hide():
    for bad in [
        "Is this the same as GH-123?",  # github links GH-N
        "Is this the same as pytest-dev/pytest#123?",  # and owner/repo#N
        'Could you attach <img src="//evil.example/p.png"> here?',
        "Could you share the output <!-- hidden --> here?",
        "Please upload it to ftp://files.example.org/x.",
        "Please upload it to //evil.example/log.",
        "Please paste it at evil.example/log instead.",
        "Could you send it via mailto:dev@example.com?",  # schemes without //
        "Could you click javascript:alert(1) and paste the test?",
    ]:
        assert clean_ask(bad, 7) is None, bad
    # file names and inline code are what a good ask names; they must survive
    for ok in [
        "Could you share your pytest.ini and conftest.py?",
        "Could you paste the output of `pytest --version -p no:cacheprovider`?",
        "Could you share tests/unit/test_fixture.py and the full traceback?",
        "Could you run `pytest tests/test_x.py::test_a -p no:cacheprovider` and paste it?",
    ]:
        assert clean_ask(ok, None) == ok, ok


def test_shared_detail_with_backticks_is_not_quoted():
    # inner backticks would end the code span and let a link or mention render
    body = "x a` @octocat https://evil.example `b y"
    detail = "a` @octocat https://evil.example `b"
    result, _ = run(
        body=body,
        classify=('{"label": "feature", "needs_human": false}',),
        confirm=[judged(detail, "same")],
        scores=(0.9,),
    )
    c = result.proposed_comment
    assert "possibly a duplicate of #7." in c and "octocat" not in c and "evil" not in c


def test_model_error_on_the_draft_sentence_sends_the_template_alone():
    class DraftDown(ScriptedCompletions):
        def create(self, **kwargs):
            if kwargs["messages"][0]["content"] == DRAFT_ASK_SYSTEM:
                self.calls.append(DRAFT)
                raise openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
            return super().create(**kwargs)

    completions = DraftDown([BUG], [COMPLETE])
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    graph = build_graph(client)
    result = triage("t", NO_VERSION_BUG, created_at="2024-01-01T00:00:00Z", graph=graph)
    assert completions.calls == [CLASSIFY, CHECK_MISSING, DRAFT]
    assert result.draft_status == "ask_failed"
    assert MISSING_ITEMS["version"] in result.proposed_comment
    assert result.route == "auto"
