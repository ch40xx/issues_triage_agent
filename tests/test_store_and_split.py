from triage_agent.data import store
from triage_agent.data.labels import load_label_map
from triage_agent.data.split import Example, eligible_examples, make_split

REPO = "pytest-dev/pytest"


def api_issue(number, created, labels=("type: bug",), state="closed", **extra):
    return {
        "number": number,
        "title": f"issue {number}",
        "body": "body",
        "state": state,
        "state_reason": extra.pop("state_reason", "completed" if state == "closed" else None),
        "created_at": created,
        "closed_at": None,
        "user": {"login": "reporter", "type": "User"},
        "author_association": extra.pop("author_association", "NONE"),
        "labels": [{"name": n} for n in labels],
        "type": None,
        **extra,
    }


def test_upsert_roundtrip_and_rerun_is_idempotent():
    conn = store.connect(":memory:")
    issue = store.issue_from_api(REPO, api_issue(1, "2026-01-01T00:00:00Z"))
    store.upsert_issue(conn, issue)
    store.upsert_issue(conn, issue)
    assert store.get_issue(conn, REPO, 1) == issue
    assert len(store.all_issues(conn, REPO)) == 1


def test_type_events_from_timeline_keeps_only_type_events():
    timeline = [
        {
            "event": "labeled",
            "label": {"name": "type: bug"},
            "actor": {"login": "m", "type": "User"},
        },
        {"event": "commented", "body": "hi"},
        {"event": "issue_type_added", "actor": {"login": "m", "type": "User"}},
    ]
    events = store.type_events_from_timeline(timeline)
    assert [(e.kind, e.name) for e in events] == [("label", "type: bug"), ("issue_type", None)]


def test_duplicate_pairs_need_an_earlier_original_in_store():
    conn = store.connect(":memory:")
    for n, created in [(1, "2026-01-01"), (2, "2026-02-01"), (3, "2026-03-01")]:
        store.upsert_issue(conn, store.issue_from_api(REPO, api_issue(n, created)))
    store.upsert_duplicate(conn, REPO, 3, 1, "graphql")  # valid
    store.upsert_duplicate(conn, REPO, 2, 3, "comment")  # original is newer: leak
    store.upsert_duplicate(conn, REPO, 1, 999, "graphql")  # original not fetched
    assert store.duplicate_pairs(conn, REPO) == [(3, 1)]


def test_split_is_temporal_and_excludes_ineligible():
    conn = store.connect(":memory:")
    lm = load_label_map()
    rows = [
        api_issue(1, "2026-01-01"),
        api_issue(2, "2026-02-01"),
        api_issue(3, "2026-03-01", state="open"),
        api_issue(4, "2026-04-01", author_association="MEMBER"),
        api_issue(5, "2026-05-01"),
    ]
    maint = store.TypeEvent("label", "type: bug", "maint", "User", None)
    for row in rows:
        store.upsert_issue(conn, store.issue_from_api(REPO, row))
        store.replace_type_events(conn, REPO, row["number"], [maint])

    examples, reasons = eligible_examples(conn, REPO, lm)
    assert [e.number for e in examples] == [5, 2, 1]
    assert reasons["open"] == 1 and reasons["maintainer_author"] == 1

    split = make_split(examples, holdout_size=1)
    assert [e.number for e in split["holdout"]] == [5]
    assert [e.number for e in split["dev"]] == [2, 1]


def test_make_split_orders_newest_first_regardless_of_input():
    ex = [Example(1, "bug", "2026-01-01"), Example(2, "bug", "2026-03-01")]
    assert make_split(ex, 1)["holdout"][0].number == 2
