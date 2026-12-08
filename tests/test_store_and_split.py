from triage_agent.data import store
from triage_agent.data.labels import load_label_map
from triage_agent.data.split import Example, eligible_examples, make_split, split_pairs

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


def corpus_with(conn, *issues):
    for n, created, *state in issues:
        item = api_issue(n, created, state=state[0] if state else "closed")
        store.upsert_corpus_issue(conn, store.issue_from_api(REPO, item))


def test_duplicate_pairs_need_an_earlier_closed_original_in_corpus():
    conn = store.connect(":memory:")
    corpus_with(
        conn, (1, "2026-01-01"), (2, "2026-02-01"), (3, "2026-03-01"), (4, "2026-04-01", "open")
    )
    store.upsert_duplicate(conn, REPO, 3, 1, "graphql")  # valid
    store.upsert_duplicate(conn, REPO, 2, 3, "comment")  # original is newer: leak
    store.upsert_duplicate(conn, REPO, 1, 999, "graphql")  # original not in corpus
    store.upsert_duplicate(conn, REPO, 4, 1, "timeline")  # duplicate still open
    pairs = store.duplicate_pairs(conn, REPO)
    assert [(p.duplicate, p.original, p.source) for p in pairs] == [(3, 1, "graphql")]
    assert pairs[0].created_at == "2026-03-01"


def test_timeline_marks_never_override_a_stronger_source():
    conn = store.connect(":memory:")
    store.upsert_duplicate(conn, REPO, 10, 1, "graphql")
    store.upsert_duplicate(conn, REPO, 11, 2, "comment")
    store.upsert_duplicate(conn, REPO, 12, None, "none")
    written = store.apply_duplicate_marks(conn, REPO, {10: 5, 11: 6, 12: 7, 13: 8})
    rows = conn.execute("SELECT number, original, source FROM duplicates ORDER BY number")
    assert [tuple(r) for r in rows] == [
        (10, 1, "graphql"),
        (11, 6, "timeline"),
        (12, 7, "timeline"),
        (13, 8, "timeline"),
    ]
    assert written == 3


def test_corpus_fetch_leaves_the_label_split_alone():
    conn = store.connect(":memory:")
    corpus_with(conn, (1, "2026-01-01"), (2, "2026-02-01"))
    assert store.all_issues(conn, REPO) == []
    assert store.corpus_numbers(conn, REPO) == [1, 2]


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


def test_pairs_split_on_the_holdout_cutoff():
    pairs = [
        store.DupPair(1, 0, "2024-06-27T23:59:59Z", "comment"),
        store.DupPair(2, 0, "2024-06-28T00:00:00Z", "graphql"),
    ]
    out = split_pairs(pairs, "2024-06-28T00:00:00Z")
    assert [p.duplicate for p in out["dev"]] == [1]
    assert [p.duplicate for p in out["holdout"]] == [2]
