from triage_agent.data import store
from triage_agent.dups.index import RECIPES, build_embeddings, build_fts, issue_text
from triage_agent.dups.search import BM25Retriever, EmbeddingRetriever, fts_query
from triage_agent.llm.client import EmbedResult, Usage

REPO = "o/r"
TOPICS = ("fixture", "warning", "windows")


def fake_embed(texts, *, model):
    # one dimension per topic word: enough to make "same topic" mean "close"
    vectors = [[t.lower().count(w) + 0.01 for w in TOPICS] for t in texts]
    usage = Usage(
        model=model,
        prompt_tokens=len(texts),
        completion_tokens=0,
        reasoning_tokens=None,
        reasoning_chars=0,
        latency_ms=1.0,
        est_cost_usd=0.0,
    )
    fake_embed.calls += len(texts)
    return EmbedResult(vectors=vectors, usage=usage)


fake_embed.calls = 0


def corpus(conn):
    issues = [
        (1, "2020-01-01T00:00:00Z", "fixture scope is wrong", "a fixture problem"),
        (2, "2020-02-01T00:00:00Z", "warning filter ignored", "warning warning"),
        (3, "2020-03-01T00:00:00Z", "windows path crash", "on windows"),
        (4, "2020-04-01T00:00:00Z", "fixture teardown order", "fixture again"),
    ]
    for number, created, title, body in issues:
        item = {
            "number": number,
            "title": title,
            "body": body,
            "state": "closed",
            "created_at": created,
            "user": {},
            "labels": [],
        }
        store.upsert_corpus_issue(conn, store.issue_from_api(REPO, item))


def setup():
    conn = store.connect(":memory:")
    corpus(conn)
    build_embeddings(conn, REPO, RECIPES["title+body500"], model="m", embed_fn=fake_embed)
    build_fts(conn, REPO)
    return conn


def test_embedding_search_ranks_by_meaning_and_only_looks_back():
    conn = setup()
    r = EmbeddingRetriever(conn, REPO, "title+body500", "m", embed_fn=fake_embed)
    # a fixture question opened after everything: both fixture issues come first
    res = r.search("fixture is broken", "", before="2021-01-01", k=2)
    assert {c.number for c in res.candidates} == {1, 4}
    assert res.usage is not None and res.usage["node"] == "find_duplicates"
    # opened before #4 existed, and #1 is itself: no fixture issue is visible
    res = r.search("fixture is broken", "", before="2020-04-01T00:00:00Z", k=3, exclude=1)
    assert {c.number for c in res.candidates} == {2, 3}


def test_k_is_capped_by_how_many_issues_are_earlier():
    conn = setup()
    r = EmbeddingRetriever(conn, REPO, "title+body500", "m", embed_fn=fake_embed)
    assert len(r.search("x", "", before="2020-01-15", k=10).candidates) == 1
    assert r.search("x", "", before="2019-01-01", k=10).candidates == []


def test_bm25_search_respects_time_filter_and_exclusion():
    conn = setup()
    r = BM25Retriever(conn, REPO)
    res = r.search("windows crash", "", before="2021-01-01", k=3)
    assert res.candidates[0].number == 3
    assert r.search("windows crash", "", before="2021-01-01", k=3, exclude=3).candidates == []
    assert r.search("windows crash", "", before="2020-02-15", k=3).candidates == []
    assert res.usage is None


def test_reindex_only_embeds_changed_text():
    conn = setup()
    before = fake_embed.calls
    stats = build_embeddings(conn, REPO, RECIPES["title+body500"], model="m", embed_fn=fake_embed)
    assert stats["embedded"] == 0 and fake_embed.calls == before
    conn.execute("UPDATE corpus SET body='changed' WHERE number=2")
    stats = build_embeddings(conn, REPO, RECIPES["title+body500"], model="m", embed_fn=fake_embed)
    assert stats["embedded"] == 1


def test_fts_query_quotes_terms_so_issue_text_cant_inject_syntax():
    q = fts_query('Crash: "NEAR(a b)" OR the -x AND fixture fixture')
    assert q == '"crash" OR "near" OR "fixture"'


def test_title_only_recipe_ignores_body():
    assert issue_text("t", "long body", RECIPES["title"]) == "t"
    assert issue_text("t", "b" * 900, RECIPES["title+body500"]).startswith("t\n\nbbb")
