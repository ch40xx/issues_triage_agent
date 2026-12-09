"""The mcp server through a real client: in memory for the tools, over stdio for the entry point."""

import hashlib
import sqlite3
import sys
from pathlib import Path

import httpx
import openai
import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError
from langgraph.types import Command

from tests.test_dups_search import REPO, corpus, fake_embed
from tests.test_review import APPROVE_ALL, started
from tests.test_review import REPO as SERVED_REPO
from triage_agent.data import store
from triage_agent.dups.index import DEFAULT_RECIPE, RECIPES, build_embeddings, build_fts
from triage_agent.mcp_server import BODY_CAP, MAX_RESULTS, create_server, read_only

ROADMAP_TOOLS = {"search_issues", "get_issue", "find_similar"}
REVIEW_TOOLS = {"list_pending_runs", "get_run"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def no_embed(texts, *, model):
    raise AssertionError("a stored vector should have been enough")


def down_embed(texts, *, model):
    raise openai.APIConnectionError(request=httpx.Request("POST", "http://localhost:11434"))


@pytest.fixture
def db(tmp_path) -> str:
    path = str(tmp_path / "triage.sqlite")
    conn = store.connect(path)
    corpus(conn)
    long_body = "warning " * 1000
    conn.execute("UPDATE corpus SET body=? WHERE number=2", (long_body,))
    # #4 was closed as a duplicate of #1: ground truth the server must never show
    conn.execute("UPDATE corpus SET state_reason='duplicate' WHERE number=4")
    store.upsert_duplicate(conn, REPO, 4, 1, "graphql")
    conn.commit()
    build_embeddings(conn, REPO, RECIPES[DEFAULT_RECIPE], model="m", embed_fn=fake_embed)
    build_fts(conn, REPO)
    conn.close()
    return path


def server(db, embed_fn=fake_embed, **kw):
    return create_server(db, repo=REPO, embed_model="m", embed_fn=embed_fn, **kw)


async def call(srv, tool: str, **args):
    async with Client(srv) as client:
        return (await client.call_tool(tool, args)).structured_content


def numbers(result) -> list[int]:
    return [h["number"] for h in result["hits"]]


@pytest.mark.anyio
async def test_only_the_three_read_only_tools_by_default(db):
    async with Client(server(db, review=False)) as client:
        tools = await client.list_tools()
    assert {t.name for t in tools} == ROADMAP_TOOLS
    assert all(t.annotations.read_only_hint for t in tools)


@pytest.mark.anyio
async def test_get_issue_shows_text_but_no_ground_truth(db):
    issue = await call(server(db), "get_issue", number=4)
    assert issue["title"] == "fixture teardown order"
    assert issue["url"] == f"https://github.com/{REPO}/issues/4"
    # the duplicate mark and close reason are the eval answer key (ADR 0014)
    assert "duplicate" not in str(issue)
    assert "state_reason" not in issue and "duplicate_of" not in issue


@pytest.mark.anyio
async def test_get_issue_caps_the_body(db):
    issue = await call(server(db), "get_issue", number=2)
    assert len(issue["body"]) == BODY_CAP and issue["body_truncated"]


@pytest.mark.anyio
async def test_unknown_issue_is_a_tool_error(db):
    with pytest.raises(ToolError, match="#999 is not in the store"):
        await call(server(db), "get_issue", number=999)


@pytest.mark.anyio
async def test_search_issues_is_keyword_ranked_and_capped(db):
    result = await call(server(db), "search_issues", query="windows crash", limit=500)
    assert result["retriever"] == "bm25"
    assert numbers(result)[0] == 3
    assert len(result["hits"]) <= MAX_RESULTS
    assert all(len(h["snippet"]) <= 200 for h in result["hits"])


@pytest.mark.anyio
async def test_find_similar_by_number_uses_the_stored_vector_and_looks_back(db):
    srv = server(db, embed_fn=no_embed)
    earlier = await call(srv, "find_similar", number=4, k=3)
    # #1 is the only fixture issue opened before #4; #4 itself never comes back
    assert earlier["retriever"] == f"embed:{DEFAULT_RECIPE}:stored"
    assert numbers(earlier)[0] == 1
    assert 4 not in numbers(earlier)
    assert all(n < 4 for n in numbers(earlier))
    anytime = await call(srv, "find_similar", number=1, k=3, earlier_only=False)
    assert numbers(anytime)[0] == 4


@pytest.mark.anyio
async def test_find_similar_by_text_embeds_or_falls_back_to_keywords(db):
    up = await call(server(db), "find_similar", text="fixture is broken", k=2)
    assert up["retriever"].startswith("embed:")
    assert set(numbers(up)) == {1, 4}
    down = await call(server(db, embed_fn=down_embed), "find_similar", text="windows crash")
    assert down["retriever"] == "bm25" and numbers(down)[0] == 3


@pytest.mark.anyio
@pytest.mark.parametrize("args", [{}, {"number": 1, "text": "fixture"}])
async def test_find_similar_needs_exactly_one_query(db, args):
    with pytest.raises(ToolError, match="exactly one"):
        await call(server(db), "find_similar", **args)


@pytest.mark.anyio
async def test_tools_leave_the_store_untouched(db):
    before = hashlib.sha256(Path(db).read_bytes()).hexdigest()
    srv = server(db)
    await call(srv, "search_issues", query="fixture")
    await call(srv, "get_issue", number=1)
    await call(srv, "find_similar", number=4)
    await call(srv, "find_similar", text="warning")
    assert hashlib.sha256(Path(db).read_bytes()).hexdigest() == before
    with read_only(db) as conn, pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM corpus")


@pytest.mark.anyio
async def test_stdio_entry_point_keeps_stdout_for_the_protocol(db):
    # a stray print on stdout would break this handshake before any tool runs
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "triage_agent.mcp_server"],
        env={"TRIAGE_DB": db, "TRIAGE_MCP_REVIEW": "0"},
    )
    async with Client(transport) as client:
        tools = await client.list_tools()
        # the entry point serves the real repo, which this tmp store doesn't hold
        with pytest.raises(ToolError, match="not in the store"):
            await client.call_tool("get_issue", {"number": 1})
    assert {t.name for t in tools} == ROADMAP_TOOLS


# experimental review queue (ADR 0014)


@pytest.fixture
def queue(tmp_path):
    paths = type("P", (), {})()
    paths.checkpoints = str(tmp_path / "checkpoints.sqlite")
    paths.actions = str(tmp_path / "triage.sqlite")
    conn = store.connect(paths.actions)
    store.add_run(conn, "run-1", SERVED_REPO, 99, "fixture teardown crashes")
    store.add_run(conn, "run-2", SERVED_REPO, 98, "fixture teardown crashes")
    conn.close()
    started(paths, run_id="run-1")
    graph, cfg, _ = started(paths, run_id="run-2", number=98)
    graph.invoke(Command(resume=APPROVE_ALL), cfg)
    return paths


def dump(path: str) -> list[str]:
    # contents, not bytes: the fixture's open wal-mode savers fold their log into the file
    # whenever they get garbage-collected, which changes the bytes but not the data
    conn = sqlite3.connect(path)
    try:
        return list(conn.iterdump())
    finally:
        conn.close()


def review_server(paths):
    return create_server(
        paths.actions, repo=SERVED_REPO, checkpoint_db=paths.checkpoints, review=True
    )


@pytest.mark.anyio
async def test_review_tools_only_behind_the_flag(queue):
    async with Client(review_server(queue)) as client:
        names = {t.name for t in await client.list_tools()}
    assert names == ROADMAP_TOOLS | REVIEW_TOOLS
    assert not {"decide", "approve"} & names


@pytest.mark.anyio
async def test_pending_runs_list_the_paused_run_with_its_proposal(queue):
    before = dump(queue.checkpoints)
    result = await call(review_server(queue), "list_pending_runs")
    runs = result["result"]
    assert [r["run_id"] for r in runs] == ["run-1"]  # run-2 is decided
    assert runs[0]["status"] == "pending" and runs[0]["proposal"]["label"] == "bug"
    assert dump(queue.checkpoints) == before


@pytest.mark.anyio
async def test_get_run_shows_a_decided_run(queue):
    run = await call(review_server(queue), "get_run", run_id="run-2")
    assert run["status"] == "done" and run["decision"] is not None


@pytest.mark.anyio
async def test_unknown_run_is_a_tool_error(queue):
    with pytest.raises(ToolError, match="no run nope"):
        await call(review_server(queue), "get_run", run_id="nope")


@pytest.mark.anyio
async def test_no_checkpoint_file_means_an_empty_queue(queue, tmp_path):
    srv = create_server(
        queue.actions,
        repo=SERVED_REPO,
        checkpoint_db=tmp_path / "missing.sqlite",
        review=True,
    )
    assert (await call(srv, "list_pending_runs"))["result"] == []
