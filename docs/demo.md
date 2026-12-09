# Demo script (about 2 minutes)

A shot list for the screen recording. Every command was dry-run on the M7 branch. Run it on a machine with
the pytest data (`data/triage.sqlite` with issues, corpus and embeddings), host Ollama with `qwen3.5:9b` and
`nomic-embed-text`, and an empty review queue. To start clean without losing data, record against copies:
`TRIAGE_DB`/`CHECKPOINT_DB` can't be overridden in Compose, so copy `data/` into a fresh clone instead.

The terminal part (health → triage → approve → 409 → `actions` → the M5 table, about 75 s) is scripted in
[`demo.tape`](demo.tape) and rendered with [VHS](https://github.com/charmbracelet/vhs): run `vhs docs/demo.tape`
from the root of a clone holding a copy of `data/`. The README and Claude Code (MCP) shots are screen captures.

The demo issue is holdout **#13319**: in the M5 run the agent labelled it `bug`, flagged missing info and
proposed a duplicate. A live run can differ from the eval pass (no fixed seed when served).

In the dry run the agent proposed #1187, but MCP `find_similar(13319)` ranks #11902, #12550 and #1607 on
top. The MCP tool ranks by the stored document vector, while the agent searches with a query prefix (ADR
0014). With `k = 10` it lists #1187 sixth; ask for that, or say so on camera.

| time | show | say |
|---|---|---|
| 0:00–0:15 | README top: the status line and the architecture diagram | "Issue triage for pytest. A model makes four judgements, code does the rest, and a person approves every write." |
| 0:15–0:30 | `make up`, then `curl -s localhost:8000/health` | "API in Docker Compose; the model runs on the host's Ollama." |
| 0:30–0:55 | triage #13319 (command 1), the pending proposal piped through `jq` | "Label, missing info found by a regex plus one judgement, a duplicate candidate with the detail both issues share, and a drafted reply. It's paused: nothing has been written." |
| 0:55–1:15 | approve with an edited comment (command 2), then send it again (409) | "The decision is per action. Writes go to a local table under an idempotency key, so a retry can't write twice." |
| 1:15–1:25 | the `actions` rows (command 3) | "This is where a GitHub write would go; it never touches the real repo." |
| 1:25–1:45 | Claude Code in this repo: "find issues similar to #13319" (MCP `find_similar`) | "The same issue store over a read-only MCP server. No labels in any result, so eval subagents can't look up the answers." |
| 1:45–2:00 | `evals/results/m5-holdout.md`, the labels and missing-info tables | "On 100 held-out issues: no label gain over one prompt, 7 of 17 incomplete reports found against 1, at 5.5× the tokens. Every number in the README comes from these files." |

## Commands

```sh
# 1: triage a stored issue; keep the run id
curl -s -X POST localhost:8000/triage -H 'content-type: application/json' -d '{"number": 13319}' | jq

# 2: approve the label, replace the comment; the second send returns 409
curl -s -X POST localhost:8000/runs/<run_id>/decision -H 'content-type: application/json' \
     -d '{"label": "approve", "comment": {"text": "Thanks! Which pytest version is this on?"}}' | jq
curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost:8000/runs/<run_id>/decision \
     -H 'content-type: application/json' -d '{"label": "approve", "comment": "approve"}'

# 3: what got written
sqlite3 -header data/triage.sqlite 'SELECT issue, action, source, payload FROM actions ORDER BY id DESC LIMIT 2'
```
