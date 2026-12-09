# terminal part of the demo (docs/demo.md), rendered by vhs: `vhs docs/demo.tape` from the repo root.
# needs the pytest data in ./data, host ollama with qwen3.5:9b + nomic-embed-text, port 8000 free.
# it triages and approves for real: run it in a copy (fresh clone + copied data/), not your working store

Output demo.mp4

Set Shell bash
Set FontFamily "Hack"
Set FontSize 17
Set Width 1280
Set Height 720
Set Padding 24
Set TypingSpeed 25ms
Set Theme "Dracula"

# setup off camera: start the api, wait for healthy, load the model so the first call isn't a cold start
Hide
Type `export PS1='$ ' api=localhost:8000 json='content-type: application/json' && clear` Enter
Type `make up >/dev/null 2>&1 && until [ "$(docker inspect -f '{{.State.Health.Status}}' $(docker compose ps -q api))" = healthy ]; do sleep 1; done; curl -s localhost:11434/api/generate -d '{"model": "qwen3.5:9b", "keep_alive": "15m"}' >/dev/null; clear` Enter
Wait@600s /\$\s*$/
Show

Type "# issue triage for pytest. the API runs in Docker Compose, the model on the host's Ollama" Enter
Sleep 1s
Type `docker compose ps --format 'table {{.Service}}\t{{.Status}}'; curl -s $api/health; echo` Enter
Sleep 3s

Type "# triage a real held-out issue (#13319), as it was opened" Enter
Type `curl -s -X POST $api/triage -H "$json" -d '{"number": 13319}' > run.json` Enter
Wait@120s /\$\s*$/
Type `jq '{status} + (.proposal | {label, missing_info, duplicate_of, dup_reason})' run.json` Enter
Sleep 4s
Type "# and the drafted reply" Enter
Type `jq -r .proposal.comment run.json` Enter
Sleep 7s

Type "# paused: nothing is written until a person decides. approve the label, edit the reply" Enter
Type `R=$(jq -r .run_id run.json)` Enter
Type `curl -s -X POST $api/runs/$R/decision -H "$json" -d '{"label": "approve", "comment": {"text": "Thanks! Which pytest version is this on?"}}' | jq -c '.status, .applied[]'` Enter
Sleep 5s

Type "# send the same decision again: refused, nothing is written twice" Enter
Type `curl -s -w ' -> %{http_code}\n' -X POST $api/runs/$R/decision -H "$json" -d '{"label": "approve", "comment": "approve"}'` Enter
Sleep 2s
Type "# the writes land in a local actions table, never on GitHub" Enter
Type `sqlite3 -box data/triage.sqlite 'SELECT issue, action, source, payload FROM actions WHERE issue = 13319'` Enter
Sleep 5s

Type "clear" Enter
Type "# does it beat one prompt? 100 held-out issues, 3 seeded passes each" Enter
Type `sed -n '/^## Labels/,/^n = 44/p' evals/results/m5-holdout.md | grep -v -e '^$' -e 'per pass'` Enter
Sleep 6s
Type "# labels: no measurable gain. missing info: 7 of 17 found vs 1. cost: 5.5x the tokens" Enter
Sleep 6s

# teardown off camera
Hide
Type "make down >/dev/null 2>&1" Enter
Wait@120s /\$\s*$/
