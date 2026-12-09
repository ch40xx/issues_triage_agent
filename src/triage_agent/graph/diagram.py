"""The served graph as Mermaid, drawn from the compiled graph itself.

`make diagram` rewrites the block between the markers in README.md; a test fails when it's stale.
"""

import re
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from triage_agent.graph.build import build_graph

README = Path(__file__).resolve().parents[3] / "README.md"
START, END = "<!-- graph:start (make diagram) -->", "<!-- graph:end -->"
BLOCK = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)


def served_graph_mermaid() -> str:
    # the shape is fixed at build time, so placeholders for the db and checkpointer draw the
    # same graph the api serves; nothing is invoked, so no model or data is needed
    graph = build_graph(review=True, actions_db=":memory:", checkpointer=InMemorySaver())
    return graph.get_graph().draw_mermaid()


def readme_block() -> str:
    return f"{START}\n```mermaid\n{served_graph_mermaid().rstrip()}\n```\n{END}"


def update_readme(path: Path = README) -> bool:
    text = path.read_text()
    if not BLOCK.search(text):
        raise SystemExit(f"no {START} ... {END} markers in {path}")
    new = BLOCK.sub(lambda _: readme_block(), text)
    path.write_text(new)
    return new != text


if __name__ == "__main__":
    print("README.md diagram updated" if update_readme() else "README.md diagram already current")
