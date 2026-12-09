import pytest

from triage_agent.graph.diagram import README, readme_block, update_readme


def test_readme_diagram_matches_the_served_graph():
    # a node or edge change without `make diagram` would leave the readme describing old code
    stale = "stale graph diagram in README.md: run `make diagram`"
    assert readme_block() in README.read_text(), stale


def test_update_replaces_only_the_marked_block(tmp_path):
    readme = tmp_path / "README.md"
    marked = "<!-- graph:start (make diagram) -->\nold\n<!-- graph:end -->"
    readme.write_text(f"intro\n{marked}\noutro\n")
    assert update_readme(readme) is True
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("\noutro\n")
    assert "old" not in text and "```mermaid" in text
    assert update_readme(readme) is False  # idempotent


def test_update_refuses_a_readme_without_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers here\n")
    with pytest.raises(SystemExit):
        update_readme(readme)
