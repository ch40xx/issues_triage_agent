"""Ground truth: which class a maintainer gave an issue, and whether the issue is eligible."""

import hashlib
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from triage_agent.data.store import Issue, TypeEvent

CONFLICT = "CONFLICT"
MAINTAINER_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
DEFAULT_LABEL_MAP = Path(__file__).resolve().parents[3] / "evals" / "label_map.toml"


@dataclass(frozen=True)
class LabelMap:
    repo: str
    classes: tuple[str, ...]
    labels: dict[str, str]
    aspects: frozenset[str]
    issue_types: dict[str, str]
    sha256: str

    def is_type_label(self, name: str) -> bool:
        return name in self.labels or name in self.aspects


def load_label_map(path: str | Path = DEFAULT_LABEL_MAP) -> LabelMap:
    raw = Path(path).read_bytes()
    data = tomllib.loads(raw.decode())
    return LabelMap(
        repo=data["repo"],
        classes=tuple(data["classes"]),
        labels=dict(data["labels"]),
        aspects=frozenset(data["aspects"]),
        issue_types=dict(data["issue_types"]),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def map_to_class(label_names: Iterable[str], issue_type: str | None, lm: LabelMap) -> str | None:
    """One class, CONFLICT if type info disagrees, None if there's no type info at all."""
    names = list(label_names)
    primary = {lm.labels[n] for n in names if n in lm.labels}
    if issue_type in lm.issue_types:
        primary.add(lm.issue_types[issue_type])
    if len(primary) > 1:
        return CONFLICT
    if primary:
        return primary.pop()
    if any(n in lm.aspects for n in names):
        return "other"
    return None


def _is_bot(login: str | None, actor_type: str | None) -> bool:
    return actor_type == "Bot" or (login or "").endswith("[bot]")


def ground_truth(issue: Issue, events: list[TypeEvent], lm: LabelMap) -> tuple[str | None, str]:
    """(class, reason). Only type info applied by a human other than the author counts (Q11)."""
    if issue.state != "closed":
        return None, "open"
    if issue.author_association in MAINTAINER_ASSOCIATIONS:
        return None, "maintainer_author"
    if _is_bot(issue.author, issue.author_type):
        return None, "bot_author"

    def counts(e: TypeEvent) -> bool:
        return (
            e.actor is not None and e.actor != issue.author and not _is_bot(e.actor, e.actor_type)
        )

    # a label has to still be on the issue and have been put there by someone who counts
    applied_by_triager = {e.name for e in events if e.kind == "label" and counts(e)}
    labels = [n for n in issue.labels if lm.is_type_label(n) and n in applied_by_triager]
    type_ok = issue.issue_type is not None and any(
        e.kind == "issue_type" and counts(e) for e in events
    )
    has_any_type_info = any(lm.is_type_label(n) for n in issue.labels) or issue.issue_type

    cls = map_to_class(labels, issue.issue_type if type_ok else None, lm)
    if cls is None:
        return None, "author_or_bot_labeled" if has_any_type_info else "no_type"
    if cls == CONFLICT:
        return None, "conflict"
    return cls, "ok"


def needs_timeline(issue: Issue, lm: LabelMap) -> bool:
    """Timeline calls cost one request each; only make them where ground truth could exist."""
    return (
        issue.state == "closed"
        and issue.author_association not in MAINTAINER_ASSOCIATIONS
        and (any(lm.is_type_label(n) for n in issue.labels) or issue.issue_type is not None)
    )
