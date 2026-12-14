"""Data contracts shared by update adapters and the daily orchestrator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceItem:
    """One provider record or scene identity discovered without writing data."""

    record_key: str
    source_version: str
    source_time: str | None
    input_hash: str
    scope_key: str = "global"
    metadata: dict[str, Any] = field(default_factory=dict)
    change_kind: str = "new"


@dataclass
class SourceCheck:
    """Read-only comparison between the provider and local active state."""

    dataset_id: str
    checked_at: str
    latest_upstream: str | None
    latest_local: str | None
    items: list[SourceItem] = field(default_factory=list)
    unchanged_count: int = 0
    warning: str | None = None
    freshness_status: str | None = None
    local_state_source: str | None = None
    local_identity: str | None = None
    identity_plan: list[dict[str, Any]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.items)

    @property
    def new_count(self) -> int:
        return sum(item.change_kind == "new" for item in self.items)

    @property
    def revised_count(self) -> int:
        return sum(item.change_kind == "revised" for item in self.items)

    @property
    def retry_required_count(self) -> int:
        return sum(item.change_kind == "retry_required" for item in self.items)

    @property
    def new_after_cutover_count(self) -> int:
        return sum(
            row.get("classification") == "NEW"
            and row.get("execution_classification") == "PROCESS"
            for row in self.identity_plan
        )

    @property
    def revised_after_cutover_count(self) -> int:
        return sum(
            row.get("classification") == "REVISED"
            and row.get("execution_classification") == "PROCESS"
            for row in self.identity_plan
        )

    @property
    def backlog_pending_count(self) -> int:
        return sum(
            row.get("execution_classification") == "BACKLOG_PENDING"
            for row in self.identity_plan
        )


@dataclass
class UpdateResult:
    """Mutation result returned by an adapter after one logical transaction."""

    dataset_id: str
    inserted: int = 0
    revised: int = 0
    unchanged: int = 0
    outputs_recomputed: int = 0
    latest_local_after: str | None = None
    affected_periods: dict[str, set[str]] = field(default_factory=dict)
    output_refs: list[str] = field(default_factory=list)
    warning: str | None = None

    @property
    def changed(self) -> bool:
        return bool(self.inserted or self.revised or self.outputs_recomputed)


class SourceUnavailableError(RuntimeError):
    """Provider polling failed; this is not scientific no-data."""


class ValidationFailure(RuntimeError):
    """Provider data were available but failed permanent scientific validation."""
