"""Pluggable, credential-free failure notification interface."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from typing import Protocol

LOGGER = logging.getLogger("inwo.notifications")


@dataclass(frozen=True)
class FailureNotification:
    severity: str
    daily_run_id: str | None
    dataset_id: str
    status: str
    error: str
    log_path: str
    next_action: str


class NotificationBackend(Protocol):
    def send(self, event: FailureNotification) -> None: ...


class LoggingNotificationBackend:
    """Default no-op transport: record a sanitized event in normal logs."""

    def send(self, event: FailureNotification) -> None:
        LOGGER.error("INWO_NOTIFICATION %s", json.dumps(asdict(event), sort_keys=True))


def notify_failure(
    event: FailureNotification,
    *,
    backend: NotificationBackend | None = None,
) -> None:
    """Dispatch through an injectable backend without embedding credentials."""
    (backend or LoggingNotificationBackend()).send(event)
