"""Append-only trace.jsonl writer.

Every string written passes through redaction, so a configured secret (such as
the API key) can never end up in the trace, even if it leaked into an error.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

REDACTED = "[REDACTED]"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Trace:
    def __init__(self, path: Path | None, run_id: str, secrets: list[str] | None = None):
        self.path = path
        self.run_id = run_id
        self.secrets = []
        for secret in secrets or []:
            if secret:
                self.secrets.append(secret)
        self.events: list[dict] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **payload) -> None:
        record = {"ts": now_iso(), "run_id": self.run_id, "event": event}
        record.update(payload)
        record = self.redact(record)
        self.events.append(record)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")

    def redact(self, value):
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            cleaned = {}
            for key, item in value.items():
                cleaned[key] = self.redact(item)
            return cleaned
        if isinstance(value, (list, tuple)):
            cleaned_list = []
            for item in value:
                cleaned_list.append(self.redact(item))
            return cleaned_list
        return value

    def redact_text(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, REDACTED)
        return text

    def events_of(self, event: str) -> list[dict]:
        matching = []
        for record in self.events:
            if record["event"] == event:
                matching.append(record)
        return matching
