"""One episode's log in the shared 2D / Gazebo format (PLAN §3.8)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

EVENT_TYPES = frozenset({
    "submit", "defer", "release", "start", "arrive", "block", "delay_on", "delay_off",
    "violation", "estop", "cm_intervention", "adg_mismatch", "no_progress", "timeout",
})


@dataclass
class EventLog:
    meta: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def add(self, t: float, kind: str, robot: str | None = None, **data) -> None:
        if kind not in EVENT_TYPES:
            raise ValueError(f"Unknown event type {kind!r}")
        self.events.append({"t": t, "type": kind, "robot": robot, "data": data})

    def of_type(self, kind: str) -> list[dict]:
        return [event for event in self.events if event["type"] == kind]

    def to_dict(self) -> dict:
        return {"meta": self.meta, "events": self.events, "metrics": self.metrics}

    @classmethod
    def from_dict(cls, data: dict) -> EventLog:
        return cls(dict(data["meta"]), list(data["events"]), dict(data["metrics"]))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))
