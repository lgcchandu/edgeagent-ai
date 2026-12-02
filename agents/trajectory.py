"""Structured agent trajectory recording."""

import copy
import json
import time

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class TrajectoryEvent:

    step: int
    event_type: str
    agent_name: str
    elapsed_ms: float
    data: dict[str, Any]


class AgentTrajectory:

    def __init__(self, task_id):

        self.task_id = task_id
        self._events = []
        self._start = time.perf_counter()

    def record(
        self,
        event_type,
        agent_name,
        data=None,
    ):

        if not event_type or not agent_name:
            raise ValueError(
                "Event type and agent name are required."
            )

        payload = copy.deepcopy(
            data if data is not None else {}
        )

        json.dumps(
            payload,
            allow_nan=False,
        )

        event = TrajectoryEvent(
            step=len(self._events) + 1,
            event_type=event_type,
            agent_name=agent_name,
            elapsed_ms=(
                time.perf_counter() - self._start
            ) * 1000,
            data=payload,
        )

        self._events.append(event)

        return copy.deepcopy(event)

    @property
    def events(self):

        return copy.deepcopy(self._events)

    def count(self, event_type):

        return sum(
            event.event_type == event_type
            for event in self._events
        )

    def to_dict(self):

        return {
            "task_id": self.task_id,
            "total_events": len(self._events),
            "events": [
                asdict(event)
                for event in self._events
            ],
        }

    def save(self, output_path):

        path = Path(output_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
