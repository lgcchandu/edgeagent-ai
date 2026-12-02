"""Structured communication between collaborative agents."""

import copy
import json

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AgentMessage:

    sequence: int
    sender: str
    recipient: str
    message_type: str
    payload: dict[str, Any]


class MessageBus:

    def __init__(self, max_messages=100):

        if max_messages < 1:
            raise ValueError(
                "Message limit must be positive."
            )

        self.max_messages = max_messages
        self._messages = []

    def publish(
        self,
        sender,
        recipient,
        message_type,
        payload,
    ):

        if len(self._messages) >= self.max_messages:

            raise RuntimeError(
                "Message budget exhausted."
            )

        if not all(
            isinstance(value, str)
            and value.strip()
            for value in [
                sender,
                recipient,
                message_type,
            ]
        ):

            raise ValueError(
                "Invalid message metadata."
            )

        if not isinstance(payload, dict):

            raise TypeError(
                "Message payload must be a dictionary."
            )

        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
        ).encode("utf-8")

        if len(encoded) > 32768:

            raise ValueError(
                "Message payload exceeds size limit."
            )

        message = AgentMessage(
            sequence=len(self._messages) + 1,
            sender=sender,
            recipient=recipient,
            message_type=message_type,
            payload=copy.deepcopy(payload),
        )

        self._messages.append(message)

        return copy.deepcopy(message)

    def inbox(self, recipient):

        return copy.deepcopy([
            message
            for message in self._messages
            if message.recipient == recipient
        ])

    def to_dict(self):

        return {
            "total_messages": len(self._messages),
            "messages": [
                asdict(message)
                for message in self._messages
            ],
        }
