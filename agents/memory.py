"""Bounded task-local contextual memory."""

from collections import deque
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MemoryEntry:

    sequence: int
    category: str
    content: str


class AgentMemory:

    def __init__(
        self,
        enabled=False,
        max_entries=10,
        max_context_tokens=1024,
    ):

        if max_entries < 1:
            raise ValueError(
                "Memory capacity must be positive."
            )

        if max_context_tokens < 1:
            raise ValueError(
                "Context token limit must be positive."
            )

        self.enabled = enabled
        self.max_entries = max_entries
        self.max_context_tokens = max_context_tokens

        self._entries = deque(
            maxlen=max_entries
        )

        self._sequence = 0

    @classmethod
    def from_config(cls, config):

        settings = config["memory"]

        return cls(
            enabled=config["agent"].get(
                "memory_enabled",
                False,
            ),
            max_entries=settings["max_entries"],
            max_context_tokens=settings[
                "max_context_tokens"
            ],
        )

    def add(self, category, content):

        if not self.enabled:
            return False

        if not isinstance(category, str):
            raise TypeError("Category must be text.")

        if not isinstance(content, str):
            raise TypeError("Content must be text.")

        if not category.strip() or not content.strip():
            return False

        if len(content.encode("utf-8")) > 32768:
            raise ValueError(
                "Memory entry exceeds size limit."
            )

        self._sequence += 1

        self._entries.append(
            MemoryEntry(
                sequence=self._sequence,
                category=category,
                content=content,
            )
        )

        return True

    def retrieve(self, tokenizer):

        if not self.enabled:
            return ""

        selected = []

        for entry in reversed(self._entries):

            text = (
                f"[{entry.category}]\n"
                f"{entry.content}"
            )

            candidate = "\n\n".join(
                [text] + selected
            )

            token_ids = tokenizer.encode(
                candidate,
                add_special_tokens=False,
            )

            if len(token_ids) <= self.max_context_tokens:
                selected.insert(0, text)

        return "\n\n".join(selected)

    def clear(self):

        self._entries.clear()
        self._sequence = 0

    def __len__(self):

        return len(self._entries)

    def to_dict(self):

        return {
            "enabled": self.enabled,
            "max_entries": self.max_entries,
            "max_context_tokens": (
                self.max_context_tokens
            ),
            "entries": [
                asdict(entry)
                for entry in self._entries
            ],
        }
