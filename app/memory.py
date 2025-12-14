"""Simple conversation memory store."""
from typing import List, Dict


class ConversationMemory:
    """In-memory conversation history.

    Simple list-based memory suitable for demos.
    """

    def __init__(self, max_len: int = 100):
        self.max_len = max_len
        self.history: List[Dict[str, str]] = []

    def add_user(self, text: str):
        self._append({"role": "user", "text": text})

    def add_system(self, text: str):
        self._append({"role": "system", "text": text})

    def _append(self, item: Dict[str, str]):
        self.history.append(item)
        if len(self.history) > self.max_len:
            self.history = self.history[-self.max_len:]

    def get_history(self) -> List[Dict[str, str]]:
        return list(self.history)

    def clear(self):
        self.history = []
