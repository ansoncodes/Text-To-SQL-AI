from collections import deque


class ConversationMemory:
    """Keeps the last N turns so the LLM has context for follow-up questions."""

    def __init__(self, max_turns: int = 6):
        self.history = deque(maxlen=max_turns * 2)

    def add(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})

    def get_history_str(self) -> str:
        if not self.history:
            return ""
        lines = [f"{m['role'].upper()}: {m['content']}" for m in self.history]
        return "Previous conversation:\n" + "\n".join(lines)

    def clear(self) -> None:
        self.history.clear()


_MEMORY = ConversationMemory()


def get_memory() -> ConversationMemory:
    return _MEMORY
