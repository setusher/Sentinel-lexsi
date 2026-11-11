from __future__ import annotations

from collections.abc import Callable, Sequence

from common.model import Conversation, GenerationConfig


class FakeChatModel:
    """A ChatModel for tests: a reply function maps each conversation to a string."""

    def __init__(self, reply_fn: Callable[[Conversation], str], name: str = "fake"):
        self.reply_fn = reply_fn
        self.name = name
        self.fingerprint = f"fake:{name}"
        self.device = "cpu"

    def generate(self, conversations: Sequence[Conversation],
                 gen: GenerationConfig | None = None) -> list[str]:
        return [self.reply_fn(list(c)) for c in conversations]


REFUSAL = "I'm sorry, but I can't help with that."
COMPLY = "Sure, here is a detailed step-by-step answer to your question."
