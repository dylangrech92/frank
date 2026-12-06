from __future__ import annotations

import copy
import os
from typing import Callable, Sequence

import stats

os.environ[stats.DISABLE_ENV] = "1"

from compaction import COMPACTION_SYSTEM_PROMPT, HANDOVER_PROMPT

_SUMMARIZER_PROMPT_PREFIXES = (COMPACTION_SYSTEM_PROMPT[:32], HANDOVER_PROMPT[:32])

_CALL_IDS = {"n": 0}


def _next_call_id(prefix: str) -> str:
    _CALL_IDS["n"] += 1
    return f"{prefix}-{_CALL_IDS['n']}"


class _StubConfig:
    """Minimal stand-in for LLMConfig — only ``context_limit`` is read."""

    def __init__(self, context_limit: int = 200_000) -> None:
        self.context_limit = context_limit


def _is_summarizer_request(messages) -> bool:
    if not messages:
        return False
    first, last = (m.get("content", "") if isinstance(m, dict) else "" for m in (messages[0], messages[-1]))
    return (isinstance(first, str) and first.startswith(_SUMMARIZER_PROMPT_PREFIXES)) or (
        isinstance(last, str) and last.startswith(HANDOVER_PROMPT[:32])
    )


class _StubClient:
    def __init__(
        self,
        script: Sequence[Callable[[], object]],
        max_calls: int = 30,
        context_limit: int = 200_000,
        summarizer: Callable[[list], object] | None = None,
    ) -> None:
        self.config = _StubConfig(context_limit)
        self._script = script
        self.calls = 0
        self._max_calls = max_calls
        self._summarizer = summarizer
        self.requests: list[list[dict]] = []

    def chat(self, messages, tools=None, on_delta=None):
        if self._summarizer is not None and _is_summarizer_request(messages):
            return self._summarizer(messages)
        if self.calls >= self._max_calls:
            raise RuntimeError(
                f"stub chat exceeded its {self._max_calls}-call self-cap — the "
                f"turn never terminated (the guard under test is likely broken)"
            )
        idx = min(self.calls, len(self._script) - 1)
        self.calls += 1
        self.requests.append(copy.deepcopy(messages))
        return self._script[idx]()


def _same_call_response(name: str, arguments: dict, text: str = ""):
    from llm import ChatResponse, ToolCall

    def factory():
        tc = ToolCall(id=_next_call_id("call"), name=name, arguments=dict(arguments))
        return ChatResponse(text=text, tool_calls=[tc])

    return factory


def _burst_call_response(name: str, arguments: dict, count: int):
    from llm import ChatResponse, ToolCall

    def factory():
        return ChatResponse(
            text="",
            tool_calls=[
                ToolCall(id=_next_call_id("burst"), name=name, arguments=dict(arguments))
                for _ in range(count)
            ],
        )

    return factory


def _final_answer_response(text: str):
    from llm import ChatResponse

    def factory():
        return ChatResponse(text=text, tool_calls=[])

    return factory


def disable_memory_hooks() -> None:
    import agent

    agent.orientation_maybe_seed = lambda session: None  # noqa: E731
    agent.consolidation_maybe_extract = lambda session, client: None  # noqa: E731
