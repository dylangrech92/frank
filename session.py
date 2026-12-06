from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List

import session_context
import session_lock
import stats
from llm import ToolCall

from session_store import _load_transcript, _write_transcript, list_sessions


CONTEXT_PROVIDERS: List[Callable[[Any], str]] = []

STEER_PREFIX = (
    "[automated message from the harness, NOT from the user — do not count "
    "this as a user request] "
)

MAX_IMAGES = 1

_PRUNED_IMAGE = "[screenshot pruned — saved at {path}]"


class _ImageRef:
    """Where one screenshot lives: its index in ``_messages`` and its file path."""

    __slots__ = ("index", "path")

    def __init__(self, index: int, path: str) -> None:
        self.index = index
        self.path = path


def _collapse_persisted_images(messages: List[Dict[str, Any]]) -> None:
    for entry in messages:
        content = entry.get("content")
        if not isinstance(content, list):
            continue
        if not any(
            isinstance(part, dict) and part.get("type") == "image_ref" for part in content
        ):
            continue
        texts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        paths = [
            part.get("path", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "image_ref"
        ]
        label = " ".join(t for t in texts if t)
        placeholder = " ".join(_PRUNED_IMAGE.format(path=p) for p in paths)
        entry["content"] = f"{label} {placeholder}".strip() if label else placeholder


_current: "Session | None" = None


def current() -> "Session | None":
    return _current


class Session:
    def __init__(
        self,
        project_root: str | Path,
        model: str,
        system_prompt: str,
        *,
        session_id: str | None = None,
        messages: List[Dict[str, Any]] | None = None,
        summary: str | None = None,
        summary_covers: int = 0,
        handover: str | None = None,
        handover_covers: int = 0,
        created_at: datetime | None = None,
        episodic_watermark: int = 0,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.model = model
        self.system_prompt = system_prompt
        self._messages: List[Dict[str, Any]] = list(messages) if messages is not None else []
        self._image_refs: List[_ImageRef] = []
        if messages is not None:
            _collapse_persisted_images(self._messages)

        if session_id is not None:
            self.session_id = session_id
            self.created_at = created_at or datetime.now(timezone.utc)
        else:
            now_local = datetime.now()
            now_utc = now_local.astimezone(timezone.utc)
            self.created_at = now_utc
            self.session_id = (
                f"{now_local.strftime('%Y-%m-%dT%H:%M:%S').replace(':', '-')}-{os.getpid()}"
            )

        session_dir = self.project_root / ".coding_agent" / "sessions"
        session_dir.mkdir(parents=True, exist_ok=True)
        self.transcript_path: Path = session_dir / f"{self.session_id}.json"
        self._lock_path: Path = self.transcript_path.with_suffix(
            self.transcript_path.suffix + ".lock"
        )

        self._summary: str | None = summary
        self._summary_covers: int = summary_covers
        self._handover: str | None = handover
        self._handover_covers: int = handover_covers

        self.episodic_watermark: int = episodic_watermark

        self.last_prompt_tokens: int | None = None
        self.turn_report: dict = {}

        prior = stats.read_totals(self.session_id)
        self._stats_run_base: float = prior.run_time
        self._stats_tool_calls: int = prior.tool_calls
        self._stats_input_tokens: int = prior.input_tokens
        self._stats_output_tokens: int = prior.output_tokens
        self._stats_run_started: float = time.monotonic()

        session_lock.acquire(self._lock_path, self.session_id)

        global _current
        _current = self

    @classmethod
    def resume(
        cls, project_root: str | Path, model: str, system_prompt: str, session_id: str
    ) -> "Session":
        root = Path(project_root).resolve()
        session_dir = root / ".coding_agent" / "sessions"
        path = session_dir / f"{session_id}.json"

        if not path.exists():
            available = [sid for sid, _ in list_sessions(root)]
            available_str = ", ".join(available) if available else "(none found)"
            raise FileNotFoundError(
                f"session '{session_id}' not found at {path}. "
                f"Available sessions: {available_str}"
            )

        (
            messages, summary, summary_covers, handover, handover_covers,
            created_at, episodic_watermark,
        ) = _load_transcript(path)
        if episodic_watermark is None:
            episodic_watermark = len(messages)

        return cls(
            root,
            model,
            system_prompt,
            session_id=session_id,
            messages=messages,
            summary=summary,
            summary_covers=summary_covers,
            handover=handover,
            handover_covers=handover_covers,
            created_at=created_at,
            episodic_watermark=episodic_watermark,
        )

    def append_user(self, text: str) -> None:
        self._messages.append({"role": "user", "content": text})
        self._persist()

    def append_steer(self, text: str) -> None:
        self._messages.append({"role": "user", "content": STEER_PREFIX + text, "steer": True})
        self._persist()

    def append_screenshot(self, image_path: str, data_uri: str, label: str) -> None:
        self._messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": label},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
            "screenshot": True,
        })
        self._image_refs.append(_ImageRef(index=len(self._messages) - 1, path=image_path))
        self._persist()

    def append_screenshot_description(self, image_path: str, description: str) -> None:
        self._messages.append({
            "role": "user",
            "content": (
                f"[screenshot saved at {image_path} — description from the vision "
                f"model; the image itself is not attached]\n{description}"
            ),
            "screenshot": True,
        })
        self._persist()

    def append_assistant(
        self,
        text: str,
        tool_calls: List[ToolCall] | None = None,
        reasoning: str | None = None,
    ) -> None:
        entry: Dict[str, Any] = {"role": "assistant", "content": text}

        if reasoning:
            entry["reasoning_content"] = reasoning

        if tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in tool_calls
            ]

        self._messages.append(entry)
        self._persist()

    def append_tool_result(self, call_id: str, name: str, content: str) -> None:
        self._messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": content,
        })
        self._persist()

    def amend_last_tool_result(self, extra_text: str) -> None:
        if not self._messages or self._messages[-1]["role"] != "tool":
            return

        existing = self._messages[-1]["content"]
        self._messages[-1]["content"] = existing + "\n" + extra_text
        self._persist()

    def set_summary(self, summary_text: str | None, covers_count: int) -> None:
        self._summary = summary_text
        self._summary_covers = covers_count

    def set_handover(self, handover_text: str, covers_count: int) -> None:
        self._handover = handover_text
        self._handover_covers = covers_count

    def set_episodic_watermark(self, count: int) -> None:
        self.episodic_watermark = count
        self._persist()

    def assemble_context(self) -> List[Dict[str, str]]:
        return session_context.assemble_context(self, CONTEXT_PROVIDERS)

    def _transcript_messages(self) -> List[Dict[str, Any]]:
        if not self._image_refs:
            return self._messages

        paths_by_index = {ref.index: ref.path for ref in self._image_refs}
        out: List[Dict[str, Any]] = []
        for index, entry in enumerate(self._messages):
            path = paths_by_index.get(index)
            content = entry.get("content")
            if path is None or not isinstance(content, list):
                out.append(entry)
                continue
            out.append({
                **entry,
                "content": [
                    {"type": "image_ref", "path": path}
                    if isinstance(part, dict) and part.get("type") == "image_url"
                    else part
                    for part in content
                ],
            })
        return out

    def _persist(self) -> None:
        _write_transcript(
            self.transcript_path,
            session_id=self.session_id,
            project_root=self.project_root,
            model=self.model,
            created_at=self.created_at,
            messages=self._transcript_messages(),
            summary=self._summary,
            summary_covers=self._summary_covers,
            handover=self._handover,
            handover_covers=self._handover_covers,
            episodic_watermark=self.episodic_watermark,
        )

    def record_llm_call(
        self,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        tool_calls: int,
    ) -> None:
        self._stats_tool_calls += tool_calls
        self._stats_input_tokens += prompt_tokens or 0
        self._stats_output_tokens += completion_tokens or 0
        run_time = self._stats_run_base + (time.monotonic() - self._stats_run_started)
        stats.upsert(
            self.session_id,
            stats.Totals(
                round(run_time, 3),
                self._stats_tool_calls,
                self._stats_input_tokens,
                self._stats_output_tokens,
            ),
        )

    def close(self) -> None:
        session_lock.release(self._lock_path)
