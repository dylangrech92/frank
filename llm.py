from __future__ import annotations

import json
import re
import sys
import time
import requests
from config import LLMConfig
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List

_version = re.search(
    r'^version = "([^"]+)"', (Path(__file__).parent / "pyproject.toml").read_text(), re.M
)
if _version is None:
    raise RuntimeError("pyproject.toml has no version line to build the User-Agent from")
USER_AGENT = f"coding-agent/{_version.group(1)}"

_MAX_ATTEMPTS = 10
_RETRY_BASE_SECONDS = 2.0

_CONNECT_TIMEOUT_SECONDS = 10.0
_READ_TIMEOUT_SECONDS = 600.0
_IDLE_CEILING_SECONDS = 1800.0

_GENERATION_NOTICE_SECONDS = 60.0

_NON_WIRE_MESSAGE_KEYS = frozenset({"steer", "screenshot"})


def to_wire_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    for m in messages:
        if _NON_WIRE_MESSAGE_KEYS.intersection(m):
            cleaned.append({k: v for k, v in m.items() if k not in _NON_WIRE_MESSAGE_KEYS})
        else:
            cleaned.append(m)
    return cleaned


class OverCapError(Exception):
    pass


class ResponseIdleError(Exception):
    pass


class StreamStalledError(Exception):
    pass


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatResponse:
    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning: str = ""


def _strip_outer_braces(args_str: str) -> str:
    start = args_str.find("{")
    end = args_str.rfind("}")
    if start == -1 or end == -1 or end < start:
        return args_str
    return args_str[start:end + 1]


def _escape_raw_control_chars_in_strings(args_str: str) -> str:
    out: list[str] = []
    in_string = False
    escaped = False
    for ch in args_str:
        if in_string:
            if escaped:
                out.append(ch)
                escaped = False
                continue
            if ch == "\\":
                out.append(ch)
                escaped = True
                continue
            if ch == '"':
                in_string = False
                out.append(ch)
                continue
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\t":
                out.append("\\t")
                continue
            out.append(ch)
        else:
            if ch == '"':
                in_string = True
            out.append(ch)
    return "".join(out)


def _remove_trailing_commas(args_str: str) -> str:
    return re.sub(r",(\s*[}\]])", r"\1", args_str)


def _repair_json(args_str: str) -> str | None:
    candidate = args_str
    repairs = (
        _strip_outer_braces,
        _escape_raw_control_chars_in_strings,
        _remove_trailing_commas,
    )
    for repair in repairs:
        candidate = repair(candidate)
        try:
            json.loads(candidate)
            return candidate
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def _tool_call_from_dict(raw: Dict[str, Any]) -> ToolCall:
    func = raw.get("function", {})
    name = func.get("name", "")
    args_str = func.get("arguments", "null")

    if not isinstance(args_str, str):
        return ToolCall(id=raw["id"], name=name, arguments={"raw": args_str})

    try:
        arguments = json.loads(args_str)
    except json.JSONDecodeError as exc:
        repaired = _repair_json(args_str)
        if repaired is not None:
            arguments = json.loads(repaired)
        else:
            arguments = {
                "__json_error__": str(exc),
                "__raw__": args_str[:200],
            }

    return ToolCall(id=raw["id"], name=name, arguments=arguments)


def _read_sse_response(
    resp: Any, on_delta: Callable[[str], None], request_started: float
) -> ChatResponse:
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    calls_by_index: dict[int, dict[str, Any]] = {}
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    idle_limit = _IDLE_CEILING_SECONDS
    notice_every = _GENERATION_NOTICE_SECONDS
    last_progress = request_started
    last_visible = request_started
    hidden_chars = 0

    for raw_line in resp:
        now = time.monotonic()
        idle = now - last_progress
        if idle >= idle_limit:
            raise ResponseIdleError(
                f"streaming response made no progress for {idle:.1f}s "
                f"(idle limit {idle_limit:g}s, {now - request_started:.1f}s since "
                f"the request); abandoning {sum(len(p) for p in text_parts)} "
                f"accumulated assistant-text character(s) and "
                f"{len(calls_by_index)} tool-call fragment(s)"
            )
        raw_text = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        line = raw_text.strip()
        if not line.startswith("data:"):
            continue
        data_str = line[len("data:"):].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        usage = chunk.get("usage")
        if usage:
            prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
            completion_tokens = usage.get("completion_tokens", completion_tokens)

        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}

        piece = delta.get("content")
        if piece:
            last_progress = last_visible = now
            text_parts.append(piece)
            try:
                on_delta(piece)
            except Exception:
                pass

        reasoning_piece = delta.get("reasoning_content")
        if reasoning_piece:
            last_progress = now
            hidden_chars += len(reasoning_piece)
            reasoning_parts.append(reasoning_piece)

        for frag in delta.get("tool_calls") or []:
            last_progress = now
            hidden_chars += len((frag.get("function") or {}).get("arguments") or "")
            idx = frag.get("index", 0)
            slot = calls_by_index.setdefault(
                idx, {"id": None, "function": {"name": "", "arguments": ""}}
            )
            if frag.get("id"):
                slot["id"] = frag["id"]
            func = frag.get("function") or {}
            if func.get("name"):
                slot["function"]["name"] = func["name"]
            if func.get("arguments"):
                slot["function"]["arguments"] += func["arguments"]

        if last_progress == now and now - last_visible >= notice_every:
            print(
                f"llm: still generating ({now - request_started:.0f}s, "
                f"{hidden_chars} reasoning/tool-call character(s) so far)",
                file=sys.stderr,
            )
            last_visible = now

    tool_calls: List[ToolCall] = []
    for idx in sorted(calls_by_index):
        slot = calls_by_index[idx]
        if slot["id"] is None:
            slot["id"] = f"call_{idx}"
        tool_calls.append(_tool_call_from_dict(slot))

    return ChatResponse(
        text="".join(text_parts),
        tool_calls=tool_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning="".join(reasoning_parts),
    )


class LLMClient:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._session = requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT

    def _request_with_retry(
        self,
        url: str,
        body: Dict[str, Any],
        headers: Dict[str, str],
        stream: bool,
    ) -> tuple[requests.Response, float]:
        for attempt in range(_MAX_ATTEMPTS):
            is_last_attempt = attempt == _MAX_ATTEMPTS - 1
            request_started = time.monotonic()
            try:
                resp = self._session.post(
                    url,
                    json=body,
                    headers=headers,
                    stream=stream,
                    timeout=(_CONNECT_TIMEOUT_SECONDS, _READ_TIMEOUT_SECONDS),
                )
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                if not is_last_attempt:
                    delay = _RETRY_BASE_SECONDS * 2 ** attempt
                    print(f"llm: request failed with no response ({exc}); retrying in "
                          f"{delay:.0f}s (attempt {attempt + 1}/{_MAX_ATTEMPTS})",
                          file=sys.stderr)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"connection error: {exc}") from exc

            if resp.status_code == 429 or resp.status_code >= 500:
                if not is_last_attempt:
                    resp.close()
                    delay = _RETRY_BASE_SECONDS * 2 ** attempt
                    print(f"llm: HTTP {resp.status_code}; retrying in {delay:.0f}s "
                          f"(attempt {attempt + 1}/{_MAX_ATTEMPTS})", file=sys.stderr)
                    time.sleep(delay)
                    continue
                body_text = resp.text
                raise RuntimeError(f"HTTP {resp.status_code}: {body_text}")

            return resp, request_started

        raise RuntimeError("request failed after retry")

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> ChatResponse:
        want_stream = on_delta is not None and self.config.stream
        body: Dict[str, Any] = {
            "model": self.config.model,
            "messages": to_wire_messages(messages),
        }
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature

        if want_stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}

        if self.config.max_tokens is not None:
            body["max_tokens"] = self.config.max_tokens

        if tools:
            body["tools"] = tools

        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }

        stream_attempts = 0
        while True:
            resp, request_started = self._request_with_retry(url, body, headers, want_stream)

            if resp.status_code >= 400:
                body_text = resp.text
                detail = f"HTTP {resp.status_code}: {body_text}"
                if resp.status_code == 400 and "exceeds the context window" in body_text.lower():
                    raise OverCapError(f"context too long: {detail}")
                raise RuntimeError(detail)

            content_type = resp.headers.get("Content-Type", "")
            if on_delta is not None and want_stream and content_type.startswith("text/event-stream"):
                sink = on_delta
                forwarded = 0

                def counted_delta(piece: str, _sink: Callable[[str], None] = sink) -> None:
                    nonlocal forwarded
                    forwarded += len(piece)
                    _sink(piece)

                try:
                    return _read_sse_response(resp.iter_lines(), counted_delta, request_started)
                except (
                    requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout,
                    requests.exceptions.ChunkedEncodingError,
                ) as exc:
                    stream_attempts += 1
                    elapsed = time.monotonic() - request_started
                    if forwarded:
                        raise StreamStalledError(
                            f"stream died after {elapsed:.1f}s with {forwarded} "
                            f"assistant-text character(s) already forwarded: {exc}"
                        ) from exc
                    if stream_attempts >= 2:
                        raise StreamStalledError(
                            f"stream stalled before the first token on "
                            f"{stream_attempts} attempts (last after {elapsed:.1f}s): {exc}"
                        ) from exc
                    print(
                        f"llm: stream stalled before the first token "
                        f"({elapsed:.1f}s: {exc}); retrying",
                        file=sys.stderr,
                    )
                    continue

            data = resp.json()

            choices = data.get("choices", [])
            usage = data.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")

            if not choices:
                return ChatResponse(
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
                )

            message = choices[0].get("message", {})
            text = message.get("content", "") or ""
            tool_calls_raw = message.get("tool_calls") or []
            tool_calls = [_tool_call_from_dict(tc) for tc in tool_calls_raw]

            return ChatResponse(
                text=text,
                tool_calls=tool_calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                reasoning=message.get("reasoning_content", "") or "",
            )
