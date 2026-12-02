"""OpenAI-compatible chat-completions client using only the Python standard library.

Provides ``LLMClient`` which POSTs to an OpenAI-compatible endpoint (Strata is the
target server) and returns parsed ``ChatResponse`` objects.
"""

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

# Names this client to the LLM server (Strata's dashboard shows it per request).
# The version comes from pyproject.toml so it has a single source of truth.
_version = re.search(
    r'^version = "([^"]+)"', (Path(__file__).parent / "pyproject.toml").read_text(), re.M
)
if _version is None:
    raise RuntimeError("pyproject.toml has no version line to build the User-Agent from")
USER_AGENT = f"coding-agent/{_version.group(1)}"

# One retry, ~1s backoff, on 5xx and connection-level errors (F5). Never
# retried: 4xx responses, a no-progress breach (ResponseIdleError — the stream
# stayed open for _IDLE_CEILING_SECONDS producing nothing), and anything past
# the point a 2xx stream has forwarded text to on_delta (replaying would
# deliver part of the answer twice; that failure surfaces as
# StreamStalledError so the caller — who owns the delivery contract — can
# decide). A 2xx stream that dies BEFORE the first text delta is invisible to
# the caller, so chat() re-issues it once itself (see the stream-attempt loop
# there).
_MAX_ATTEMPTS = 2
_RETRY_BACKOFF_SECONDS = 1.0

# Three independent timeouts bound a single chat call, each guarding a distinct
# failure mode; without them requests blocks forever on a silent socket.
#
#   * connect (_CONNECT_TIMEOUT_SECONDS) — cap on establishing the TCP/TLS
#     connection. Without it a half-dead keep-alive connection (or a request the
#     server accepted and then dropped) hangs the whole agent on an
#     ESTABLISHED-but-silent socket.
#
#   * per-read-gap (_READ_TIMEOUT_SECONDS) — requests' read timeout is the max
#     silence BETWEEN reads, not the whole response. On the NON-streaming path
#     nothing arrives until generation finishes, so the gap equals the entire
#     generation and this one value already bounds the whole call — no separate
#     ceiling is needed there. It must also cover the silent prompt-processing
#     phase of a large local-model prompt, so it is set generously.
#
#   * no-progress (_IDLE_CEILING_SECONDS) — the per-read-gap timeout does NOT
#     bound the STREAMING path: any SSE line resets it, including keep-alive
#     lines and empty deltas that carry no generated text. This ceiling is the
#     longest a streaming attempt may go without PROGRESS — a chunk carrying
#     answer text, reasoning, or a tool-call fragment — measured from the
#     request and checked once per SSE line; on breach the attempt is abandoned
#     (ResponseIdleError, never retried). Total time is deliberately unbounded:
#     a reply that keeps generating may take as long as it needs.
_CONNECT_TIMEOUT_SECONDS = 10.0
_READ_TIMEOUT_SECONDS = 600.0
_IDLE_CEILING_SECONDS = 1800.0

# Reasoning and tool-call fragments are not forwarded to ``on_delta``, so a long
# think or a large tool call would write nothing to stderr — and a supervisor
# that stops a silent agent (runtime/watchdog.py) would take it for stuck. While
# such hidden progress continues, one notice line is printed at most this often.
_GENERATION_NOTICE_SECONDS = 60.0


# Message keys that are internal harness annotations, never part of the
# OpenAI chat-completions wire format. ``steer`` marks a harness-authored
# guidance turn (see Session.append_steer); it must never reach the provider,
# both because strict OpenAI-compatible endpoints reject unknown message fields
# and because it is an internal flag, not data the model should see. ``screenshot``
# marks a vision attachment (see Session.append_screenshot) for the same reason:
# the flag exists so the pruner can tell an image row from a real turn start,
# and nothing downstream of that needs it.
_NON_WIRE_MESSAGE_KEYS = frozenset({"steer", "screenshot"})


def to_wire_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip internal harness-only keys from *messages* for the provider payload.

    The single wire boundary: ``Session.assemble_context`` may carry annotation
    keys (currently ``steer``) that the model must never receive. Every message
    is passed through here before it becomes the request body, so the stripping
    lives in exactly one place rather than scattered ``.pop`` calls. A message
    with no such key passes through by identity; only one carrying an internal
    key is shallow-copied with that key removed.
    """
    cleaned: List[Dict[str, Any]] = []
    for m in messages:
        if _NON_WIRE_MESSAGE_KEYS.intersection(m):
            cleaned.append({k: v for k, v in m.items() if k not in _NON_WIRE_MESSAGE_KEYS})
        else:
            cleaned.append(m)
    return cleaned


class OverCapError(Exception):
    """Raised when the provider rejects a request because the context is too long."""

    pass


class ResponseIdleError(Exception):
    """Raised when a streaming response makes no progress for ``_IDLE_CEILING_SECONDS``.

    The message reports how long the stream went without progress and how much
    work is being thrown away — accumulated assistant-text characters and the
    count of accumulated tool-call fragments. Never retried: it is raised while
    draining a 2xx stream, past every retry point (see
    LLMClient._request_with_retry).
    """

    pass


class StreamStalledError(Exception):
    """Raised when an SSE stream died mid-drain and the client cannot safely retry.

    Two ways in (see ``LLMClient.chat``): the stream stalled before the first
    token on both attempts, or it died after assistant text had already been
    forwarded to ``on_delta`` — re-issuing the request here would deliver part
    of the answer twice. The conversation context is unchanged by the failed
    call, so a caller whose delivery contract tolerates the already-forwarded
    fragments may re-issue the call itself (turn/llm_call.py does, announcing
    the discard on stderr); every other caller should treat this as the call
    failing.
    """

    pass


@dataclass(frozen=True)
class ToolCall:
    """A single tool/function call returned by the model.

    Attributes:
        id: Opaque caller-assigned ID for the tool call.
        name: Name of the function to invoke.
        arguments: Parsed JSON dict from ``function.arguments`` on native success;
            falls back to an empty dict when the payload is not valid JSON.
    """

    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatResponse:
    """Parsed response from a single chat-completions call.

    Attributes:
        text: Concatenated content of ``choices[0].message.content``; empty string
            when the assistant returned no textual content (e.g. pure tool use).
        tool_calls: List of parsed ``ToolCall`` entries from
            ``choices[0].message.tool_calls``; empty list when none was returned.
        prompt_tokens: ``usage.prompt_tokens`` from the response when the
            provider reports it; ``None`` when absent (estimate-only fallback).
        completion_tokens: ``usage.completion_tokens`` from the response when
            the provider reports it; ``None`` when absent.
        reasoning: Concatenated reasoning trace deltas from the model (when the
            provider emits them, in the ``reasoning_content`` field); empty string
            when the model sent none.
    """

    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning: str = ""


def _strip_outer_braces(args_str: str) -> str:
    """Strip markdown code fences and any junk outside the outermost ``{...}``.

    Returns the substring from the first ``{`` to the last ``}`` inclusive, or
    the input unchanged when no ``{`` / ``}`` pair is found.
    """
    start = args_str.find("{")
    end = args_str.rfind("}")
    if start == -1 or end == -1 or end < start:
        return args_str
    return args_str[start:end + 1]


def _escape_raw_control_chars_in_strings(args_str: str) -> str:
    """Escape literal newlines/tabs that appear inside double-quoted string values.

    A small state-machine scan: outside of a string, characters pass through
    unchanged; inside a double-quoted string (tracking ``\\"`` escapes so a
    quote does not falsely end the string), a raw ``\\n`` becomes ``\\\\n`` and
    a raw ``\\t`` becomes ``\\\\t``.
    """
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
    """Remove commas that appear immediately before a closing ``}`` or ``]``.

    Whitespace between the comma and the closing bracket is tolerated.
    """
    return re.sub(r",(\s*[}\]])", r"\1", args_str)


def _repair_json(args_str: str) -> str | None:
    """Attempt cheap, ordered repairs on a malformed tool-call arguments string.

    Each repair is applied in turn and ``json.loads`` is retried after every
    step; the first repair that yields valid JSON wins. Repairs are cumulative
    (each builds on the previous step's output) since malformed payloads often
    combine more than one issue (e.g. fenced *and* trailing-comma).

    Args:
        args_str: The raw, non-parsing arguments string.

    Returns:
        The repaired string (already verified to parse) on success, or
        ``None`` when no repair combination produces valid JSON.
    """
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
    """Convert a raw OpenAI-style tool-call dict into a ``ToolCall``.

    On a JSON parse failure, cheap repairs are attempted in order (see
    ``_repair_json``) and ``json.loads`` retried after each. If every repair
    fails, ``arguments`` is set to a small error-marker dict — never a silent
    ``{}`` — so ``dispatch()`` can report the malformed payload back to the
    model instead of it looking like a missing-parameter error.
    """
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
    """Consume a ``text/event-stream`` chat-completions response into a ChatResponse.

    Iterates ``data:`` lines until ``[DONE]``, forwarding every assistant-text
    fragment to *on_delta* as it arrives and accumulating tool-call fragments
    (OpenAI streaming format: index-keyed deltas whose ``arguments`` strings
    concatenate). Callback exceptions are swallowed — display must never kill
    the request. Unparseable data lines are skipped.

    A ``usage`` key is checked on every parsed chunk (not just ones carrying
    choices) since providers commonly send the final usage-bearing chunk with
    an empty ``choices`` list — checking it before the empty-choices bail-out
    is what actually captures it (F6).

    A no-progress ceiling bounds the stream: progress is any chunk carrying
    answer text, reasoning, or a tool-call fragment, and once per line the time
    since the last progress (or since *request_started*, before the first) is
    compared against ``_IDLE_CEILING_SECONDS``. On breach a
    ``ResponseIdleError`` is raised — mid-stream, past the 2xx that started it,
    so the retry loop in ``_request_with_retry`` can never re-issue it. While
    progress continues that never reaches *on_delta* (reasoning, tool-call
    fragments), a notice goes to stderr at most every
    ``_GENERATION_NOTICE_SECONDS``. Both constants are read once at entry, so an
    eval can monkeypatch them to tiny values.

    Args:
        resp: An iterable yielding raw bytes (or str) lines, one SSE line each
            (the open ``urlopen`` response object, or ``Response.iter_lines()``
            from ``requests``).
        on_delta: Called with each non-empty ``delta.content`` fragment.
        request_started: ``time.monotonic()`` captured when this attempt's
            request was issued; the wait for the first progress counts from it.

    Returns:
        A ``ChatResponse`` identical in shape to the non-streaming parse, with
        ``prompt_tokens``/``completion_tokens`` populated when the stream
        carried a ``usage`` chunk.

    Raises:
        ResponseIdleError: When the stream stays open for
            ``_IDLE_CEILING_SECONDS`` without progress.
    """
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    calls_by_index: dict[int, dict[str, Any]] = {}
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    idle_limit = _IDLE_CEILING_SECONDS
    notice_every = _GENERATION_NOTICE_SECONDS
    last_progress = request_started
    # When progress was last visible on stderr: a forwarded delta or a notice.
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
            slot["id"] = f"call_{idx}"  # some providers omit ids on streamed calls
        tool_calls.append(_tool_call_from_dict(slot))

    return ChatResponse(
        text="".join(text_parts),
        tool_calls=tool_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning="".join(reasoning_parts),
    )


class LLMClient:
    """Thin HTTP client for OpenAI-compatible chat-completions endpoints.

    Uses a ``requests.Session`` (rather than a bare ``urllib.request.urlopen``
    per call) so the underlying TCP/TLS connection is kept alive and reused
    across the several chat calls a single turn makes (F1). ``requests`` is
    already a project dependency (see ``tools/web_read.py``), so this avoids
    hand-rolling keep-alive management on top of ``http.client``.

    Args:
        config: A frozen ``LLMConfig`` dataclass holding base_url, api_key, model,
            temperature, context_limit, and an optional max_tokens (None = do not
            cap output; the reactive compaction loop governs the context budget).

    Example:
        >>> from config import LLMConfig  # doctest: +SKIP
        >>> cfg = LLMConfig("https://llm.example.com/v1", "sk-xxx", "my-model")  # doctest: +SKIP
        >>> client = LLMClient(cfg)  # doctest: +SKIP
    """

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
        """POST *body* to *url*, retrying once on 5xx / connection-level errors.

        Only the connect-and-status-check phase is ever retried: a 2xx
        response is returned immediately, before its body (or SSE stream) is
        consumed, so a retry here never re-sends a request whose deltas were
        already forwarded to ``on_delta`` (that consumption happens later, in
        ``chat()``/``_read_sse_response``, outside this method). This is also
        why a ``ResponseIdleError`` never triggers a retry: it is raised
        while ``_read_sse_response`` drains an already-returned 2xx stream, past
        every ``return`` in this loop. 4xx responses are never retried — only
        5xx and connection-level failures
        (``requests.exceptions.ConnectionError``/``Timeout``) are (F5).

        Args:
            url: Full chat-completions endpoint URL.
            body: JSON-serializable request body.
            headers: Request headers (Content-Type, Authorization).
            stream: Passed through to ``requests`` so a streaming response's
                body is not eagerly buffered.

        Returns:
            ``(response, request_started)`` — the ``requests.Response`` for a
            status code below 500 (the caller still checks for 4xx and raises
            the appropriate error contract), paired with the
            ``time.monotonic()`` anchor from when that returned attempt's POST
            was issued, so the streaming path can measure the wait for its first
            progress from the request that actually produced this response (each
            retry attempt is anchored independently).

        Raises:
            RuntimeError: On a 5xx or connection-level failure that persists
                through the retry.
        """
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
                    # Announced because on the non-streaming path post() waits
                    # out the whole generation, so one silent attempt can be
                    # _READ_TIMEOUT_SECONDS of stderr silence — a liveness
                    # watchdog reading this process must see the retry happen.
                    print(f"llm: request failed with no response ({exc}); retrying",
                          file=sys.stderr)
                    time.sleep(_RETRY_BACKOFF_SECONDS)
                    continue
                raise RuntimeError(f"connection error: {exc}") from exc

            if resp.status_code >= 500:
                if not is_last_attempt:
                    resp.close()
                    print(f"llm: HTTP {resp.status_code}; retrying", file=sys.stderr)
                    time.sleep(_RETRY_BACKOFF_SECONDS)
                    continue
                body_text = resp.text
                raise RuntimeError(f"HTTP {resp.status_code}: {body_text}")

            return resp, request_started

        # Unreachable: the loop above always either returns or raises.
        raise RuntimeError("request failed after retry")

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> ChatResponse:
        """Send a chat request and return the parsed response.

    Args:
        messages: A list of message dicts as expected by the provider API.
            Each dict typically carries keys like ``role`` and ``content``.
        tools: Optional list of tool/function-schema dicts (as per the OpenAI
            format). Only included in the request body when non-empty.
        on_delta: Optional callback invoked with each assistant-text fragment as
            it streams in. Streaming (SSE) is requested only when this is set
            AND ``config.stream`` is true; the return value is identical either
            way. A provider that ignores ``stream`` and answers with plain JSON
            is handled transparently (``on_delta`` is then never called).

    Returns:
        A ``ChatResponse`` with ``text`` and ``tool_calls`` populated from
        ``choices[0].message``, plus ``prompt_tokens``/``completion_tokens``
        when the provider's response carried a ``usage`` field.

    Raises:
        OverCapError: When the provider returns HTTP 400 with a body mentioning
            *exceeds the context window* (Strata's wording).
        ResponseIdleError: When a streaming response makes no progress for
            ``_IDLE_CEILING_SECONDS`` (streaming path only; not retried).
        StreamStalledError: When the SSE stream died mid-drain and retrying
            here is unsafe — either it stalled before the first token on both
            attempts, or text had already been forwarded to ``on_delta``. The
            context is unchanged; the caller may re-issue the call if its
            delivery contract tolerates the already-forwarded fragments.
        RuntimeError: For all other non-2xx responses, including the HTTP status
            and response body text.
    """
        want_stream = on_delta is not None and self.config.stream
        body: Dict[str, Any] = {
            "model": self.config.model,
            "messages": to_wire_messages(messages),
        }
        # Sampling is server-authoritative (Strata applies the model card's
        # sampling for requests that name none); only override when explicitly
        # configured.
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature

        if want_stream:
            body["stream"] = True
            # Strata sends usage only when asked: with include_usage it is a
            # final chunk with empty ``choices`` and populated ``usage`` (as
            # already handled by ``_read_sse_response``); without it SSE
            # responses carry no usage, silently defeating F6.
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

        # A streaming attempt that dies mid-drain (per-read-gap timeout, severed
        # connection, truncated chunked body) is past the reach of
        # _request_with_retry, whose loop ends at the 2xx. Recovery depends on
        # whether the sink has seen anything: before the first text delta a
        # fresh attempt is invisible to the caller, so one is made here —
        # announced on stderr, because a silent retry is a ~10-minute gap that
        # reads as a hang to anything supervising this process by output
        # liveness. Once text HAS been forwarded, replaying would deliver part
        # of the answer twice, so the decision moves up: StreamStalledError
        # tells the caller the context is intact and a re-issue is its call
        # (turn/llm_call.py owns that retry).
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
