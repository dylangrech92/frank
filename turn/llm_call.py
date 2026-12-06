from __future__ import annotations

import sys
from typing import Callable

import compaction
import ui
from llm import ChatResponse, LLMClient, OverCapError, StreamStalledError
from session import Session
from turn.outcome import _over_cap_giveup
from turn.state import _TurnState

_MAX_STREAM_STALL_RETRIES = 2

_FOLD_RECOVERY_LIMIT = 3


def _record_llm_usage(
    session: Session,
    state: "_TurnState",
    response: ChatResponse,
    est: int,
) -> None:
    if response.prompt_tokens is not None:
        session.last_prompt_tokens = response.prompt_tokens
        print(
            ui.telemetry(
                f"usage: actual prompt_tokens={response.prompt_tokens} "
                f"vs estimated ~{est} tokens (delta {response.prompt_tokens - est:+d})"
            ),
            file=sys.stderr,
        )

    if response.prompt_tokens is not None:
        state.turn_report["usage"]["prompt_tokens"] = (
            (state.turn_report["usage"]["prompt_tokens"] or 0) + response.prompt_tokens
        )
    if response.completion_tokens is not None:
        state.turn_report["usage"]["completion_tokens"] = (
            (state.turn_report["usage"]["completion_tokens"] or 0)
            + response.completion_tokens
        )

    session.record_llm_call(
        response.prompt_tokens,
        response.completion_tokens,
        len(response.tool_calls),
    )


def _remeasure(
    session: Session,
    state: "_TurnState",
    tool_schemas: list[dict],
    step: str | None = None,
) -> tuple[list[dict], int]:
    context = session.assemble_context()
    est = compaction.estimate_tokens(context, tool_schemas)
    tag = "" if step is None else f" [{step} #{state.compactions}]"
    print(
        ui.telemetry(
            f"context: {len(context)} messages, ~{est} tokens (cap {state.cap}){tag}"
        ),
        file=sys.stderr,
    )
    return context, est


def _fold(
    session: Session,
    client: LLMClient,
    state: "_TurnState",
    tool_schemas: list[dict],
    reason: str,
) -> bool:
    print(ui.telemetry(f"compaction: {reason}"), file=sys.stderr)
    if not compaction.fold(session, client, tool_schemas):
        print(ui.telemetry("compaction: nothing left to fold"), file=sys.stderr)
        return False
    state.compactions += 1
    session.last_prompt_tokens = None
    _remeasure(session, state, tool_schemas, "post-compaction")
    return True


def _run_llm_with_compaction(
    session: Session,
    client: LLMClient,
    state: "_TurnState",
    tool_schemas: list[dict],
    delta_cb: Callable[[str], None] | None,
    verbose: bool,
    on_delta: Callable[[str], None] | None,
) -> ChatResponse | str:
    stream_stalls = 0
    folds = 0

    while True:
        if session.last_prompt_tokens is not None and session.last_prompt_tokens >= state.cap:
            folds += 1
            if folds > _FOLD_RECOVERY_LIMIT:
                return _over_cap_giveup(session, state, on_delta)
            _fold(
                session, client, state, tool_schemas,
                f"last prompt was {session.last_prompt_tokens} tokens (cap {state.cap})",
            )
        context, est = _remeasure(session, state, tool_schemas)

        if verbose:
            msg_lines: list[str] = []
            for i, m in enumerate(context):
                role_val = str(m.get("role", ""))
                content_val = str(m.get("content", ""))
                msg_lines.append(
                    f"assembled context\n[{i}] {role_val}: {content_val}"
                )
            print("\n".join(msg_lines), file=sys.stderr)

        try:
            state.streamed = 0
            state.turn_report["usage"]["llm_calls"] += 1
            response: ChatResponse = client.chat(context, tool_schemas, delta_cb)
        except OverCapError:
            folds += 1
            if folds > _FOLD_RECOVERY_LIMIT or not _fold(
                session, client, state, tool_schemas, "the provider rejected the request as too long"
            ):
                return _over_cap_giveup(session, state, on_delta)
            continue
        except StreamStalledError as exc:
            stream_stalls += 1
            if stream_stalls > _MAX_STREAM_STALL_RETRIES:
                raise
            print(
                ui.telemetry(
                    f"llm stream stalled ({exc}); re-issuing call "
                    f"(retry {stream_stalls}/{_MAX_STREAM_STALL_RETRIES})"
                ),
                file=sys.stderr,
            )
            continue

        state.est = est
        _record_llm_usage(session, state, response, est)
        return response
