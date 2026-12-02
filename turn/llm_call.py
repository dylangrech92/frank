"""One chat call, folding the context first when the provider says it is full.

``_run_llm_with_compaction`` is the single place a turn talks to the model. Its
gate reads the provider's own count: when the previous response's real prompt
size reached the cap, or the provider rejects a request as too long, the turn
is folded (``compaction.fold``) before the call is made. ``_record_llm_usage``
records that count after every call, which is what re-arms the gate.
"""

from __future__ import annotations

import sys
from typing import Callable

import compaction
import ui
from llm import ChatResponse, LLMClient, OverCapError, StreamStalledError
from session import Session
from turn.outcome import _over_cap_giveup
from turn.state import _TurnState

# How many times one logical LLM call may be re-issued after its SSE stream
# died mid-drain (StreamStalledError). Kept small: a transient backend hiccup
# recovers on the first retry, a wedged backend won't recover on any — and
# each stalled attempt can already burn the full per-read-gap timeout.
_MAX_STREAM_STALL_RETRIES = 2

# Folds allowed in a row without one successful call, as in Chalie: past this,
# the request cannot be made to fit and the turn ends as over the cap.
_FOLD_RECOVERY_LIMIT = 3


def _record_llm_usage(
    session: Session,
    state: "_TurnState",
    response: ChatResponse,
    est: int,
) -> None:
    """Fold a completed chat response's token usage into session + turn stats.

    The real ``prompt_tokens`` (the compaction gate's input), S4 per-turn usage
    accumulation on ``turn_report``, and the cumulative stats.json row. Usage
    fields stay ``None`` all turn on providers that never report usage.
    """
    if response.prompt_tokens is not None:
        session.last_prompt_tokens = response.prompt_tokens
        print(
            ui.telemetry(
                f"usage: actual prompt_tokens={response.prompt_tokens} "
                f"vs estimated ~{est} tokens (delta {response.prompt_tokens - est:+d})"
            ),
            file=sys.stderr,
        )

    # S4 — sum usage across every LLM call this turn (None until the first
    # real figure arrives, then a running total).
    if response.prompt_tokens is not None:
        state.turn_report["usage"]["prompt_tokens"] = (
            (state.turn_report["usage"]["prompt_tokens"] or 0) + response.prompt_tokens
        )
    if response.completion_tokens is not None:
        state.turn_report["usage"]["completion_tokens"] = (
            (state.turn_report["usage"]["completion_tokens"] or 0)
            + response.completion_tokens
        )

    # Usage stats: fold this LLM call into the session's cumulative stats.json
    # row (run time, tool-call count, token totals).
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
    """Re-assemble the context and estimate its size.

    The estimate is for telemetry and the oversize-result guard; the gate
    itself reads the provider's real count. ``step`` tags the telemetry line
    (``"post-compaction"``) or is ``None`` for the plain pre-call measurement.
    """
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
    """Fold the context once; True when it changed (``compaction.fold``)."""
    print(ui.telemetry(f"compaction: {reason}"), file=sys.stderr)
    if not compaction.fold(session, client):
        print(ui.telemetry("compaction: nothing left to fold"), file=sys.stderr)
        return False
    state.compactions += 1
    # The recorded count described the context before the fold; the next
    # response re-arms the gate with a fresh one.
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
    """Make one chat call, folding the context first whenever it is full.

    The gate: the previous response's real prompt size reached ``state.cap``,
    or the provider rejected this request as too long (``OverCapError``). Either
    one folds the context (``compaction.fold``). A gate fold that finds nothing
    left to fold still sends the request, since the cap sits below the window
    and the provider has the final say; a rejection with nothing left to fold,
    or ``_FOLD_RECOVERY_LIMIT`` folds in a row without a successful call, ends
    the turn as over the cap. When the SSE stream dies without a complete
    response (``StreamStalledError``), the call is re-issued up to
    ``_MAX_STREAM_STALL_RETRIES`` times — the context is unchanged by the failed
    call, and this is the one caller that may retry past forwarded deltas:
    fragments already streamed belong to the abandoned response, the retried
    call re-delivers the whole answer, and the telemetry line between them makes
    the discard visible.

    Returns the ``ChatResponse`` on success, or the over-cap give-up string
    (already delivered to the transcript/on_delta) — the caller returns that
    string as the turn's answer.
    """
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

        # S3 — hard verify gate: once the H1 bounce has fired and the mutation
        # is still unresolved, this call's answer may need a harness-added
        # "[UNVERIFIED CHANGES] " prefix decided *after* the response is fully
        # in hand. Streaming the raw text through on_delta as it arrives would
        # violate the "sink receives the final text exactly once" contract (the
        # prefix must lead, and it can't be inserted retroactively into an
        # already-streamed prefix-less stream). So this one call is buffered
        # (delta_cb withheld) and delivered whole — with or without the marker —
        # once the gate decision is made in _finalize_answer. Any iteration
        # where the gate isn't in this pending state streams exactly as before.
        try:
            state.streamed = 0
            gate_pending = state.verification_nudge_fired and state.needs_verification
            chat_delta_cb = None if gate_pending else delta_cb
            state.turn_report["usage"]["llm_calls"] += 1
            response: ChatResponse = client.chat(context, tool_schemas, chat_delta_cb)
        except OverCapError:
            folds += 1
            if folds > _FOLD_RECOVERY_LIMIT or not _fold(
                session, client, state, tool_schemas, "the provider rejected the request as too long"
            ):
                return _over_cap_giveup(session, state, on_delta)
            continue
        except StreamStalledError as exc:
            # The SSE stream died without a complete response (llm.py already
            # burned its own pre-first-token attempt). The failed call changed
            # nothing in the session, so re-issuing it is safe; any fragments
            # already streamed belong to the abandoned response and the retried
            # call re-delivers the whole answer. state.streamed resets at the
            # top of the try, so the answer-already-streamed accounting starts
            # fresh with the retry.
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
