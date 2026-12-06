from __future__ import annotations

import hashlib
import sys
from typing import Callable

import ui
from llm import ChatResponse
from session import Session
from turn.state import _TurnState

_GIVEUP_FILES_CAP = 10
_GIVEUP_RUNS_CAP = 5


def _turn_verified(state: "_TurnState") -> bool | None:
    if not state.mutated_paths:
        return None
    changed = state.turn_report["files_changed"]
    if changed and all(entry.get("reverted") is True for entry in changed):
        return None
    return not state.needs_verification


def _annotate_reverted_files(state: "_TurnState") -> None:
    from pathlib import Path as _Path

    for entry in state.turn_report["files_changed"]:
        key = entry.get("path")
        if key not in state.preimages:
            continue
        pre = state.preimages[key]
        target = _Path(key)
        if pre is None:
            if not target.exists():
                entry["reverted"] = True
            continue
        try:
            if (
                target.exists()
                and hashlib.sha256(target.read_bytes()).hexdigest() == pre
            ):
                entry["reverted"] = True
        except OSError:
            continue


def _stamp_turn_outcome(state: "_TurnState") -> None:
    _annotate_reverted_files(state)
    state.turn_report["verified"] = _turn_verified(state)


def _synthesize_giveup_answer(reason: str, retry_hint: str, state: "_TurnState") -> str:
    files = state.turn_report["files_changed"]
    runs = state.turn_report["verification_runs"]

    if not files and not runs:
        return f"{reason} No files were changed and nothing was run this turn — {retry_hint}"

    parts = [reason, "Work already applied this turn."]

    if files:
        seen: list[str] = []
        for entry in files:
            path = entry.get("path")
            if path and path not in seen:
                seen.append(path)
        shown = seen[:_GIVEUP_FILES_CAP]
        seg = "Files changed: " + ", ".join(shown)
        extra = len(seen) - len(shown)
        if extra > 0:
            seg += f" (+{extra} more)"
        parts.append(seg + ".")

    if runs:
        shown_runs = runs[:_GIVEUP_RUNS_CAP]
        rendered = [
            f"{r.get('tool')} {str(r.get('detail', ''))!r} "
            f"({'passed' if r.get('passed') else 'failed'})"
            for r in shown_runs
        ]
        seg = "Verification runs: " + "; ".join(rendered)
        extra = len(runs) - len(shown_runs)
        if extra > 0:
            seg += f" (+{extra} more)"
        parts.append(seg + ".")

    parts.append(
        "The turn was cut short, so parts of the request may be incomplete — "
        "review the applied changes before retrying."
    )
    return " ".join(parts)


def _finalize_giveup(
    session: Session,
    state: "_TurnState",
    reason: str,
    retry_hint: str,
    on_delta: Callable[[str], None] | None,
) -> str:
    msg = _synthesize_giveup_answer(reason, retry_hint, state)
    session.append_assistant(msg)
    state.turn_report["answer"] = msg
    _stamp_turn_outcome(state)
    if on_delta is not None:
        on_delta(msg + "\n")
    return msg


def _over_cap_giveup(
    session: Session, state: "_TurnState", on_delta: Callable[[str], None] | None
) -> str:
    reason = (
        "This turn was ended by the harness: the context went over the model's "
        "token budget and compaction could not reduce it further."
    )
    return _finalize_giveup(
        session, state, reason, "start a new session or shorten the request.", on_delta
    )


def _blocked_loop_giveup(
    session: Session, state: "_TurnState", on_delta: Callable[[str], None] | None
) -> str:
    print(
        ui.telemetry(
            f"loop-guard: escalated — turn force-finalized after "
            f"{state.blocked_streak} consecutive blocked calls"
        ),
        file=sys.stderr,
    )
    reason = (
        f"This turn was ended by the harness: the same tool call was repeated "
        f"and blocked {state.blocked_streak} times in a row with no progress."
    )
    return _finalize_giveup(
        session, state, reason, "rephrase or split the request and try again.", on_delta
    )


def _text_loop_giveup(
    session: Session,
    state: "_TurnState",
    emissions: int,
    on_delta: Callable[[str], None] | None,
) -> str:
    print(
        ui.telemetry(
            f"loop-guard: escalated — turn force-finalized after "
            f"{emissions} identical assistant messages"
        ),
        file=sys.stderr,
    )
    reason = (
        f"This turn was ended by the harness: the model sent the same message "
        f"{emissions} times while still calling tools, making no progress."
    )
    return _finalize_giveup(
        session, state, reason, "rephrase or split the request and try again.", on_delta
    )


def _render_report_answer(payload: dict) -> str:
    verdict = payload.get("verdict", "inconclusive")
    plan = payload.get("plan") or []
    assertions = payload.get("assertions") or []
    observations = (payload.get("observations") or "").strip()

    lines = [f"VERDICT: {verdict}"]

    if plan:
        lines.append("")
        lines.append("Plan:")
        lines.extend(f"  {i}. {step}" for i, step in enumerate(plan, 1))

    if assertions:
        lines.append("")
        lines.append("Assertions:")
        for i, item in enumerate(assertions, 1):
            lines.append(f"  {i}. [{item.get('verdict')}] {item.get('assertion')}")
            evidence = item.get("evidence") or {}
            detail = (evidence.get("detail") or "").strip()
            if detail:
                lines.append(f"     evidence ({evidence.get('kind')}): {detail}")
            artifact = evidence.get("artifact")
            if artifact:
                lines.append(f"     artifact: {artifact}")

    if observations:
        lines.append("")
        lines.append("Observations:")
        lines.append(f"  {observations}")

    return "\n".join(lines)


def _report_finalize(
    session: Session, state: "_TurnState", on_delta: Callable[[str], None] | None
) -> str:
    payload = state.terminal_report or {}
    msg = _render_report_answer(payload)
    session.append_assistant(msg)
    state.turn_report["answer"] = msg
    state.turn_report["report"] = {
        "verdict": payload.get("verdict"),
        "plan": payload.get("plan") or [],
        "assertions": payload.get("assertions") or [],
        "observations": payload.get("observations") or "",
    }
    _stamp_turn_outcome(state)
    if on_delta is not None:
        on_delta(msg + "\n")
    return msg


def _finalize_answer(
    session: Session,
    state: "_TurnState",
    response: ChatResponse,
    on_delta: Callable[[str], None] | None,
) -> str | None:
    text = response.text or ""

    if not text.strip() and not state.empty_answer_nudge_fired:
        state.empty_answer_nudge_fired = True
        print(
            ui.telemetry("empty-answer-nudge: fired (empty assistant turn)"),
            file=sys.stderr,
        )
        session.append_steer(
            "You produced no answer this turn. Respond now with a concise "
            "summary of what you did or found, grounded in the tool results "
            "above. Do not call more tools unless a result is genuinely missing."
        )
        return None

    final_text = text
    state.turn_report["answer"] = final_text
    _stamp_turn_outcome(state)

    if not text.strip():
        final_text = "(no response from model)"
        print(
            ui.telemetry("empty-answer: no text after retry — surfacing placeholder"),
            file=sys.stderr,
        )

    if on_delta is not None and final_text:
        if state.streamed == 0:
            on_delta(final_text)
        on_delta("\n")
    return final_text
