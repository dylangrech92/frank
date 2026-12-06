import base64
import json
import sys
import compaction
import ui
import vision

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from llm import ChatResponse, LLMClient, ToolCall
from session import Session
from tools.registry import dispatch, get_tool, schemas
from tools.result import ToolResult
from turn.lint_delta import (
    _lint_delta_suffix,
    _lint_pre_snapshot,
    _lint_resolve_call_path,
)
from turn.llm_call import _run_llm_with_compaction
from turn.outcome import (
    _blocked_loop_giveup,
    _finalize_answer,
    _report_finalize,
    _text_loop_giveup,
)
from turn.rendering import _guard_oversize_result, render_tool_result
from turn.guards import (
    _batch_exceeds_repeat_cap,
    _loop_guard_check,
    _repeat_call_check,
    _repeat_cap_block_count,
    _round_abandoned_result,
    _text_runaway_count,
)
from turn.mutations import (
    _capture_preimage,
    _record_file_mutations,
    _scan_new_mutations,
)
from turn.steering import _BLOCKED_ROUND_STEER, _BLOCKED_STREAK_CAP
from turn.state import _TurnState
from turn.verification import (
    _record_verification_run,
    _REPEAT_CALL_CAP,
    _VERIFICATION_TOOLS,
)


_TURN_MUTATIONS: list[dict] = []


def _mutate_tracker(event: dict) -> None:
    record = dict(event)
    try:
        from diagnostics import STORE
        from lsp.manager import path_to_uri

        uri = path_to_uri(record.get("path", ""))
        record["uri"] = uri
        record["baseline"] = STORE.snapshot_counts([uri]).get(uri, 0)
    except Exception:
        pass
    _TURN_MUTATIONS.append(record)


from tools import _sandbox

_sandbox.subscribe_mutations(_mutate_tracker)


def diagnostics_snapshot(calls=()):
    try:
        from diagnostics import STORE
        import main as main_module

        manager = main_module.MANAGER
        if manager is not None and not all(getattr(get_tool(c.name), "parallel_safe", False) for c in calls):
            for _, client in manager.snapshot_clients():
                client.wait_for_idle()
        return STORE.snapshot_issues()
    except Exception as exc:  # noqa: E722
        print(f"diagnostics-snapshot-error: {exc}", file=sys.stderr, flush=True)
        return None


def diagnostics_inject_summary(session: Session, baseline) -> None:
    events = list(_TURN_MUTATIONS)
    _TURN_MUTATIONS.clear()

    if not events or baseline is None:
        return

    try:
        from diagnostics import STORE
        from lsp.manager import path_to_uri
        import main as main_module

        manager = main_module.MANAGER
        seen_uris: set[str] = set()
        filtered_uris: list[str] = []
        baselines: dict[str, int] = {}
        edited_languages: set[str] = set()

        for event in events:
            kind = event.get("kind")
            path_val = event.get("path", "")

            if kind not in ("created", "changed"):
                continue

            if manager is None:
                break

            lang_id = manager.language_for_path(path_val)
            if lang_id is None:
                continue

            uri_str = event.get("uri") or path_to_uri(path_val)
            open_docs = getattr(manager, "_open_docs", {})

            if uri_str in seen_uris or uri_str not in open_docs:
                continue

            seen_uris.add(uri_str)
            filtered_uris.append(uri_str)
            edited_languages.add(lang_id)
            baselines[uri_str] = event.get("baseline", 0)

        if filtered_uris:
            STORE.wait_for_publish(filtered_uris, baselines, 2.0)
            for language, client in manager.snapshot_clients():
                if language in edited_languages:
                    client.settle_after_save()

        s = STORE.summary(baseline)
        if s is not None:
            session.amend_last_tool_result(s)

    except Exception as exc:  # noqa: E722
        print(f"diagnostics-inject-error: {exc}", file=sys.stderr, flush=True)


def orientation_maybe_seed(session: Session) -> None:
    try:
        import memory.orientation as orientation

        orientation.orientation_maybe_seed(session)
    except Exception:
        pass


def consolidation_maybe_extract(session: Session, client: LLMClient) -> None:
    try:
        import memory.consolidation as consolidation
    except Exception:
        return

    last = consolidation.pop_last_run()
    if last is not None:
        print(
            f"consolidation: last pass ran={last.get('ran')} added={last.get('added')} "
            f"updated={last.get('updated')} deleted={last.get('deleted')} "
            f"decisions={last.get('decisions')} pivots={last.get('pivots')} "
            f"reason={last.get('reason')}",
            file=sys.stderr,
        )

    turn_report = dict(getattr(session, "turn_report", {}) or {})
    messages_tail = list(session._messages[-consolidation.TRANSCRIPT_TAIL_MESSAGES :])
    try:
        consolidation.enqueue(str(session.project_root), turn_report, messages_tail, client)
        print("consolidation: enqueued turn for background reconciliation", file=sys.stderr)
    except Exception as exc:
        print(f"consolidation-enqueue-error: {exc}", file=sys.stderr)


def _dispatch_sequential_call(
    session: Session,
    state: "_TurnState",
    call: ToolCall,
) -> tuple[ToolResult, str]:
    lint_suffix = ""
    print(
        ui.tool_call(f"Tool call: {call.name}({json.dumps(call.arguments)})"),
        file=sys.stderr,
    )
    pre_mutation_len = len(_TURN_MUTATIONS)
    lint_pre = _lint_pre_snapshot(call, str(session.project_root))
    _capture_preimage(state, call, str(session.project_root))
    _repeat_n = _repeat_cap_block_count(call.name, call.arguments, state.seen_calls)
    if _repeat_n is not None:
        result: ToolResult = ToolResult.err(
            f"{call.name} has already been called {_repeat_n} "
            f"times this turn with identical arguments. Repeating "
            f"it makes no progress — the call is blocked. Change "
            f"your arguments or approach, or stop and report what "
            f"you have.",
            code="loop-guard-blocked",
        )
        state.blocked_streak += 1
        print(
            ui.telemetry(
                f"loop-guard: blocked repeated {call.name} "
                f"(#{_repeat_n + 1} identical this turn)"
            ),
            file=sys.stderr,
        )
    else:
        result = dispatch(call.name, call.arguments)
        state.blocked_streak = 0
    new_events = _TURN_MUTATIONS[pre_mutation_len:]
    if new_events:
        any_relevant, new_paths = _scan_new_mutations(new_events)
        if any_relevant:
            state.needs_verification = True
            state.mutated_paths |= new_paths
            _record_file_mutations(state, call, new_events)
            resolved_call_path = _lint_resolve_call_path(
                call, str(session.project_root)
            )
            if lint_pre is not None and resolved_call_path in new_paths:
                lint_suffix = _lint_delta_suffix(
                    lint_pre, call, str(session.project_root)
                )
    return result, lint_suffix


def _attach_screenshot(session: Session, image_path: str, call_id: str) -> None:
    try:
        data = Path(image_path).read_bytes()
    except OSError as exc:
        session.append_user(
            f"[screenshot at {image_path} could not be read back and is NOT "
            f"attached: {exc}. Do not describe its contents — capture it again "
            f"or use a different signal.]"
        )
        return

    data_uri = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    label = f"Screenshot for tool call {call_id}"

    vision_provider = vision.vision_client()
    if vision_provider is None:
        session.append_screenshot(image_path, data_uri, label=label)
        return

    description = vision.describe_image(session, vision_provider, data_uri, label)
    if description is None:
        session.append_user(
            f"[screenshot at {image_path} was captured but is NOT attached and "
            f"could NOT be described: the vision provider returned no usable "
            f"description. Do not describe its contents — capture it again or "
            f"use a different signal.]"
        )
        return

    print(
        ui.telemetry(
            f"vision: {image_path} described in {len(description)} char(s); the "
            f"image was not attached"
        ),
        file=sys.stderr,
    )
    session.append_screenshot_description(image_path, description)


def _dispatch_round(
    session: Session,
    state: "_TurnState",
    response: ChatResponse,
    on_delta: Callable[[str], None] | None,
) -> None:
    calls = response.tool_calls
    diag_baseline = diagnostics_snapshot(calls)
    if on_delta is not None and response.text:
        if state.streamed == 0:
            on_delta(response.text)
        on_delta("\n")

    parallel_results: list[ToolResult] | None = None
    if (
        len(calls) > 1
        and all(getattr(get_tool(c.name), "parallel_safe", False) for c in calls)
        and not _batch_exceeds_repeat_cap(calls, state.seen_calls)
    ):
        for call in calls:
            print(
                ui.tool_call(f"Tool call: {call.name}({json.dumps(call.arguments)})"),
                file=sys.stderr,
            )
        with ThreadPoolExecutor(max_workers=min(8, len(calls))) as pool:
            parallel_results = list(
                pool.map(lambda c: dispatch(c.name, c.arguments), calls)
            )
        state.blocked_streak = 0

    blocked_this_round = False
    pending_images: list[tuple[str, str]] = []
    for i, call in enumerate(calls):
        if state.blocked_streak >= _BLOCKED_STREAK_CAP:
            remaining = calls[i:]
            print(
                ui.telemetry(
                    f"loop-guard: round abandoned — {len(remaining)} undispatched "
                    f"call(s) after {state.blocked_streak} consecutive blocks"
                ),
                file=sys.stderr,
            )
            abandoned = _round_abandoned_result(state.blocked_streak)
            for skipped in remaining:
                session.append_tool_result(
                    skipped.id,
                    skipped.name,
                    render_tool_result(skipped.name, abandoned),
                )
            break

        if parallel_results is not None:
            result = parallel_results[i]
            lint_suffix = ""
        else:
            result, lint_suffix = _dispatch_sequential_call(session, state, call)
        if result.code == "loop-guard-blocked":
            blocked_this_round = True

        if call.name == "report" and result.status == "success":
            if state.terminal_report is None:
                state.terminal_report = dict(call.arguments)

        if call.name in _VERIFICATION_TOOLS:
            _record_verification_run(state, call, result)

        rendered = render_tool_result(call.name, result)
        result, rendered = _guard_oversize_result(
            call.name, result, rendered, state.cap, state.est
        )
        rendered = _loop_guard_check(call.name, rendered, state.seen_errors)
        rendered = _repeat_call_check(
            call.name, call.arguments, result, rendered, state.seen_calls,
            state.seen_renders, state.compactions, state.mutation_events,
        )
        if lint_suffix:
            rendered = rendered + lint_suffix

        print(ui.tool_result(rendered), file=sys.stderr)

        session.append_tool_result(call.id, call.name, rendered)

        image_path = result.meta.get("image_path") if result.status == "success" else None
        if image_path:
            pending_images.append((str(image_path), call.id))

    diagnostics_inject_summary(session, diag_baseline)

    for image_path, call_id in pending_images:
        _attach_screenshot(session, image_path, call_id)

    if blocked_this_round and 0 < state.blocked_streak < _BLOCKED_STREAK_CAP:
        session.append_steer(_BLOCKED_ROUND_STEER.format(n=_REPEAT_CALL_CAP))


def handle_user_message(
    text: str,
    session: Session,
    client: LLMClient,
    verbose: bool = False,
    compaction_cfg: dict | None = None,
    on_delta: Callable[[str], None] | None = None,
) -> str:
    session.append_user(text)
    orientation_maybe_seed(session)

    turn_report: dict = {
        "files_changed": [],
        "verification_runs": [],
        "verified": None,
        "answer": None,
        "report": None,
        "usage": {"prompt_tokens": None, "completion_tokens": None, "llm_calls": 0},
    }
    session.turn_report = turn_report

    window = client.config.context_limit
    comp_cfg = compaction_cfg or {}
    state = _TurnState(
        turn_report=turn_report,
        cap=compaction.compute_cap(window, comp_cfg),
        window=window,
        comp_cfg=comp_cfg,
    )

    def _sink(piece: str) -> None:
        state.streamed += len(piece)
        on_delta(piece)  # type: ignore[misc]  # only ever passed when on_delta is set

    delta_cb = _sink if on_delta is not None else None

    answer: str
    while True:
        tool_schemas = schemas()

        outcome = _run_llm_with_compaction(
            session, client, state, tool_schemas, delta_cb, verbose, on_delta
        )
        if isinstance(outcome, str):
            answer = outcome
            break
        response = outcome

        tool_calls: list[ToolCall] | None = (
            response.tool_calls if response.tool_calls else None
        )

        if response.tool_calls:
            emissions = _text_runaway_count(response.text or "", state.seen_texts)
            if emissions:
                answer = _text_loop_giveup(session, state, emissions, on_delta)
                break

        session.append_assistant(
            response.text or "", tool_calls=tool_calls, reasoning=response.reasoning
        )

        if not response.tool_calls:
            final = _finalize_answer(session, state, response, on_delta)
            if final is not None:
                answer = final
                break
            continue

        _dispatch_round(session, state, response, on_delta)

        if state.terminal_report is not None:
            answer = _report_finalize(session, state, on_delta)
            break

        if state.blocked_streak >= _BLOCKED_STREAK_CAP:
            answer = _blocked_loop_giveup(session, state, on_delta)
            break

    consolidation_maybe_extract(session, client)
    return answer
