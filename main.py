import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import modes
import ui
from agent import handle_user_message
from config import Config, load as config_load
from dap.manager import DAPManager
from lsp.manager import LSPManager
from llm import LLMClient
from session import Session
from session_store import list_sessions
from runtime.process import reap_all
from tools.registry import activate_mode, current_mode, discover
from diagnostics import STORE

sys.modules.setdefault("main", sys.modules[__name__])


def register_mode_provider() -> None:
    from session import CONTEXT_PROVIDERS

    mode = modes.get_mode(current_mode() or "")
    CONTEXT_PROVIDERS.append(lambda _session: mode.instructions)


def session_start_jobs(session: Session) -> None:
    try:
        from memory.graph import register_graph_provider

        register_graph_provider()
    except Exception:
        pass


def _repair_interrupted_turn(session: Session) -> int:
    messages = session._messages

    last_idx = None
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            last_idx = i
            break

    if last_idx is None:
        return 0

    tool_calls = messages[last_idx]["tool_calls"]
    answered_ids = {
        m.get("tool_call_id")
        for m in messages[last_idx + 1:]
        if m.get("role") == "tool"
    }

    repaired = 0
    for call in tool_calls:
        call_id = call.get("id")
        if call_id in answered_ids:
            continue
        name = (call.get("function") or {}).get("name", "unknown")
        session.append_tool_result(
            call_id,
            name,
            "[interrupted] Tool call aborted: the turn was cancelled by the "
            "user (Ctrl-C) before this call produced a result.",
        )
        repaired += 1

    return repaired


def session_end_jobs(session: Session, client: LLMClient) -> None:
    try:
        import memory.consolidation as consolidation

        consolidation.drain_and_join()
        last = consolidation.pop_last_run()
        if last is not None:
            print(f"consolidation: final pass {last}", file=sys.stderr)
    except Exception as exc:
        print(f"session-end-consolidation-error: {exc}", file=sys.stderr)


SYSTEM_PROMPT = (
    "You are a coding agent working on the user's project through the tools in "
    "this request; they are the complete toolset for your mode. Decline briefly "
    "anything unrelated to this project or software work.\n"
    "\n"
    "Rules:\n"
    "- Batch tool calls as much as possible: put every call that does not need "
    "another call's result into the same response. Read all the files you need "
    "at once, run independent searches together, and make independent edits "
    "together.\n"
    "- Read whole files unless one is very large; a range you later have to "
    "widen costs another round.\n"
    "- Ground every claim in a tool result and cite it as path:line.\n"
    "- Fix causes, not symptoms. Make the smallest change that achieves the "
    "goal, and touch only what the task requires.\n"
    "- When a call errors, fix what the error names before retrying; never "
    "resend identical arguments.\n"
    "- When a tool misbehaves (reports success but nothing changed, returns "
    "something wrong, or an instruction contradicts another), call report_issue "
    "and carry on. Describing it in your answer does not reach the people who "
    "maintain the tools; report_issue does.\n"
    "- Stop calling tools once you have what you need. Always end with a "
    "plain-text answer, and state any assumption you made about an ambiguous "
    "request."
)

MANAGER: LSPManager | None = None

DEBUG_MANAGER: DAPManager | None = None

SESSION: Session | None = None


def _browser_start_run(cfg: Config, project_root: str) -> None:
    if current_mode() != "verify":
        return

    from runtime import browser

    browser.configure(cfg.browser)
    run_dir = Path(project_root) / ".coding_agent" / "runs" / SESSION.session_id  # type: ignore[union-attr]
    run_dir.mkdir(parents=True, exist_ok=True)
    browser.get_session().run_dir = run_dir


def _browser_finish_run(session: Session) -> None:
    if current_mode() != "verify":
        return

    from runtime import browser

    bs = browser.get_session()
    bs.shutdown()

    report = getattr(session, "turn_report", None)
    if report is None:
        return
    run_dir = bs.run_dir
    trace = run_dir / "trace.zip" if run_dir is not None else None
    report["artifacts_dir"] = str(run_dir) if run_dir is not None else None
    report["trace"] = str(trace) if trace is not None and trace.exists() else None


def _build_envelope(
    session: Session, status: str, error: str | None, duration_s: float
) -> dict:
    report = getattr(session, "turn_report", None) or {}
    usage = report.get("usage") or {}
    return {
        "envelope": 1,
        "status": status,
        "error": error,
        "answer": report.get("answer"),
        "verified": report.get("verified", False),
        "files_changed": report.get("files_changed", []),
        "verification_runs": report.get("verification_runs", []),
        "report": report.get("report"),
        "artifacts_dir": report.get("artifacts_dir"),
        "trace": report.get("trace"),
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "llm_calls": usage.get("llm_calls", 0),
        },
        "session_id": session.session_id,
        "duration_s": duration_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Coding agent CLI")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Dump the exact assembled context per LLM call and echo tool activity",
    )
    default_config = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    parser.add_argument(
        "--config",
        default=default_config,
        help=f"Path to the config file (default: {default_config})",
    )
    parser.add_argument(
        "--session",
        default=None,
        metavar="ID",
        help="Resume an existing session by id instead of starting a fresh one",
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="List available session ids for the current project directory and exit",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Colorize interactive output (tool calls, results, telemetry, errors)",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        default=None,
        metavar="TEXT",
        help=(
            "One-shot mode: run this single task instead of the REPL, print the "
            "final answer to stdout, and exit (0 on success, 1 on error). "
            "Pass '-' to read the task from stdin."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "One-shot mode only (requires -p/--prompt): print exactly one JSON "
            "result envelope to stdout instead of prose. Streaming/telemetry on "
            "stderr and exit codes are unchanged."
        ),
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=modes.mode_names(),
        help=(
            "Tool mode for this run — fixes the exact tool set available for "
            "the whole process (research/code/test/performance_debug). "
            "Required for every launch that starts an agent (REPL or one-shot "
            "alike); not required with --list-sessions, which never launches one."
        ),
    )
    args = parser.parse_args()
    if args.json and args.prompt is None:
        parser.error("--json requires -p/--prompt")
    if not args.list_sessions and args.mode is None:
        parser.error(f"--mode is required (choices: {', '.join(modes.mode_names())})")
    ui.enable(args.pretty)

    project_root: str = os.getcwd()

    if args.list_sessions:
        sessions = list_sessions(project_root)
        if not sessions:
            print("No sessions found for this project.")
        else:
            for session_id, count in sessions:
                count_str = f"{count} message(s)" if count is not None else "unknown message count"
                print(f"{session_id}  ({count_str})")
        return

    os.environ["CODING_AGENT_CONFIG"] = os.path.abspath(args.config)

    try:
        cfg: Config = config_load(args.config)
    except FileNotFoundError as exc:
        print(ui.error(str(exc)), file=sys.stderr)
        sys.exit(1)

    print(ui.telemetry(f"config: {os.path.abspath(args.config)}"), file=sys.stderr)

    discover()
    vision_extra: tuple[str, ...] = ("vision",) if cfg.vision is not None else ()
    try:
        activate_mode(args.mode, extra_tools=vision_extra)
    except ValueError as exc:
        print(ui.error(str(exc)), file=sys.stderr)
        sys.exit(2)
    print(ui.telemetry(f"mode: {args.mode}"), file=sys.stderr)
    client = LLMClient(cfg.llm)
    try:
        if args.session:
            session = Session.resume(project_root, cfg.llm.model, SYSTEM_PROMPT, args.session)
        else:
            session = Session(project_root, cfg.llm.model, SYSTEM_PROMPT)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(ui.error(str(exc)), file=sys.stderr)
        sys.exit(1)

    global SESSION
    SESSION = session

    exit_code = 0
    try:
        register_mode_provider()
        session_start_jobs(session)

        global MANAGER
        manager = LSPManager(cfg.language_servers, project_root)
        MANAGER = manager
        manager.on_client_start = lambda client: client.on_notification(
            "textDocument/publishDiagnostics", STORE.handle_publish
        )
        manager.on_purge(STORE.purge)

        def _prewarm() -> None:
            for line in manager.prewarm():
                print(ui.telemetry(line), file=sys.stderr)

        prewarm_thread = threading.Thread(target=_prewarm, name="lsp-prewarm", daemon=True)
        prewarm_thread.start()

        print(
            ui.telemetry(
                f"Starting coding-agent on model '{session.model}' "
                f"| session id: {session.session_id} "
                f"| transcript at {session.transcript_path}"
            ),
            file=sys.stderr,
        )

        global DEBUG_MANAGER
        DEBUG_MANAGER = DAPManager(cfg.debug_adapters, project_root)

        _browser_start_run(cfg, project_root)

        if args.prompt is not None:
            task = sys.stdin.read() if args.prompt == "-" else args.prompt
            task = task.strip()
            if not task:
                if args.json:
                    print(json.dumps(
                        _build_envelope(session, "error", "one-shot task is empty", 0.0)
                    ))
                else:
                    print(ui.error("one-shot task is empty"), file=sys.stderr)
                exit_code = 1
            else:
                def _stderr_delta(piece: str) -> None:
                    sys.stderr.write(piece)
                    sys.stderr.flush()

                start_t = time.monotonic()
                try:
                    answer: str = handle_user_message(
                        task, session, client, args.verbose, cfg.compaction,
                        on_delta=_stderr_delta,
                    )
                    _browser_finish_run(session)
                    if args.json:
                        duration_s = time.monotonic() - start_t
                        print(
                            json.dumps(_build_envelope(session, "ok", None, duration_s)),
                            flush=True,
                        )
                    else:
                        print(answer, flush=True)
                except Exception as exc:
                    duration_s = time.monotonic() - start_t
                    error_msg = f"{type(exc).__name__}: {exc}"
                    _browser_finish_run(session)
                    if args.json:
                        print(json.dumps(
                            _build_envelope(session, "error", error_msg, duration_s)
                        ), flush=True)
                    else:
                        print(ui.error(f"Error: {error_msg}"), file=sys.stderr)
                    exit_code = 1
        else:
            while True:
                try:
                    text: str = input(ui.prompt_marker("> "))
                except (EOFError, KeyboardInterrupt):
                    print()
                    break

                stripped = text.strip()
                if not stripped:
                    continue
                if stripped in ("exit", "quit"):
                    break

                first_piece = True

                def _stdout_delta(piece: str) -> None:
                    nonlocal first_piece
                    if first_piece:
                        first_piece = False
                        sys.stdout.write(ui.assistant(""))
                    sys.stdout.write(piece)
                    sys.stdout.flush()

                try:
                    handle_user_message(
                        stripped, session, client, args.verbose, cfg.compaction,
                        on_delta=_stdout_delta,
                    )
                except KeyboardInterrupt:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    repaired = _repair_interrupted_turn(session)
                    note = "Turn interrupted (Ctrl-C) — back at the prompt."
                    if repaired:
                        note += f" Repaired {repaired} pending tool result(s) in the transcript."
                    print(ui.error(note), file=sys.stderr)
                    continue
                except Exception as exc:
                    print(ui.error(f"Error: {type(exc).__name__}: {exc}"), file=sys.stderr)
                    continue

        reaped = reap_all()
        if reaped:
            print(
                f'Reaped {len(reaped)} background process(es).',
                file=sys.stderr,
            )

        prewarm_thread.join(timeout=10)
        if MANAGER is not None:
            MANAGER.shutdown_all()

        if DEBUG_MANAGER is not None and DEBUG_MANAGER.active:
            DEBUG_MANAGER.stop()

        _browser_finish_run(session)

        session_end_jobs(session, client)
    finally:
        session.close()

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
