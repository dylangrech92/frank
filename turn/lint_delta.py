from __future__ import annotations


from llm import ToolCall



_LINT_TRACKED_TOOLS = frozenset({"write_file", "edit_file"})

_LINT_DELTA_CAP = 20


def _lint_resolve_call_path(call: ToolCall, project_root: str) -> str | None:
    path_val = call.arguments.get("path")
    if not isinstance(path_val, str) or not path_val:
        return None
    try:
        from tools._sandbox import resolve_in_root

        return str(resolve_in_root(project_root, path_val))
    except Exception:
        return None


def _lint_pre_snapshot(call: ToolCall, project_root: str):
    if call.name not in _LINT_TRACKED_TOOLS:
        return None

    resolved_path = _lint_resolve_call_path(call, project_root)
    if resolved_path is None:
        return None

    try:
        from tools._lint import EXTENSION_LANGUAGE, WHOLE_WORKSPACE_LANGUAGES, run_lint
        from pathlib import Path as _Path

        language = EXTENSION_LANGUAGE.get(_Path(resolved_path).suffix.lower())
        if language is None or language in WHOLE_WORKSPACE_LANGUAGES:
            return None

        report = run_lint([resolved_path], project_root)
        if report.unavailable:
            return None
        return report.issues
    except Exception:
        return None


def _reported_by_language_server(resolved_path: str, events: list[dict]) -> tuple[set[tuple[int, int]], bool]:
    try:
        from diagnostics import STORE
        from lsp.manager import path_to_uri
        import main as main_module

        manager = main_module.MANAGER
        uri = path_to_uri(resolved_path)
        if manager is None or uri not in getattr(manager, "_open_docs", {}):
            return set(), False
        baseline = next((e.get("baseline", 0) for e in events if e.get("uri") == uri), None)
        if baseline is not None:
            STORE.wait_for_publish([uri], {uri: baseline}, 2.0)
        return STORE.problem_positions(uri), STORE.fails_to_parse(uri)
    except Exception:
        return set(), False


def _lint_delta_suffix(pre_issues, call: ToolCall, project_root: str, events: list[dict]) -> str:
    resolved_path = _lint_resolve_call_path(call, project_root)
    if resolved_path is None:
        return ""

    try:
        from tools._lint import run_lint

        report = run_lint([resolved_path], project_root)
        if report.unavailable:
            return ""

        pre_keys = {(i.path, i.line, i.col, i.rule, i.message) for i in pre_issues}
        new_issues = [
            i for i in report.issues
            if (i.path, i.line, i.col, i.rule, i.message) not in pre_keys
        ]
        if new_issues:
            reported, unparsable = _reported_by_language_server(resolved_path, events)
            reported_lines = {line for line, _ in reported}
            new_issues = [] if unparsable else [
                i for i in new_issues
                if (i.line, i.col) not in reported and not (i.col == 0 and i.line in reported_lines)
            ]
        if not new_issues:
            return ""

        shown = new_issues[:_LINT_DELTA_CAP]
        lines = [f"[lint] {i.path}:{i.line} {i.rule} {i.message}" for i in shown]
        remaining = len(new_issues) - len(shown)
        if remaining > 0:
            lines.append(f"[lint] +{remaining} more")
        return "\n\n" + "\n".join(lines)
    except Exception:
        return ""
