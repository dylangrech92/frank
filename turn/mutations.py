from __future__ import annotations

import hashlib

from llm import ToolCall
from tools.registry import get_tool
from turn.lint_delta import _lint_resolve_call_path
from turn.state import _TurnState


def _scan_new_mutations(events: list[dict]) -> tuple[bool, set[str]]:
    any_relevant = False
    paths: set[str] = set()
    for event in events:
        if event.get("kind") in ("created", "changed"):
            any_relevant = True
            path_val = event.get("path")
            if path_val:
                paths.add(path_val)
    return any_relevant, paths


_PREIMAGE_MAX_BYTES = 5 * 1024 * 1024


def _capture_preimage(state: "_TurnState", call: ToolCall, project_root: str) -> None:
    if getattr(get_tool(call.name), "parallel_safe", False):
        return
    key = _lint_resolve_call_path(call, project_root)
    if key is None or key in state.preimages or key in state.files_changed_seen:
        return
    from pathlib import Path as _Path

    target = _Path(key)
    if not target.exists():
        state.preimages[key] = None
        return
    try:
        if target.stat().st_size > _PREIMAGE_MAX_BYTES:
            return
        state.preimages[key] = hashlib.sha256(target.read_bytes()).hexdigest()
    except OSError:
        return


def _record_file_mutations(
    state: "_TurnState", call: ToolCall, new_events: list[dict]
) -> None:
    for event in new_events:
        if event.get("kind") not in ("created", "changed"):
            continue
        state.mutation_events += 1
        path = event.get("path")
        if path and path not in state.files_changed_seen:
            state.files_changed_seen.add(path)
            state.turn_report["files_changed"].append(
                {"path": path, "tool": call.name}
            )
