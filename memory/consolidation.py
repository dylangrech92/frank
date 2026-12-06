from __future__ import annotations

import os
import queue
import re
import subprocess

import threading
from typing import TYPE_CHECKING

from memory.consolidation_ops import (
    _log,
)

from memory.consolidation_apply import (
    _apply_atom_op,
    _apply_decision_op,
    _apply_delete_op,
    _apply_pivot_op,
)

if TYPE_CHECKING:
    from memory.recall import MemoryContext

TRANSCRIPT_TAIL_MESSAGES = 12
TOP_K_SIMILAR = 8
GRAPH_CANDIDATES = 5
MAX_DIFF_CHARS = 4000
MAX_MINED_CHARS = 8000

_CONSOLIDATION_SYSTEM_PROMPT = """You maintain TWO durable records for a software project, from one completed task's code diff and/or transcript tail:

1. KNOWLEDGE ATOMS -- reusable concepts, vocabulary, cross-cutting flows, invariants, conventions, gotchas, and domain facts learned by investigation (counts, inventories, configuration values, capabilities, behavior). NOT pure code-location trivia like "the function at line N does Z" or "X is defined at path:line" -- a separate, zero-LLM project skeleton already answers exactly where symbols live. A file path may still appear as an atom's anchor; the ban is on facts whose ONLY content is a location.
2. THE DECISION RECORD -- the project's design decisions and the reversals of them. When this task chose one approach over alternatives, adopted a constraint, or settled a design question, that is a DECISION. When this task overturns an earlier decision, that is a PIVOT.

You are shown the diff/transcript for this task plus the existing atoms and decisions most similar to it. Decide what durable knowledge AND what decisions this task establishes, then return operations against the store.

Return ONLY a JSON array of operation objects (no prose, no markdown fences). Each object is ONE of:

Atom operation:
{"op": "ADD" | "UPDATE" | "DELETE" | "NOOP", "kind": "project" | "convention", "key": "short-stable-identifier", "value": "the durable insight, stated atomically", "confidence": 0.0-1.0, "anchor_path": "relative/path/to/file.ext" or null}

Decision operation:
{"op": "DECISION", "title": "short imperative title", "body": "what was chosen AND which alternative was rejected and why"}

Pivot operation (this task reversed or replaced a decision listed under "Existing decisions" below):
{"op": "PIVOT", "title": "short imperative title", "body": "what changed and why it overturns the prior decision", "supersedes": ["exact title copied from the existing-decisions block", 12]}

Rules:
- ADD: a new durable, reusable fact not already present below -- including a concrete count/inventory/configuration value the task discovered (e.g. "this project registers N of X"), not only abstract concepts. Example NOOP-worthy: "I checked the file and found the function" (transient narration, no reusable content).
- UPDATE: this task refines, corrects, or SUPERSEDES an atom shown below -- reuse that atom's EXACT key.
- DELETE: an atom shown below is now wrong/abandoned -- give its exact key.
- NOOP: nothing durable (transient chatter, restates something already known). Prefer NOOP over a low-value ADD, but a concrete fact the user or agent explicitly established this task is NOT low-value merely for being short.
- If a later reply in the transcript CORRECTS an earlier claim (yours or an existing atom shown below), you MUST emit an UPDATE (same key when an existing atom matches) with the corrected value -- never leave a superseded wrong fact standing.
- confidence: how durable/important/reusable this atom is for a FUTURE task (0=trivial, 1=core invariant). Be conservative.
- anchor_path: the single file this insight is most about, if the transcript/diff names one; else null (repo-wide).
- kind is ALWAYS "project" (a fact about this codebase) or "convention" (an observed coding convention/style).
- DECISION: emit one when the task chose an approach among alternatives, adopted a constraint, or settled a design question -- name the rejected alternative and why in the body. Do NOT emit a decision for a mechanical edit (a rename, a value tweak, a formatting change). A few real decisions beat many noisy ones.
- PIVOT: emit one only when the task reverses or replaces a decision shown in the existing-decisions block. Each "supersedes" entry is the TITLE of that decision copied verbatim from the block (preferred) or its [id].
- Prefer FEW high-value atoms and decisions over many trivial ones."""

_NAMED_PATH_RE = re.compile(r"[\w./-]+\.[A-Za-z]{1,10}(?::\d+)?")


def _file_diff(path: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "diff", "HEAD", "--", path],
            cwd=os.path.dirname(path) or ".",
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    diff = result.stdout
    if not diff.strip():
        return None
    return diff[:MAX_DIFF_CHARS]


def _transcript_tail(messages: list, limit: int) -> str:
    tail = messages[-limit:] if messages else []
    lines = []
    for message in tail:
        role = message.get("role", "?")
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            lines.append(f"{role}: {content.strip()}")
    return "\n".join(lines)


def _named_paths(text: str) -> set[str]:
    if not text:
        return set()
    return {m.group(0) for m in _NAMED_PATH_RE.finditer(text)}


def _decision_line(hit: dict) -> str:
    node_id = hit.get("id")
    kind = hit.get("kind")
    title = (hit.get("value") or "").strip()
    text = hit.get("text") or ""
    body = text.split(": ", 1)[1].strip() if ": " in text else ""
    line = f'- [{node_id}] {kind} titled "{title}"'
    return f"{line} -- {body}" if body else line


def _new_stats() -> dict:
    return {
        "ran": False,
        "reason": "not-run",
        "processed": 0,
        "added": 0,
        "updated": 0,
        "deleted": 0,
        "noop": 0,
        "decisions": 0,
        "pivots": 0,
        "skipped_low_confidence": 0,
    }


def apply_ops(ctx, ops, *, project_root, existing_atoms=None, stats=None) -> dict:
    if stats is None:
        stats = _new_stats()
    existing_atoms = existing_atoms or []
    for op in ops:
        if not isinstance(op, dict):
            continue
        action = str(op.get("op", "")).strip().upper()
        if action in ("ADD", "UPDATE"):
            _apply_atom_op(
                ctx, op, action, project_root=project_root, existing_atoms=existing_atoms, stats=stats
            )
        elif action == "DELETE":
            _apply_delete_op(ctx, op, stats)
        elif action == "DECISION":
            _apply_decision_op(ctx, op, stats)
        elif action == "PIVOT":
            _apply_pivot_op(ctx, op, stats)
        else:
            stats["noop"] += 1
    return stats


def consolidate(ctx: "MemoryContext", client, session) -> dict:
    stats = _new_stats()
    try:
        project_root = str(getattr(session, "project_root", "") or os.getcwd())
        turn_report = getattr(session, "turn_report", None) or {}
        files_changed = turn_report.get("files_changed") or []
        messages = getattr(session, "_messages", None) or []

        changed_paths = sorted(
            {e.get("path") for e in files_changed if isinstance(e, dict) and e.get("path")}
        )
        diff_blocks = []
        for path in changed_paths:
            diff = _file_diff(path)
            diff_blocks.append(
                f"--- diff: {path} ---\n{diff}" if diff else f"--- touched (no diff available): {path} ---"
            )

        transcript_tail = _transcript_tail(messages, TRANSCRIPT_TAIL_MESSAGES)
        mined_text = "\n\n".join(b for b in (*diff_blocks, transcript_tail) if b)
        if not mined_text.strip():
            stats["reason"] = "nothing-to-mine"
            return stats

        from memory.atomic import recall_facts
        from memory import graph

        try:
            existing_atoms = recall_facts(ctx, mined_text[:MAX_MINED_CHARS], TOP_K_SIMILAR)
        except Exception:
            existing_atoms = []
        existing_block = (
            "\n".join(
                f'- kind={a.get("kind")} key={a.get("key")!r}: {a.get("value")}'
                for a in existing_atoms
            )
            or "(none)"
        )

        try:
            existing_decisions = [
                hit
                for hit in graph.recall_graph(ctx, mined_text[:MAX_MINED_CHARS], GRAPH_CANDIDATES)
                if hit.get("kind") != "rule"
            ]
        except Exception:
            existing_decisions = []
        decisions_block = "\n".join(_decision_line(d) for d in existing_decisions) or "(none)"

        named = sorted(_named_paths(mined_text))
        user_msg = (
            f"Files changed this task: {', '.join(changed_paths) or '(none -- read-only turn)'}\n\n"
            f"Diff + transcript tail for this task:\n{mined_text[:MAX_MINED_CHARS]}\n\n"
            f"Existing knowledge atoms most similar to this task:\n{existing_block}\n\n"
            f"Existing decisions/specs most similar to this task:\n{decisions_block}\n\n"
            f"File paths visible above (candidates for anchor_path): {', '.join(named) or '(none)'}"
        )
        llm_messages = [
            {"role": "system", "content": _CONSOLIDATION_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        from memory.episodic import _safe_json_array

        try:
            resp = client.chat(llm_messages, tools=None)
            raw = resp.text
        except Exception as exc:
            stats["reason"] = f"llm-error: {exc}"
            return stats

        stats["ran"] = True
        stats["processed"] = 1
        ops = _safe_json_array(raw)
        apply_ops(ctx, ops, project_root=project_root, existing_atoms=existing_atoms, stats=stats)

        stats["reason"] = "ok"
        return stats
    except Exception as exc:
        stats["reason"] = f"error: {exc}"
        _log(f"error: {exc}")
        return stats


class _SessionSnapshot:
    __slots__ = ("turn_report", "_messages", "project_root")

    def __init__(self, turn_report: dict, messages: list, project_root: str) -> None:
        self.turn_report = turn_report
        self._messages = messages
        self.project_root = project_root


_store_cache: dict[str, tuple] = {}

_queue: "queue.Queue" = queue.Queue()
_worker: threading.Thread | None = None
_worker_lock = threading.Lock()
_last_run: dict | None = None
_last_run_lock = threading.Lock()


def _worker_context(project_root: str) -> "MemoryContext":
    cached = _store_cache.get(project_root)
    if cached is not None:
        store, embedder = cached
    else:
        from memory.embedding import shared_embedder
        from memory.store import open_store

        store = open_store(project_root)
        embedder = shared_embedder()
        _store_cache[project_root] = (store, embedder)

    from memory.recall import MemoryContext

    return MemoryContext(store=store, embedder=embedder, project_root=project_root)


def _ensure_worker() -> None:
    global _worker
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_drain, name="consolidation-writer", daemon=True)
            _worker.start()


def _drain() -> None:
    global _last_run
    while True:
        item = _queue.get()
        try:
            project_root, snapshot, client = item
            ctx = _worker_context(project_root)
            result = consolidate(ctx, client, snapshot)
            with _last_run_lock:
                _last_run = result
        except Exception as exc:
            with _last_run_lock:
                _last_run = {"ran": False, "reason": f"worker-error: {exc}"}
        finally:
            _queue.task_done()


def enqueue(project_root: str, turn_report: dict, messages_tail: list, client) -> None:
    _ensure_worker()
    snapshot = _SessionSnapshot(turn_report, messages_tail, project_root)
    _queue.put((project_root, snapshot, client))


def drain_and_join(timeout: float | None = None) -> None:
    try:
        _queue.join()
    except Exception:
        pass


def pop_last_run() -> dict | None:
    global _last_run
    with _last_run_lock:
        result = _last_run
        _last_run = None
        return result
