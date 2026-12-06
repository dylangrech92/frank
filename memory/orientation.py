from __future__ import annotations

import os
import re
import sys
import time

SKELETON_TOKEN_BUDGET = 1000
RECALL_CANDIDATES = 12
RECALL_KEEP = 8
GRAPH_LIMIT = 5
COLD_ATOM_FLOOR = 2

_PATH_OR_SYMBOL_RE = re.compile(r"[\w./-]+\.[A-Za-z]{1,10}(?::\d+)?|\b\w+(?:::|\.)\w+\b")

_EXPLORED_AREAS: set[tuple[str, str]] = set()


def _log(msg: str) -> None:
    print(f"orientation: {msg}", file=sys.stderr, flush=True)


def _current_task_text(session) -> str:
    messages = getattr(session, "_messages", None) or []
    for message in reversed(messages):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return message["content"]
    return ""


def _named_paths_and_symbols(text: str) -> set[str]:
    if not text:
        return set()
    return {m.group(0) for m in _PATH_OR_SYMBOL_RE.finditer(text)}


def _augmented_query(task_text: str, named: set[str]) -> str:
    if not named:
        return task_text
    return task_text + " " + " ".join(sorted(named))


def _rerank_and_trim(atoms: list[dict], named: set[str], keep: int) -> list[dict]:
    def _matches_named(anchor_path: str | None) -> bool:
        if not anchor_path or not named:
            return False
        return any(n in anchor_path or anchor_path.endswith(n) for n in named)

    def _key(atom: dict) -> tuple[int, float]:
        boosted = _matches_named(atom.get("anchor_path"))
        return (0 if boosted else 1, -float(atom.get("score", 0.0)))

    return sorted(atoms, key=_key)[:keep]


def _render_atoms(atoms: list[dict]) -> str:
    if not atoms:
        return ""
    lines = ["## Recalled knowledge (anchored)"]
    for atom in atoms:
        text = (atom.get("text") or atom.get("value") or "").strip()
        if text:
            lines.append(f"- {text}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _render_graph_hits(hits: list[dict]) -> str:
    if not hits:
        return ""
    lines = ["## Decisions & specs"]
    for hit in hits:
        text = (hit.get("text") or "").strip()
        if text:
            lines.append(f"- {text}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _maybe_explore(session, cold_signal: bool, skeleton: str) -> None:
    if not cold_signal:
        return
    try:
        project_root = getattr(session, "project_root", None)
        root_str = str(project_root) if project_root else os.getcwd()
        task_text = _current_task_text(session)

        area_key = (root_str, task_text.strip().lower()[:200])
        if area_key in _EXPLORED_AREAS:
            _log("explore skipped: area already attempted this process")
            return
        _EXPLORED_AREAS.add(area_key)

        _log("cold area -- spawning bounded gap-fill explorer")
        from memory import explorer

        t0 = time.perf_counter()
        brief_text, fallback_anchor = explorer.explore(root_str, task_text, skeleton)
        elapsed = time.perf_counter() - t0

        if not brief_text:
            _log(f"explore produced nothing usable after {elapsed:.1f}s -- proceeding without gap-fill")
            return

        from memory.recall import get_memory

        ctx = get_memory(root_str)
        written = explorer.persist_brief(ctx, root_str, brief_text, fallback_anchor)

        existing = getattr(session, "_orientation_block", "") or ""
        addition = "## Explorer brief (new -- cold area)\n" + brief_text
        session._orientation_block = (existing + "\n\n" + addition) if existing else addition

        _log(f"explore done in {elapsed:.1f}s: wrote {len(written)} atom(s), injected into current turn")
    except Exception as exc:
        _log(f"explore-error: {exc}")


def orientation_maybe_seed(session) -> None:
    try:
        task_text = _current_task_text(session)
        project_root = getattr(session, "project_root", None)
        root_str = str(project_root) if project_root else os.getcwd()

        from memory.skeleton import build_skeleton

        skeleton = build_skeleton(root_str, task_text, token_budget=SKELETON_TOKEN_BUDGET)

        named = _named_paths_and_symbols(task_text)
        query = _augmented_query(task_text, named)

        atoms: list[dict] = []
        graph_hits: list[dict] = []
        if query.strip():
            try:
                from memory.recall import get_memory
                from memory.atomic import recall_facts
                from memory import graph

                ctx = get_memory(root_str)

                try:
                    candidates = recall_facts(ctx, query, RECALL_CANDIDATES)
                except Exception:
                    candidates = []
                atoms = _rerank_and_trim(candidates, named, RECALL_KEEP)

                try:
                    rules_text = graph.render_active_rules(ctx) or ""
                except Exception:
                    rules_text = ""

                try:
                    raw_hits = graph.recall_graph(ctx, query, GRAPH_LIMIT)
                except Exception:
                    raw_hits = []

                def _already_a_rule(text: str) -> bool:
                    head = (text or "").strip()
                    return bool(head) and head in rules_text

                graph_hits = [
                    hit
                    for hit in raw_hits
                    if hit.get("kind") != "rule" and not _already_a_rule(hit.get("text", ""))
                ][:GRAPH_LIMIT]
            except Exception as exc:
                _log(f"recall skipped: {exc}")

        blocks = [b for b in (skeleton, _render_atoms(atoms), _render_graph_hits(graph_hits)) if b]
        session._orientation_block = "\n\n".join(blocks)

        fresh_count = sum(1 for atom in atoms if not atom.get("stale"))
        cold_signal = fresh_count < COLD_ATOM_FLOOR
        _maybe_explore(session, cold_signal, skeleton)

        _log(
            f"seeded: skeleton={len(skeleton)} chars, atoms={len(atoms)}, "
            f"decisions={len(graph_hits)}, cold={cold_signal}"
        )
    except Exception as exc:
        try:
            session._orientation_block = ""
        except Exception:
            pass
        _log(f"error: {exc}")
