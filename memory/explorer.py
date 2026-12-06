from __future__ import annotations

import json
import math
import os
import re
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from memory.recall import MemoryContext

MAX_ITERATIONS = 5

CONFIDENCE_FLOOR = 0.45

_DEFAULT_ITEM_CONFIDENCE = 0.5

_READ_ONLY_TOOLS = ("list_files", "read_file", "grep")

_BRIEF_SECTIONS = ("WHERE", "VOCABULARY", "CONCEPTS", "FLOWS", "WHY")

_SYSTEM_PROMPT = f"""You are a codebase explorer building a one-time orientation brief for a coding agent that is about to work on this project. You are memory-less -- this is your only pass, budgeted at {MAX_ITERATIONS} tool-calling rounds, then you MUST stop calling tools and answer with your final brief.

You are given a task area of interest and a derived project-skeleton map (file tree + ranked symbols) as your starting point -- use it instead of re-listing the whole tree. Use list_files/grep/read_file to confirm and deepen your understanding of THAT task area specifically, not the whole repo.

When ready (or when your budget is nearly spent), respond with ONLY the brief, no other prose, in EXACTLY this section format (omit a section only if you truly found nothing for it):

## WHERE
- <what lives here, one line> (see <relative/path/to/file>) [confidence: <0.0-1.0>]

## VOCABULARY
- <term>: <one-line definition> (see <relative/path/to/file>) [confidence: <0.0-1.0>]

## CONCEPTS
- <concept>: <one-line explanation> (see <relative/path/to/file>) [confidence: <0.0-1.0>]

## FLOWS
- <flow/pipeline name>: <one-line sequence of what happens> (see <relative/path/to/file>) [confidence: <0.0-1.0>]

## WHY
- <design insight>: <one-line rationale> (see <relative/path/to/file>) [confidence: <0.0-1.0>]

Rules: every bullet is ONE durable, reusable fact -- never narration of what you just did (never "I read file X"). Every bullet MUST end with `(see <path>) [confidence: <0.0-1.0>]` -- <path> names the single most representative file for that fact, as a path relative to the project root; <0.0-1.0> is YOUR OWN rating of how durable, correct, and reusable this fact is for a future task (1.0 = a core fact you verified directly by reading the file; 0.5 = plausible but unconfirmed). Be conservative -- narration, guesses, and filler score LOW and are discarded, never stored. Prefer a few high-value bullets over many trivial ones."""


def _log(msg: str) -> None:
    print(f"explorer: {msg}", file=sys.stderr, flush=True)


def _default_client():
    from config import load as config_load
    from llm import LLMClient

    config_path = os.environ.get("CODING_AGENT_CONFIG", "config.json")
    cfg = config_load(config_path)
    return LLMClient(cfg.llm)


def _tool_schemas() -> list[dict[str, Any]]:
    from tools.registry import discover, get_tool

    discover()
    schemas: list[dict[str, Any]] = []
    for name in _READ_ONLY_TOOLS:
        tool = get_tool(name)
        if tool is None:
            continue
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
        )
    return schemas


def _assistant_entry(text: str, tool_calls: list) -> dict[str, Any]:
    entry: dict[str, Any] = {"role": "assistant", "content": text or ""}
    if tool_calls:
        entry["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in tool_calls
        ]
    return entry


def _dispatch_call(call, last_read: dict[str, str]) -> str:
    from turn.rendering import render_tool_result
    from tools.registry import dispatch

    if call.name not in _READ_ONLY_TOOLS:
        return (
            f"[{call.name}(error code=not-allowed)]\n"
            f"only read-only exploration tools are available: {', '.join(_READ_ONLY_TOOLS)}"
        )
    try:
        result = dispatch(call.name, call.arguments)
    except Exception as exc:
        return f"[{call.name}(error code=explorer-crash)]\n{exc}"

    if call.name == "read_file" and result.status == "success":
        path = call.arguments.get("path")
        if isinstance(path, str) and path.strip():
            last_read["path"] = path.strip()

    return render_tool_result(call.name, result)


def explore(
    project_root: str, task_text: str, skeleton: str, max_iterations: int = MAX_ITERATIONS
) -> tuple[str | None, str | None]:
    try:
        client = _default_client()
    except Exception as exc:
        _log(f"no LLM client available: {exc}")
        return None, None

    tool_schemas = _tool_schemas()
    if not tool_schemas:
        _log("no read-only tools registered; aborting")
        return None, None

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Task area of interest: {task_text!r}\n\n"
                f"Starting map (derived project skeleton):\n{skeleton}\n\n"
                "Explore this task area and produce the structured brief."
            ),
        },
    ]

    prev_cwd = os.getcwd()
    target_cwd = os.path.abspath(project_root) if project_root else prev_cwd
    chdir_needed = target_cwd != prev_cwd and os.path.isdir(target_cwd)
    last_read: dict[str, str] = {}
    final_text = ""

    if chdir_needed:
        os.chdir(target_cwd)
    try:
        for iteration in range(max_iterations):
            try:
                response = client.chat(messages, tool_schemas)
            except Exception as exc:
                _log(f"llm-error at round {iteration + 1}/{max_iterations}: {exc}")
                break

            if not response.tool_calls:
                final_text = response.text or ""
                break

            _log(f"round {iteration + 1}/{max_iterations}: {len(response.tool_calls)} tool call(s)")
            messages.append(_assistant_entry(response.text, response.tool_calls))
            for call in response.tool_calls:
                rendered = _dispatch_call(call, last_read)
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": rendered}
                )
        else:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Budget exhausted -- do not call any more tools. Write the "
                        "structured brief now with whatever you have already "
                        "learned, in the exact section format from your instructions."
                    ),
                }
            )
            try:
                response = client.chat(messages, tools=None)
                final_text = response.text or ""
            except Exception as exc:
                _log(f"wrap-up llm-error: {exc}")
    finally:
        if chdir_needed:
            os.chdir(prev_cwd)

    final_text = final_text.strip()
    if not final_text:
        _log("produced no usable brief")
        return None, last_read.get("path")
    _log(f"finished: {len(final_text)} chars, last_read={last_read.get('path')!r}")
    return final_text, last_read.get("path")


_SECTION_RE = re.compile(r"^#{1,3}\s*(" + "|".join(_BRIEF_SECTIONS) + r")\b", re.IGNORECASE)
_BULLET_RE = re.compile(r"^[-*]\s+(.*)$")
_ANCHOR_RE = re.compile(r"\(\s*see\s+([^)]+?)\s*\)\s*$", re.IGNORECASE)
_CONFIDENCE_RE = re.compile(r"[\(\[]\s*confidence\s*:\s*([^)\]]*?)\s*[\)\]]\s*$", re.IGNORECASE)
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def parse_brief(brief_text: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    section: str | None = None
    for raw_line in (brief_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        sec_match = _SECTION_RE.match(line)
        if sec_match:
            section = sec_match.group(1).upper()
            continue
        bullet_match = _BULLET_RE.match(line)
        if not bullet_match or section is None:
            continue
        body = bullet_match.group(1).strip()

        confidence = _DEFAULT_ITEM_CONFIDENCE
        conf_match = _CONFIDENCE_RE.search(body)
        if conf_match:
            try:
                parsed_confidence = float(conf_match.group(1))
                if not math.isfinite(parsed_confidence):
                    raise ValueError("non-finite confidence")
                confidence = max(0.0, min(1.0, parsed_confidence))
            except (TypeError, ValueError):
                confidence = _DEFAULT_ITEM_CONFIDENCE
            body = body[: conf_match.start()].strip()

        anchor_match = _ANCHOR_RE.search(body)
        anchor_path = anchor_match.group(1).strip() if anchor_match else None
        if anchor_match:
            body = body[: anchor_match.start()].strip()
        if not body:
            continue
        label = body.split(":", 1)[0].strip() if ":" in body else body[:60].strip()
        items.append(
            {
                "section": section,
                "label": label,
                "text": body,
                "anchor_path": anchor_path,
                "confidence": confidence,
            }
        )
    return items


def _slug(section: str, label: str) -> str:
    raw = f"explorer-{section.lower()}-{label.lower()}"
    slug = _SLUG_RE.sub("-", raw).strip("-")
    return (slug or "explorer-item")[:60]


def _resolve_anchor(project_root: str, raw_path: str | None) -> str | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    path = raw_path.strip()
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(project_root, path))


def persist_brief(
    ctx: "MemoryContext",
    project_root: str,
    brief_text: str,
    fallback_anchor: str | None = None,
) -> list[int]:
    from memory import anchor as _anchor
    from memory.atomic import remember

    written: list[int] = []
    skipped_low_confidence = 0
    for item in parse_brief(brief_text):
        item_confidence = item["confidence"]
        if item_confidence < CONFIDENCE_FLOOR:
            skipped_low_confidence += 1
            continue
        raw_path = item.get("anchor_path") or fallback_anchor
        anchor_path = _resolve_anchor(project_root, raw_path)
        anchor_hash, learned_commit = _anchor.anchor_for(anchor_path)
        key = _slug(item["section"], item["label"])
        try:
            fact_id = remember(
                ctx,
                "project",
                key,
                item["text"],
                anchor_path=anchor_path,
                anchor_hash=anchor_hash,
                learned_commit=learned_commit,
                confidence=item_confidence,
                source="explorer",
            )
            written.append(fact_id)
        except Exception as exc:
            _log(f"write-error key={key!r}: {exc}")
    _log(f"persisted {len(written)} atom(s), skipped {skipped_low_confidence} low-confidence bullet(s)")
    return written
