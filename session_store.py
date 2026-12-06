from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

_CREATED_AT_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _format_json(obj: Any) -> str:
    return json.dumps(obj, indent=2) + "\n"


def _parse_frontmatter(text: str) -> tuple[Dict[str, str], str]:
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text

    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break

    if end is None:
        return {}, text

    frontmatter: Dict[str, str] = {}
    for line in lines[1:end]:
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        frontmatter[key.strip()] = value.strip()

    body_text = "\n".join(lines[end + 1:])
    return frontmatter, body_text


def _load_transcript(
    path: Path,
) -> tuple[List[Dict[str, Any]], str | None, int, str | None, int, datetime]:
    text = path.read_text(encoding="utf-8")
    frontmatter, body_text = _parse_frontmatter(text)

    try:
        body = json.loads(body_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"transcript corrupt: {path}: invalid JSON ({exc})") from exc

    if isinstance(body, list):
        messages: List[Dict[str, Any]] = body
        summary: str | None = None
        summary_covers = 0
        handover: str | None = None
        handover_covers = 0
    elif isinstance(body, dict) and isinstance(body.get("messages"), list):
        messages = body["messages"]
        summary = body.get("summary")
        summary_covers = body.get("summary_covers", 0)
        handover = body.get("handover")
        handover_covers = body.get("handover_covers", 0)
    else:
        raise ValueError(
            f"transcript corrupt: {path}: body is neither a message list nor a "
            f"dict with a 'messages' list"
        )

    created_at_raw = frontmatter.get("created_at")
    if created_at_raw:
        try:
            created_at = datetime.strptime(created_at_raw, _CREATED_AT_FORMAT).replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            created_at = datetime.now(timezone.utc)
    else:
        created_at = datetime.now(timezone.utc)

    return messages, summary, summary_covers, handover, handover_covers, created_at


def list_sessions(project_root: str | Path) -> List[tuple[str, int | None]]:
    root = Path(project_root).resolve()
    session_dir = root / ".coding_agent" / "sessions"
    if not session_dir.is_dir():
        return []

    entries: List[tuple[str, float, int | None]] = []
    for p in session_dir.glob("*.json"):
        try:
            _, body_text = _parse_frontmatter(p.read_text(encoding="utf-8"))
            body = json.loads(body_text)
            if isinstance(body, list):
                count: int | None = len(body)
            elif isinstance(body, dict) and isinstance(body.get("messages"), list):
                count = len(body["messages"])
            else:
                continue
        except Exception:
            continue
        entries.append((p.stem, p.stat().st_mtime, count))

    entries.sort(key=lambda e: e[1], reverse=True)
    return [(sid, count) for sid, _mtime, count in entries]


def _write_transcript(
    path: Path,
    *,
    session_id: str,
    project_root: Path,
    model: str,
    created_at: datetime,
    messages: List[Dict[str, Any]],
    summary: str | None,
    summary_covers: int,
    handover: str | None,
    handover_covers: int,
) -> None:
    lines = [
        "---",
        f"session_id: {session_id}",
        f"cwd: {str(project_root)}",
        f"model: {model}",
        f"created_at: {created_at.strftime(_CREATED_AT_FORMAT)}",
        "---",
    ]

    body_obj: Dict[str, Any] = {"messages": messages}
    if summary:
        body_obj["summary"] = summary
        body_obj["summary_covers"] = summary_covers
    if handover:
        body_obj["handover"] = handover
        body_obj["handover_covers"] = handover_covers

    body = _format_json(body_obj)
    file_contents = "\n".join(lines) + "\n" + body

    tmp_path = path.with_suffix(
        path.suffix + f".{os.getpid()}.tmp"
    )
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(file_contents)
    os.replace(tmp_path, path)
