from __future__ import annotations


def format_stop(d: dict) -> str:
    if d.get("state") == "terminated":
        return "program terminated"
    loc = d.get("location") or {}
    lines = [f"stopped ({d.get('reason','?')}) at {loc.get('file') or '?'}:{loc.get('line')}"]
    stack = d.get("stack") or []
    if stack:
        lines.append("call stack (top first):")
        for i, fr in enumerate(stack[:8]):
            lines.append(f"  #{i} {fr.get('name','?')} at {fr.get('file') or '?'}:{fr.get('line')}")
    return "\n".join(lines)
