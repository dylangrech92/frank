from __future__ import annotations

import re
import subprocess
from pathlib import Path

from runtime.cargo_build import CargoBuildError, build_executable

_HASH = re.compile(r"::h[0-9a-f]{16}\b")
_CALL = re.compile(r"^[\s+!:|]*(?P<count>\d+) (?P<name>.+?)  \(in (?P<image>[^)]*)\)(?P<rest>.*)$")
_LOCATION = re.compile(r"\]  (\S+:\d+)\s*$")
_FRAME = re.compile(r"^\s*\d+\s+(?P<image>\S+)\s+0x[0-9a-f]+ (?P<name>.+?) \+ \d+(?:\s+(?P<loc>\S+:\d+))?\s*$")
_STACK = re.compile(r"^STACK OF (\d+) INSTANCES? OF '(.+)':$")
_GROUP_SIZE = re.compile(r"^\s+\d+ \(([^)]+)\)")
_SUMMARY = re.compile(r"^Process \d+: (\d+) leaks? for (\d+) total leaked bytes")
_FOOTPRINT = re.compile(r"^Physical footprint( \(peak\))?:\s+(\S+)")


def demangle(name: str) -> str:
    return _HASH.sub("", name)


def prepare_program(root: Path, target: str, snippet: str, artifact_dir: str) -> tuple[str, Path]:
    if target:
        return build_executable(root, target, release=True)
    source = Path(artifact_dir, "snippet.rs")
    source.write_text(snippet, encoding="utf-8")
    binary = Path(artifact_dir, "snippet")
    command = [
        "rustc", "--edition", "2024", "-C", "opt-level=3", "-C", "debuginfo=line-tables-only",
        "-o", str(binary), str(source),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    except FileNotFoundError as exc:
        raise CargoBuildError("rustc not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise CargoBuildError("rustc timed out after 600s") from exc
    if result.returncode != 0:
        raise CargoBuildError(f"rustc failed: {result.stderr.strip()}")
    return str(binary), root


def has_custom_allocator(program: str) -> bool | None:
    try:
        symbols = subprocess.run(["nm", "-j", program], capture_output=True, text=True, timeout=120)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if symbols.returncode != 0:
        return None
    return "__rust_alloc" in symbols.stdout and "__rdl_alloc" not in symbols.stdout


def parse_sample(path: str) -> tuple[int, list[dict]]:
    total = 0
    nodes: list[dict] = []
    stack: list[tuple[int, dict | None]] = []
    in_graph = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("Call graph:"):
                in_graph = True
                continue
            if not in_graph:
                continue
            if not line.strip():
                break
            depth = len(line) - len(line.lstrip(" +!:|"))
            while stack and stack[-1][0] >= depth:
                stack.pop()
            match = _CALL.match(line)
            if match is None:
                count = re.match(r"^[\s+!:|]*(\d+) ", line)
                if count and not stack:
                    total += int(count.group(1))
                stack.append((depth, None))
                continue
            parent = stack[-1][1] if stack else None
            name = demangle(match["name"])
            location = _LOCATION.search(match["rest"])
            node = {
                "name": name,
                "image": match["image"],
                "count": int(match["count"]),
                "children": 0,
                "loc": location.group(1) if location else "",
                "nested": any(entry is not None and entry["name"] == name for _, entry in stack),
            }
            if parent is not None:
                parent["children"] += node["count"]
            nodes.append(node)
            stack.append((depth, node))

    functions: dict[str, dict] = {}
    for node in nodes:
        own = node["count"] - node["children"]
        entry = functions.setdefault(
            node["name"],
            {"function": node["name"], "image": node["image"], "self": 0, "total": 0, "loc": "", "best": -1},
        )
        entry["self"] += own
        if not node["nested"]:
            entry["total"] += node["count"]
        if node["loc"] and own > entry["best"]:
            entry["best"] = own
            entry["loc"] = node["loc"]
    ranked = sorted(functions.values(), key=lambda e: (e["self"], e["total"]), reverse=True)
    return total, ranked


def parse_leaks(text: str) -> dict:
    report: dict = {"leaks": None, "bytes": 0, "footprint": "", "peak": "", "groups": []}
    group: dict | None = None
    after_frames = False
    for line in text.splitlines():
        footprint = _FOOTPRINT.match(line)
        if footprint:
            report["peak" if footprint.group(1) else "footprint"] = footprint.group(2)
            continue
        summary = _SUMMARY.match(line)
        if summary:
            report["leaks"] = int(summary.group(1))
            report["bytes"] = int(summary.group(2))
            continue
        stack = _STACK.match(line)
        if stack:
            group = {"count": int(stack.group(1)), "kind": demangle(stack.group(2)), "frames": [], "size": ""}
            report["groups"].append(group)
            after_frames = False
            continue
        if group is None:
            continue
        if line.strip() == "====":
            after_frames = True
            continue
        if after_frames:
            size = _GROUP_SIZE.match(line)
            if size:
                group["size"] = size.group(1)
                group = None
            continue
        frame = _FRAME.match(line)
        if frame and frame["loc"]:
            group["frames"].insert(0, (demangle(frame["name"]), frame["loc"]))
    return report

