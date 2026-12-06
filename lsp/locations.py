from __future__ import annotations

import os

from lsp.manager import uri_to_path


SYMBOL_KIND_NAMES: dict[int, str] = {
    1: "file",
    2: "module",
    3: "namespace",
    4: "package",
    5: "class",
    6: "method",
    7: "property",
    8: "field",
    9: "constructor",
    10: "enum",
    11: "interface",
    12: "function",
    13: "variable",
    14: "constant",
    15: "string",
    16: "number",
    17: "boolean",
    18: "array",
    19: "object",
    20: "key",
    21: "null",
    22: "enum-member",
    23: "struct",
    24: "event",
    25: "operator",
    26: "type-parameter",
}


def symbol_kind_name(kind: int) -> str:
    return SYMBOL_KIND_NAMES.get(kind, "symbol")


def normalize_locations(result) -> list[dict]:
    if result is None:
        return []

    if isinstance(result, dict) and "uri" in result:
        try:
            range_data = result["range"]
            start = range_data["start"]
            return [{
                "uri": result["uri"],
                "line": int(start["line"]),
                "character": int(start["character"]),
            }]
        except (KeyError, TypeError, ValueError):
            return []

    if not isinstance(result, list):
        return []

    out: list[dict] = []
    for item in result:
        try:
            if not isinstance(item, dict):
                continue

            if "targetUri" in item:
                target_uri = item["targetUri"]
                tsr = item.get("targetSelectionRange")
                tr = item.get("targetRange")
                range_data = tsr if tsr is not None else tr
                if range_data is None:
                    continue
                start = range_data["start"]
                out.append({
                    "uri": target_uri,
                    "line": int(start["line"]),
                    "character": int(start["character"]),
                })
            elif "uri" in item and "range" in item:
                range_data = item["range"]
                start = range_data["start"]
                out.append({
                    "uri": item["uri"],
                    "line": int(start["line"]),
                    "character": int(start["character"]),
                })
        except (KeyError, TypeError, ValueError):
            continue

    return out


def display_path(abs_path: str, root_path: str) -> str:
    rel = os.path.relpath(abs_path, root_path)
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        return abs_path
    return rel


def format_location(uri: str, line: int, character: int, root_path: str) -> str:
    try:
        shown = display_path(uri_to_path(uri), root_path)
    except Exception:  # noqa: E722
        return f"{uri}:{line + 1}:{character + 1}"

    return f"{shown}:{line + 1}:{character + 1}"


def render_locations(result, root_path: str) -> list[str]:
    locations = normalize_locations(result)
    seen: set[str] = set()
    result_list: list[str] = []
    for loc in locations:
        rendered = format_location(loc["uri"], loc["line"], loc["character"], root_path)
        if rendered not in seen:
            seen.add(rendered)
            result_list.append(rendered)
    return result_list


def flatten_symbols(result) -> list[dict]:
    if result is None:
        return []

    out: list[dict] = []

    def _recurse(symbols: list, parent_depth: int, parent_container: str | None) -> None:
        for sym in symbols:
            try:
                if not isinstance(sym, dict):
                    continue

                name = sym.get("name", "")
                kind_int = sym.get("kind", 0)
                kind_str = symbol_kind_name(kind_int)

                if "selectionRange" in sym:
                    range_data = sym.get("selectionRange", {})
                    start = range_data.get("start")
                    line = int(start["line"]) if start else 0
                    character = int(start["character"]) if start else 0

                    out.append({
                        "name": name,
                        "kind": kind_str,
                        "line": line,
                        "character": character,
                        "uri": None,
                        "container": parent_container,
                        "depth": parent_depth,
                    })

                    children = sym.get("children")
                    if isinstance(children, list):
                        _recurse(
                            children,
                            parent_depth=parent_depth + 1,
                            parent_container=name,
                        )

                elif "location" in sym and isinstance(sym["location"], dict):
                    location = sym["location"]
                    loc_range = location.get("range")
                    loc_start = loc_range.get("start") if loc_range else None

                    uri_val: str | None = None
                    try:
                        uri_val = location["uri"]
                    except (KeyError, TypeError):
                        pass

                    line = int(loc_start["line"]) if loc_start else 0
                    character = int(loc_start["character"]) if loc_start else 0

                    out.append({
                        "name": name,
                        "kind": kind_str,
                        "line": line,
                        "character": character,
                        "uri": uri_val,
                        "container": sym.get("containerName") if isinstance(sym.get("containerName"), str) else None,
                        "depth": parent_depth,
                    })
            except (KeyError, TypeError, ValueError):
                continue

    _recurse(result, parent_depth=0, parent_container=None)
    return out


def render_symbol_line(sym: dict, root_path: str) -> str:
    prefix = "  " * sym.get("depth", 0)
    name = sym["name"]
    kind = sym["kind"]
    line = sym["line"]
    uri = sym.get("uri")
    container = sym.get("container")
    character = sym.get("character", 0)

    base = f"{prefix}{name} [{kind}]"

    suffix_parts: list[str] = []

    if container is not None and sym.get("depth", 0) == 0:
        suffix_parts.append(f" (in {container})")

    if uri is not None and isinstance(uri, str):
        formatted_loc = format_location(uri, line, character, root_path)
        suffix_parts.append(f" — {formatted_loc}")
    else:
        suffix_parts.append(f" — line {line + 1}")

    return f"{base}{''.join(suffix_parts)}"
