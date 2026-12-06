from __future__ import annotations

import re
from pathlib import Path

from tools._read_registry import check_fresh, record_read
from tools._sandbox import emit_mutation, resolve_in_root
from tools.result import ToolResult

_LINE_NUMBER_PREFIX = re.compile(r'^\s*\d+\t')


def read_raw(path: str | Path) -> str:
    with open(path, encoding='utf-8', newline='') as handle:
        return handle.read()


def detect_ending(text: str) -> str:
    crlf = text.count('\r\n')
    lf_only = text.count('\n') - crlf
    cr_only = text.count('\r') - crlf
    if (crlf and (lf_only or cr_only)) or cr_only:
        return 'mixed'
    if crlf:
        return 'crlf'
    if lf_only:
        return 'lf'
    return 'none'


def normalize(text: str) -> str:
    return text.replace('\r\n', '\n')


def restore(text: str, ending: str) -> str:
    if ending == 'crlf':
        return text.replace('\n', '\r\n')
    return text


def write_raw(path: str | Path, text: str) -> None:
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        handle.write(text)


def resolve_existing_file(raw_path: str) -> tuple[Path | None, ToolResult | None]:
    try:
        resolved = resolve_in_root(Path.cwd(), raw_path)
    except ValueError as exc:
        return None, ToolResult.err(str(exc), code='path-escapes-root')

    if not resolved.exists():
        return None, ToolResult.err(
            f'{raw_path} does not exist.',
            code='not-found',
            hint="Use write_file to create a new file.",
        )

    if not resolved.is_file():
        return None, ToolResult.err(
            f'{raw_path} is not a regular file.',
            code='not-a-file',
        )

    return resolved, None


def freshness_gate(resolved: Path, raw_path: str) -> ToolResult | None:
    freshness = check_fresh(resolved)
    if freshness == 'stale':
        return ToolResult.err(
            f'{raw_path} changed on disk after you last read it — by your own last edit or another process.',
            code='file-changed-on-disk',
            hint='Re-read the file with read_file, then re-apply your edit against the current content.',
        )
    if freshness == 'unread':
        return ToolResult.err(
            f'{raw_path} has not been read yet in this session.',
            code='not-read-yet',
            hint='Read the file with read_file before editing it.',
        )
    return None


def finalize_write(resolved: Path) -> None:
    record_read(resolved)
    emit_mutation('changed', resolved)


def looks_line_numbered(text: str) -> bool:
    non_empty = [line for line in text.split('\n') if line != '']
    if not non_empty:
        return False
    return all(_LINE_NUMBER_PREFIX.match(line) for line in non_empty)
