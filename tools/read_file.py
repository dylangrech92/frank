from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

from tools import registry
from tools.base import Tool
from tools.result import ToolResult
from tools._read_registry import record_read

_MAX_CHARS = 5_000
_PUBLISH_DEADLINE = 5.0
_COUNT_TAIL = (
    " They are re-measured automatically after your edits, and you'll be told "
    'if your changes affect this count.'
)

_opened: set[str] = set()
_opened_lock = threading.Lock()


def _opened_for_lsp(key: str) -> bool:
    with _opened_lock:
        if key in _opened:
            return False
        _opened.add(key)
        return True


def _error_note(raw_path: str, resolved: Path) -> str | None:
    key = str(resolved)
    if not registry.is_loaded('edit_file') or not _opened_for_lsp(key):
        return None

    try:
        import main as main_module
        from diagnostics import STORE
        from lsp.manager import path_to_uri

        manager = main_module.MANAGER
        if manager is None:
            return None
        language = manager.language_for_path(key)
        if language is None:
            return None
        uri = path_to_uri(key)
        baseline = STORE.snapshot_counts([uri])
        manager.get_client(language)
        manager.ensure_document_open(key)
        if not STORE.wait_for_publish([uri], baseline, _PUBLISH_DEADLINE):
            return None
        errors = sum(
            1 for published, diag in STORE.full() if published == uri and diag.get('severity') == 1
        )
    except Exception as exc:
        print(f'read_file: error count for {raw_path} unavailable: {type(exc).__name__}({exc!r})', file=sys.stderr)
        return None

    if errors == 0:
        head = f'{raw_path} currently has no errors.'
    elif errors == 1:
        head = f'{raw_path} currently has 1 error.'
    else:
        head = f'{raw_path} currently has {errors} errors.'
    return head + _COUNT_TAIL


def _success(raw_path: str, resolved: Path, body: str, **meta: object) -> ToolResult:
    note = _error_note(raw_path, resolved)
    if note is not None:
        body = f'{body}\n{note}'
    return ToolResult.ok(body, **meta)


def _number_lines(lines: list[str], first_lineno: int) -> str:
    return '\n'.join(
        f'{first_lineno + offset:6d}\t{line}' for offset, line in enumerate(lines)
    )


class ReadFile(Tool):
    name = 'read_file'
    description = (
        f'Reads a file and returns its contents, with an optional line range, at most {_MAX_CHARS} characters per call. '
        'Output is cat -n style: every line is prefixed with its true 1-based file line number '
        'and a tab. The line numbers are display-only \u2014 never include them in file content you '
        'write, nor in search strings for edit_file. '
        'A relative path resolves against the project root; an absolute path can be anywhere.'
    )
    action = 'read the file'
    oversize_hint = 'use start_line/end_line for a smaller range, or find_symbol to jump to the symbol first'
    alternative = 'list_files to check the path exists'
    parallel_safe = True
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'path': {
                'type': 'string',
                'description': 'Path relative to the project root, or an absolute path anywhere.',
            },
            'start_line': {
                'type': 'integer',
                'description': '1-based first line to include (inclusive).',
            },
            'end_line': {
                'type': 'integer',
                'description': '1-based last line to include (inclusive).',
            },
        },
        'required': ['path'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        path_arg = kwargs.get('path')
        raw_path = path_arg if isinstance(path_arg, str) else ''
        start_line: int | None = kwargs.get('start_line')
        end_line: int | None = kwargs.get('end_line')

        resolved = (Path.cwd() / Path(raw_path).expanduser()).resolve()

        if not resolved.exists() or not resolved.is_file():
            return ToolResult.err(
                f'{resolved} does not exist or is not a regular file.',
                code='not-a-file',
            )

        content = resolved.read_text(encoding='utf-8', errors='replace')

        if start_line is None and end_line is None:
            if len(content) > _MAX_CHARS:
                lines_count = len(content.splitlines())
                return ToolResult.err(
                    f'{raw_path} is too large ({len(content)} characters, {lines_count} '
                    f'lines; read_file returns at most {_MAX_CHARS} characters). Use find_symbol to jump to the relevant symbol, then '
                    'read_file with start_line and end_line for just that range.',
                    code='file-too-large',
                    hint='Use find_symbol to locate the symbol, then read_file with start_line/end_line for its range.',
                )

            file_lines = content.splitlines()
            lines_count = len(file_lines)
            record_read(resolved)
            return _success(
                raw_path, resolved, _number_lines(file_lines, 1), total_lines=lines_count
            )

        if start_line is not None and end_line is not None:
            if (
                not isinstance(start_line, int)
                or not isinstance(end_line, int)
                or isinstance(start_line, bool)
                or isinstance(end_line, bool)
                or start_line < 1
                or end_line < 1
                or start_line > end_line
            ):
                return ToolResult.err(
                    f'Invalid line range: start_line={start_line}, end_line={end_line}. '
                    'Both must be positive integers with start_line <= end_line.',
                    code='bad-range',
                )

        elif start_line is not None and end_line is None:
            lines_count = len(content.splitlines())
            if not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1:
                return ToolResult.err(
                    f'Invalid line range: start_line={start_line}. '
                    'start_line must be a positive integer.',
                    code='bad-range',
                )
            end_line = lines_count

        elif start_line is None and end_line is not None:
            max_lines = len(content.splitlines())
            if not isinstance(end_line, int) or isinstance(end_line, bool) or end_line < 1:
                return ToolResult.err(
                    f'Invalid line range: end_line={end_line}. '
                    'end_line must be a positive integer.',
                    code='bad-range',
                )
            if end_line > max_lines:
                return ToolResult.err(
                    f'Invalid line range: end_line={end_line}, file has {max_lines} lines. '
                    'end_line must not exceed the file length.',
                    code='bad-range',
                )
            start_line = 1

        assert start_line is not None and end_line is not None

        lines = content.splitlines()
        total_lines = len(lines)
        if total_lines > 0 and start_line > total_lines:
            return ToolResult.err(
                f'Invalid line range: start_line={start_line}, file has {total_lines} lines. '
                'start_line must not exceed the file length.',
                code='bad-range',
            )

        sliced = lines[(start_line - 1): end_line]  # type: ignore[index]
        returned = '\n'.join(sliced)
        if len(returned) > _MAX_CHARS:
                return ToolResult.err(
                    f'{raw_path} is too large ({len(returned)} characters for lines {start_line}-{end_line} of {total_lines}; '
                    f'read_file returns at most {_MAX_CHARS} characters). '
                    'Use find_symbol to jump to the relevant symbol and request a narrower range.',
                    code='file-too-large',
                    hint='Use find_symbol to locate the symbol, then read_file with a narrower start_line/end_line range.',
                )
        record_read(resolved)
        return _success(
            raw_path,
            resolved,
            _number_lines(sliced, start_line),
            total_lines=total_lines,
            returned_lines=len(sliced),
        )
