from __future__ import annotations

from pathlib import Path
from typing import Any

from tools._edit import finalize_write, freshness_gate, write_raw
from tools._sandbox import emit_mutation, resolve_in_root
from tools.base import Tool
from tools.result import ToolResult


class WriteFile(Tool):
    """Writes content to a new or existing file inside the project."""

    name = 'write_file'
    alternative = 'edit_file'
    description = (
        'Writes content to a new or existing file inside the project. '
        'Creates missing parent directories. Refuses to overwrite a file that '
        'has not been freshly read; use edit_file for targeted in-place edits. '
        'Pass an empty string as ``contents`` to truncate a file to zero bytes.'
    )
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'path': {
                'type': 'string',
                'description': 'Where to write the file: relative to the project root, or an absolute path inside it.',
            },
            'contents': {
                'type': 'string',
                'description': 'Content to write to the file. Empty string truncates the file to 0 bytes.',
            },
        },
        'required': ['path', 'contents'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        path_arg = kwargs.get('path')
        raw_path = path_arg if isinstance(path_arg, str) else ''
        contents = kwargs.get('contents', '')
        try:
            resolved = resolve_in_root(Path.cwd(), raw_path)
        except ValueError as exc:
            return ToolResult.err(str(exc), code='path-escapes-root')

        if resolved.exists() and not resolved.is_file():
            return ToolResult.err(
                f'{resolved} is a directory, not a file.',
                code='not-a-file',
            )

        if resolved.exists():
            stale_error = freshness_gate(resolved)
            if stale_error is not None:
                return stale_error

            try:
                existing_size = resolved.stat().st_size
            except OSError:
                existing_size = 0
            new_size = len(contents.encode('utf-8'))
            if existing_size >= 4000 and new_size * 20 < existing_size:
                return ToolResult.err(
                    f'{resolved}: refusing to overwrite a {existing_size}-byte file '
                    f'with {new_size} bytes — this looks like a partial edit (a '
                    f'snippet), not a full rewrite, and would destroy the existing '
                    f'content. Use edit_file for a targeted edit, or delete_file '
                    f'first if you genuinely mean to replace the whole file.',
                    code='destructive-partial-overwrite',
                    hint='Use edit_file for small edits.',
                )

            write_raw(resolved, contents)
            finalize_write(resolved)
            return ToolResult.ok(
                f'File updated: {resolved}',
                path=str(resolved),
                bytes_written=len(contents.encode('utf-8')),
                overwritten=True,
            )

        resolved.parent.mkdir(parents=True, exist_ok=True)
        write_raw(resolved, contents)
        emit_mutation('created', resolved)
        return ToolResult.ok(
            f'File created: {resolved}',
            path=str(resolved),
            bytes_written=len(contents.encode('utf-8')),
            created=True,
        )
