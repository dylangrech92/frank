from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.base import Tool
from tools.result import ToolResult
from tools._edit import freshness_gate
from tools._read_registry import forget
from tools._sandbox import emit_mutation, resolve_in_root


class DeleteFile(Tool):
    """Deletes a file or an empty directory inside the project."""

    name = 'delete_file'
    description = (
        'Deletes a file or an empty directory inside the project.'
    )
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'path': {
                'type': 'string',
                'description': 'The file or empty directory to delete: relative to the project root, or an absolute path inside it.',
            },
        },
        'required': ['path'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        path_arg = kwargs.get('path')
        raw_path = path_arg if isinstance(path_arg, str) else ''
        root = Path.cwd().resolve()

        try:
            resolved = resolve_in_root(root, raw_path)
        except ValueError as exc:
            return ToolResult.err(str(exc), code='path-escapes-root')

        if resolved == root:
            return ToolResult.err(
                'Cannot delete the project root.',
                code='cannot-delete-root',
            )

        if not resolved.exists():
            return ToolResult.err(
                f'{resolved} does not exist.',
                code='not-found',
            )

        if resolved.is_dir():
            if any(resolved.iterdir()):
                return ToolResult.err(
                    f'{resolved} is a non-empty directory.',
                    code='directory-not-empty',
                    hint="Only empty directories can be removed.",
                )

        if resolved.exists() and not resolved.is_file() and not resolved.is_dir():
            return ToolResult.err(
                f'{resolved} is neither a regular file nor a directory and cannot be deleted.',
                code='unsupported-file-type',
            )

        if resolved.is_file():
            stale_error = freshness_gate(resolved)
            if stale_error is not None:
                return stale_error

        if resolved.is_file():
            resolved.unlink()
        elif resolved.is_dir():
            resolved.rmdir()

        forget(resolved)

        emit_mutation('deleted', resolved)

        return ToolResult.ok(
            f'Deleted: {resolved}',
            path=str(resolved),
        )
