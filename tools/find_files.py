from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from tools.base import Tool
from tools.result import ToolResult
from tools._sandbox import resolve_in_root
from tools._rg import IGNORE_GLOB, locate_rg, strip_dot_prefix


_GLOB_METACHARS = frozenset('*?[]{}')

_MAX_RESULTS = 200


class FindFiles(Tool):
    name = 'find_files'
    description = (
        'Find files by NAME/glob pattern (gitignore-aware), returning paths '
        'relative to the project root. Use grep to search file contents, '
        'find_symbol for code symbols.'
    )
    action = 'find files'
    oversize_hint = 'narrow the pattern or pass path to limit the scope'
    alternative = 'grep (file contents) or find_symbol (code symbols)'
    parallel_safe = True
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'pattern': {
                'type': 'string',
                'description': (
                    'Filename glob to match case-insensitively, e.g. '
                    '"*scheduler*", "*.sh" or "src/**/*.ts". A pattern with no '
                    'glob metacharacters is matched as a substring.'
                ),
            },
            'path': {
                'type': 'string',
                'description': (
                    'Subdirectory relative to the project root to limit the '
                    'search to. Must be a relative path.'
                ),
            },
        },
        'required': ['pattern'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        raw_pattern = kwargs.get('pattern')
        pattern = raw_pattern if isinstance(raw_pattern, str) else ''
        if not pattern.strip():
            return ToolResult.err(
                'pattern must be a non-empty glob or substring.',
                code='empty-pattern',
            )

        raw_path: str | None = kwargs.get('path')
        root = Path.cwd()

        search_dir = root
        relative_path: str | None = None
        if raw_path is not None:
            try:
                search_dir = resolve_in_root(root, raw_path)
            except ValueError:
                return ToolResult.err(
                    f'{raw_path} escapes the project root.',
                    code='path-escapes-root',
                )

            if not search_dir.is_dir():
                return ToolResult.err(
                    f'{raw_path} is not an existing directory.',
                    code='not-a-directory',
                )

            relative_path = str(search_dir.relative_to(root))

        rg, rg_error = locate_rg()
        if rg is None:
            return rg_error  # type: ignore[return-value]

        scope = relative_path if relative_path is not None else '.'

        glob = pattern if any(c in _GLOB_METACHARS for c in pattern) else f'*{pattern}*'

        matched, err = self._rg_files(rg, root, scope, ['--iglob', glob])
        if err is not None:
            return err

        if not matched:
            return ToolResult.ok(
                f'No files match {pattern!r}.',
                match_count=0,
            )

        allowed, err = self._rg_files(rg, root, scope, [])
        if err is not None:
            return err

        paths = sorted(matched & allowed)
        total = len(paths)

        if total == 0:
            return ToolResult.ok(
                f'No files match {pattern!r}.',
                match_count=0,
            )

        truncated = total > _MAX_RESULTS
        body = '\n'.join(paths[:_MAX_RESULTS])
        if truncated:
            body += (
                f'\n\n… {total - _MAX_RESULTS} more match(es) not shown; '
                f'narrow the pattern to see the rest.'
            )

        return ToolResult.ok(
            body,
            match_count=total,
            truncated=truncated,
        )

    @staticmethod
    def _rg_files(
        rg: str, root: Path, scope: str, extra: list[str]
    ) -> tuple[set[str], ToolResult | None]:
        result = subprocess.run(
            [rg, '--files', *extra, '--glob', IGNORE_GLOB, scope],
            capture_output=True,
            text=True,
            cwd=str(root),
            stdin=subprocess.DEVNULL,
        )

        if result.returncode not in (0, 1):
            return set(), ToolResult.err(
                result.stderr.strip() or f'rg exited with code {result.returncode}.',
                code='search-failed',
            )

        return set(strip_dot_prefix(result.stdout.splitlines())), None
