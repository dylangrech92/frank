from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from tools.base import Tool
from tools.result import ToolResult
from tools._sandbox import resolve_in_root
from tools._rg import IGNORE_GLOB, locate_rg, strip_dot_prefix


class Grep(Tool):
    name = 'grep'
    description = (
        'Search file contents with ripgrep. pattern is a regex (Rust syntax), so '
        'alternation finds several terms in one call. Returns path:line:text per '
        'matching line, respecting .gitignore.'
    )
    action = 'search'
    oversize_hint = 'narrow the pattern, or pass path or glob to limit the scope'
    alternative = 'find_symbol (symbol names, or action="references" for usages)'
    parallel_safe = True
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'pattern': {
                'type': 'string',
                'description': 'Regular expression to search for.',
            },
            'path': {
                'type': 'string',
                'description': 'File or directory to search, relative to the project root. Defaults to the whole project.',
            },
            'glob': {
                'type': 'string',
                'description': 'Only search files matching this glob, e.g. "*.py" or "src/**/*.ts".',
            },
            'ignore_case': {
                'type': 'boolean',
                'default': False,
                'description': 'Match case-insensitively.',
            },
        },
        'required': ['pattern'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        pattern = kwargs.get('pattern') if isinstance(kwargs.get('pattern'), str) else ''
        raw_path: str | None = kwargs.get('path')
        glob = kwargs.get('glob')
        root = Path.cwd()

        target = '.'
        if raw_path is not None:
            try:
                resolved = resolve_in_root(root, raw_path)
            except ValueError:
                return ToolResult.err(f'{raw_path} escapes the project root.', code='path-escapes-root')
            if not resolved.exists():
                return ToolResult.err(f'{raw_path} does not exist.', code='path-not-found')
            target = str(resolved.relative_to(root))

        rg, rg_error = locate_rg()
        if rg is None:
            return rg_error  # type: ignore[return-value]

        rg_args: list[str] = [
            rg, '--line-number', '--no-heading', '--with-filename',
            '--max-columns', '500', '--max-columns-preview',
        ]
        if kwargs.get('ignore_case'):
            rg_args.append('--ignore-case')
        if isinstance(glob, str) and glob.strip():
            rg_args.extend(['--glob', glob])
        rg_args.extend([
            '--hidden', '--glob', '!.git', '--glob', IGNORE_GLOB, '-e', pattern, '--', target,
        ])

        result = subprocess.run(
            rg_args, capture_output=True, text=True, cwd=str(root), stdin=subprocess.DEVNULL,
        )

        if result.returncode == 0:
            lines = strip_dot_prefix(result.stdout.splitlines())
            return ToolResult.ok('\n'.join(lines), match_count=len(lines))
        if result.returncode == 1:
            return ToolResult.ok('No matches found.', match_count=0)
        return ToolResult.err(
            result.stderr.strip() or f'rg exited with code {result.returncode}.',
            code='search-failed',
        )
