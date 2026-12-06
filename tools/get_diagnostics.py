from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from diagnostics import STORE, is_deprecated
from lsp.manager import uri_to_path
from tools.base import Tool
from tools.result import ToolResult


class GetDiagnostics(Tool):
    name = 'get_diagnostics'
    description = (
        'Report current language-server diagnostics for the project or a single file. '
        'When path is given, restrict to diagnostics whose path ends with that string.'
    )
    parallel_safe = True
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'path': {
                'type': 'string',
                'description': 'Optional file path suffix to filter diagnostics (e.g. "main.py"). '
                               'When absent, report all diagnostics.',
            },
        },
    }

    def run(self, **kwargs: Any) -> ToolResult:
        import main as main_module  # pylint: disable=import-outside-toplevel

        if main_module.MANAGER is None:
            return ToolResult.err(
                'no language servers are running',
                code='lsp-unavailable',
            )

        manager = main_module.MANAGER
        file_filter = kwargs.get('path')

        if isinstance(file_filter, str) and file_filter:
            suffix = Path(file_filter).suffix
            if suffix:
                language = manager.language_for_path(file_filter)
                if language is None or language not in manager._config_servers:
                    return ToolResult.err(
                        f'no language server is configured for {suffix!r} files, '
                        f'so diagnostics for {file_filter!r} are unavailable',
                        code='lsp-unavailable',
                    )

        health_lines: list[str] = []
        for language, client in sorted(manager.snapshot_clients(),
                                       key=lambda pair: pair[0]):
            status = getattr(client, 'server_status', None)
            if not isinstance(status, dict):
                continue
            health = status.get('health')
            if health in (None, 'ok'):
                continue
            health_lines.append(
                f'{language} language server {health}: {status.get("message", "")}'
            )

        pairs = STORE.full(file_filter=file_filter)

        if not pairs:
            if file_filter:
                return ToolResult.ok(
                    '\n'.join(health_lines + [f'no diagnostics for {file_filter!r}'])
                )
            return ToolResult.ok('\n'.join(health_lines + ['no diagnostics']))

        root = Path(manager._root_path)
        severity_map = {1: 'error', 2: 'warning', 3: 'info', 4: 'hint'}

        lines: list[str] = []
        for uri, diagnostic in pairs:
            try:
                path = uri_to_path(uri)
            except Exception:
                path = uri
            try:
                rel = os.path.relpath(path, root)
            except ValueError:  # pragma: no cover -- Windows edge case
                rel = path

            rng = diagnostic.get('range', {})
            start = rng.get('start', {})
            line = start.get('line', 0) or 0
            col = start.get('character', 0) or 0
            severity_code = diagnostic.get('severity') or 1
            severity_word = severity_map.get(severity_code, 'error')
            message = diagnostic.get('message', '')
            marker = ' [deprecated]' if is_deprecated(diagnostic) else ''

            lines.append(f'{rel}:{line + 1}:{col + 1} {severity_word}{marker} {message}')

        n = len(lines)
        lines.append(f'-- {n} diagnostics')

        return ToolResult.ok('\n'.join(health_lines + lines), count=n)
