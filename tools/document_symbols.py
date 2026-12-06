from __future__ import annotations

from pathlib import Path
from typing import Any

from lsp.manager import LSPUnavailableError, path_to_uri
from lsp.locations import display_path, flatten_symbols, render_symbol_line
from tools.base import Tool
from tools.result import ToolResult


class DocumentSymbols(Tool):
    name = 'document_symbols'
    parallel_safe = True
    description = (
        'Returns the outline (classes, functions, methods) of a file. '
        'Requires path relative to the project root, or an absolute path '
        'anywhere.'
    )
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'path': {
                'type': 'string',
                'description': (
                    'Path relative to the project root, or an absolute path '
                    'anywhere.'
                ),
            },
        },
        'required': ['path'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        raw_path = kwargs.get('path') if isinstance(kwargs.get('path'), str) else ''

        resolved = (Path.cwd() / Path(raw_path).expanduser()).resolve()

        if not resolved.exists() or not resolved.is_file():
            return ToolResult.err(
                f'{resolved} does not exist or is not a regular file.',
                code='not-a-file',
            )

        import main as main_module  # pylint: disable=import-outside-toplevel

        if main_module.MANAGER is None:
            return ToolResult.err(
                'no language servers are running',
                code='lsp-unavailable',
            )

        MANAGER = main_module.MANAGER
        language = MANAGER.language_for_path(str(resolved))
        if language is None:
            return ToolResult.err(
                f'no language server configured for this file type '
                f'({Path(raw_path).suffix})',
                code='lsp-unavailable',
                hint='Try get_diagnostics for a supported file type.',
            )

        try:
            client = MANAGER.get_client(language)
        except LSPUnavailableError as exc:
            return ToolResult.err(
                str(exc),
                code='lsp-unavailable',
            )

        uri = path_to_uri(str(resolved))
        MANAGER.ensure_document_open(str(resolved))

        METHOD = 'textDocument/documentSymbol'
        try:
            result = client.request(
                METHOD,
                {'textDocument': {'uri': uri}},
                timeout=10.0,
            )
        except TimeoutError:
            return ToolResult.err(
                'language server did not answer in time',
                code='lsp-timeout',
            )
        except Exception as exc:
            return ToolResult.err(
                f'the {language} language server does not '
                f'support {METHOD} (or the request failed: {exc})',
                code='lsp-capability',
            )

        syms = flatten_symbols(result)
        if not syms:
            return ToolResult.ok(f'no symbols in {raw_path}')

        lines = [render_symbol_line(s, str(MANAGER._root_path)) for s in syms]
        rel = display_path(str(resolved), str(Path.cwd()))

        return ToolResult.ok(
            '\n'.join(lines),
            path=rel,
            count=len(syms),
        )
