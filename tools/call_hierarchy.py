from __future__ import annotations

from pathlib import Path
from typing import Any

from lsp.manager import LSPUnavailableError, path_to_uri
from lsp.locations import display_path, format_location, symbol_kind_name
from tools.base import Tool
from tools.result import ToolResult


class CallHierarchy(Tool):
    name = 'call_hierarchy'
    parallel_safe = True
    description = (
        'Inspect the call hierarchy of a symbol at a position in a file. '
        'Requires path, line (1-based), column (1-based), and direction. '
        'Direction ``incoming`` finds callers (who calls this symbol). '
        'Direction ``outgoing`` finds callees (symbols that this one calls).'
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
            'line': {
                'type': 'integer',
                'description': '1-based line number.',
            },
            'column': {
                'type': 'integer',
                'description': '1-based column number.',
            },
            'direction': {
                'type': 'string',
                'enum': ['incoming', 'outgoing'],
                'description': (
                    'Call hierarchy direction: ``incoming`` finds callers '
                    '(who calls this symbol), ``outgoing`` finds callees '
                    '(symbols that this one calls).'
                ),
            },
        },
        'required': ['path', 'line', 'column', 'direction'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        raw_path = kwargs.get('path') if isinstance(kwargs.get('path'), str) else ''
        direction_raw = kwargs.get('direction')
        line_raw = kwargs.get('line')
        column_raw = kwargs.get('column')

        resolved = (Path.cwd() / Path(raw_path).expanduser()).resolve()

        if not resolved.exists() or not resolved.is_file():
            return ToolResult.err(
                f'{resolved} does not exist or is not a regular file.',
                code='not-a-file',
            )

        if direction_raw not in ('incoming', 'outgoing'):
            return ToolResult.err(
                f'direction must be "incoming" or "outgoing", got {direction_raw!r}.',
                code='bad-arguments',
            )
        direction: str = direction_raw  # type: ignore[assignment]

        for label, value in [('line', line_raw), ('column', column_raw)]:
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 1
            ):
                return ToolResult.err(
                    f'{label} must be a positive integer, got {value!r}.',
                    code='bad-arguments',
                )

        line: int = line_raw  # type: ignore[assignment]
        column: int = column_raw  # type: ignore[assignment]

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

        prepare_method = 'textDocument/prepareCallHierarchy'
        try:
            prepare_result = client.request(
                prepare_method,
                {
                    'textDocument': {'uri': uri},
                    'position': {'line': line - 1, 'character': column - 1},
                },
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
                f'support {prepare_method} (or the request failed: {exc})',
                code='lsp-capability',
            )

        if prepare_result is None or (isinstance(prepare_result, list) and len(prepare_result) == 0):
            return ToolResult.ok(
                f'no callable symbol at {raw_path}:{line}:{column}'
            )

        first_item = prepare_result[0]
        item_name = first_item.get('name', 'unknown')

        if direction == 'incoming':
            call_method = 'callHierarchy/incomingCalls'
            header_prefix = 'incoming calls to'
        else:
            call_method = 'callHierarchy/outgoingCalls'
            header_prefix = 'outgoing calls from'

        try:
            call_result = client.request(
                call_method,
                {'item': first_item},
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
                f'support {call_method} (or the request failed: {exc})',
                code='lsp-capability',
            )

        if call_result is None or (isinstance(call_result, list) and len(call_result) == 0):
            if direction == 'incoming':
                return ToolResult.ok(f'no incoming calls for {item_name}')
            else:
                return ToolResult.ok(f'no outgoing calls from {item_name}')

        lines = [f'{header_prefix} {item_name}:']
        for entry in call_result:
            if not isinstance(entry, dict):
                continue
            key = 'from' if direction == 'incoming' else 'to'
            item = entry.get(key)
            if not isinstance(item, dict):
                continue

            name = item.get('name', 'unknown')
            kind_int = item.get('kind', 0)
            kind_str = symbol_kind_name(kind_int)

            sel_range = item.get('selectionRange', {})
            start = sel_range.get('start', {})
            sel_line = int(start.get('line', 0)) if isinstance(start, dict) else 0
            sel_char = int(start.get('character', 0)) if isinstance(start, dict) else 0

            item_uri = item.get('uri', '')
            location_str = format_location(item_uri, sel_line, sel_char, str(MANAGER._root_path))

            lines.append(f'{name} [{kind_str}] — {location_str}')

        rel = display_path(str(resolved), str(Path.cwd()))

        return ToolResult.ok(
            '\n'.join(lines),
            path=rel,
            line=line,
            column=column,
            count=len(call_result),
            direction=direction,
        )
