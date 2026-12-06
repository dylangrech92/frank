from __future__ import annotations

from typing import Any

from lsp.locations import flatten_symbols, render_locations, render_symbol_line
from lsp.manager import LSPUnavailableError, uri_to_path
from tools.base import Tool
from tools.result import ToolResult


VALID_ACTIONS = ("search", "definition", "references", "implementations",
                 "type_definition", "hover")

_LOCATION_LSP_METHOD: dict[str, str] = {
    "definition": "textDocument/definition",
    "references": "textDocument/references",
    "implementations": "textDocument/implementation",
    "type_definition": "textDocument/typeDefinition",
}


def _check_action(action: Any) -> str | None:
    if not isinstance(action, str) or action not in VALID_ACTIONS:
        allowed = ", ".join(VALID_ACTIONS)
        return (
            f'action must be one of {allowed}; '
            f'got {action!r}.'
        )
    return None


def _sym_matches_path(sym: dict, relative_path: str) -> bool:
    uri = sym.get("uri")
    if not isinstance(uri, str):
        return False
    try:
        abs_p = uri_to_path(uri)
    except Exception:  # noqa: E722
        return False
    norm = str(abs_p).replace("\\", "/")
    target = relative_path.lstrip("/").replace("\\", "/")
    return norm == target or norm.endswith("/" + target)


def _render_hover_response(response: Any) -> str:
    if not isinstance(response, dict):
        return repr(response) if response is not None else ""
    contents = response.get("contents")
    if contents is None:
        return ""
    if isinstance(contents, str):
        return contents.strip()
    if isinstance(contents, dict):
        kind = contents.get("kind")
        if kind in ("markdown", "plaintext") and isinstance(contents.get("value"), str):
            return contents["value"].strip()
        if "code" in contents and isinstance(contents["code"], str):
            lang = contents.get("language") or "text"
            return f"```{lang}\n{contents['code']}\n```".strip()
        return repr(contents)
    if isinstance(contents, list):
        parts = [_render_hover_response(c) for c in contents]
        return "\n".join(p for p in parts if p)
    return repr(contents)


class FindSymbol(Tool):
    name = 'find_symbol'
    parallel_safe = True
    description = (
        'Fuzzy-search symbols by name across the whole workspace (like an IDE\'s '
        'ctrl+T). Queries the entire project tree via the LSP initialize handshake '
        '(rootUri/workspaceFolders) so files never opened in an editor are still '
        'covered. Use ``action`` to perform definition/references/implementations/'
        'type_definition/hover lookups on a matched symbol, or omit it for the '
        'flat workspace listing. When the language server indexes dependency '
        'sources (rust-analyzer indexes every crate under ~/.cargo/registry), '
        'search, definition, references and hover also work inside that library '
        'code, and results there are shown with absolute paths.'
    )
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'query': {
                'type': 'string',
                'description': 'Symbol name or fragment to search for.',
            },
            'action': {
                'type': 'string',
                'enum': list(VALID_ACTIONS),
                'default': 'search',
                'description': (
                    '"search" (default) returns a flat list of matches across the '
                    'whole workspace; "definition"/"references"/"implementations"/'
                    '"type_definition"/"hover" narrows to the symbol at its '
                    'location and issues the corresponding LSP request.'
                ),
            },
            'path': {
                'type': 'string',
                'description': (
                    'Optional file path relative to the project root, used only '
                    'to disambiguate when the query matches symbols in several files.'
                ),
            },
        },
        'required': ['query'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        raw_query = kwargs.get('query')
        if not isinstance(raw_query, str) or not raw_query.strip():
            return ToolResult.err(
                'query must be a non-empty string.',
                code='bad-arguments',
            )

        action = kwargs.get('action') or 'search'
        path = kwargs.get('path')

        action_err = _check_action(action)
        if action_err is not None:
            return ToolResult.err(action_err, code='bad-arguments')

        import main as main_module  # pylint: disable=import-outside-toplevel

        if main_module.MANAGER is None:
            return ToolResult.err(
                'no language servers are running',
                code='lsp-unavailable',
            )

        MANAGER = main_module.MANAGER
        clients = MANAGER.snapshot_clients()
        if not clients:
            return ToolResult.err(
                'no language servers are running',
                code='lsp-unavailable',
            )

        seen: set[int] = set()
        deduped: list[tuple[str, Any]] = []
        for lang, client in clients:
            cid = id(client)
            if cid not in seen:
                seen.add(cid)
                deduped.append((lang, client))
        deduped.sort(key=lambda pair: pair[0])

        merged: list[Any] = []
        for _, client in deduped:
            try:
                result = client.request(
                    'workspace/symbol',
                    {'query': raw_query},
                    timeout=10.0,
                )
                if isinstance(result, list):
                    merged.extend(result)
            except Exception:
                pass

        syms = flatten_symbols(merged)
        if not syms:
            if action == 'search':
                return ToolResult.ok(f'no symbols matching {raw_query!r}')
            return ToolResult.err(
                f'no symbol matching {raw_query!r} — cannot resolve a position '
                f'to ask for its {action}.',
                code='symbol-not-found',
                hint='Try find_symbol with the default action to see what exists.',
            )

        if action == 'search':
            lines = [render_symbol_line(s, str(MANAGER._root_path)) for s in syms]
            n = len(syms)
            singular = 'symbol' if n == 1 else 'symbols'
            footer = f'-- {n} {singular}'
            body = '\n'.join(lines + [footer])
            return ToolResult.ok(body, count=n)

        filtered = syms
        if path is not None:
            filtered = [
                s for s in syms
                if _sym_matches_path(s, path)
            ]

        if not filtered:
            msg = f"No symbol '{raw_query}' found"
            if path is not None:
                msg += f" in path {path!r}"
            return ToolResult.err(msg, code='symbol-not-found')
        if len(filtered) > 1:
            lines = [f"- {render_symbol_line(s, str(MANAGER._root_path))}"
                     for s in filtered]
            body = (
                f'Multiple matches for "{raw_query}":\n'
                + "\n".join(lines)
                + (
                    "\n\n"
                    "Please specify the desired file with the ``path`` parameter "
                    "to disambiguate."
                )
            )
            return ToolResult.err(body, code='ambiguous-symbol')

        sym = filtered[0]
        uri = sym.get('uri')
        line = sym.get('line', 0)
        character = sym.get('character', 0)
        base_params: dict[str, Any] = {
            'textDocument': {'uri': uri},
            'position': {'line': line, 'character': character},
        }

        if not isinstance(uri, str):
            return ToolResult.err(
                'symbol has no URI — cannot dispatch LSP request',
                code='symbol-not-found',
            )
        try:
            abs_path = uri_to_path(uri)
        except Exception:  # noqa: E722
            return ToolResult.err(
                'cannot translate URI %r to a file path' % uri,
                code='lsp-capability',
            )

        abs_str = str(abs_path)
        MANAGER.ensure_document_open(abs_str)

        try:
            language = MANAGER.language_for_path(abs_str)
            if language is None:
                msg_part = (
                    abs_str.split('.')[-1] if '.' in abs_str else 'unknown'
                )
                return ToolResult.err(
                    'no language server configured for this file type '
                    '(' + msg_part + ')',
                    code='lsp-unavailable',
                    hint='Try get_diagnostics for a supported file type.',
                )
            client = MANAGER.get_client(language)
        except LSPUnavailableError as exc:
            return ToolResult.err(str(exc), code='lsp-unavailable')

        if action == 'hover':
            try:
                hover = client.request(
                    'textDocument/hover',
                    base_params,
                    timeout=10.0,
                )
            except TimeoutError:
                return ToolResult.err(
                    'language server did not answer in time',
                    code='lsp-timeout',
                )
            except Exception as exc:
                return ToolResult.err(
                    f'the {language} language server did not '
                    f'support textDocument/hover '
                    f'(or the request failed: {exc})',
                    code='lsp-capability',
                )
            text = _render_hover_response(hover)
            return ToolResult.ok(text)

        method = _LOCATION_LSP_METHOD[action]
        params = dict(base_params)
        if action == 'references':
            params['context'] = {'includeDeclaration': True}

        try:
            result = client.request(method, params, timeout=10.0)
        except TimeoutError:
            return ToolResult.err(
                'language server did not answer in time',
                code='lsp-timeout',
            )
        except Exception as exc:
            return ToolResult.err(
                f'the {language} language server does not '
                f'support {method} (or the request failed: {exc})',
                code='lsp-capability',
            )

        if result is None:
            return ToolResult.ok(f'no {method} result for {raw_query!r}')
        if isinstance(result, list) and len(result) == 0:
            return ToolResult.ok(f'no {method} result for {raw_query!r}')

        root = str(MANAGER._root_path)
        lines = render_locations(result, root)
        if not lines:
            return ToolResult.ok(f'no {method} result for {raw_query!r}')

        return ToolResult.ok('\n'.join(lines))
