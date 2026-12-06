from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from tools._edit import (
    detect_ending,
    finalize_write,
    freshness_gate,
    looks_line_numbered,
    normalize,
    read_raw,
    resolve_existing_file,
    restore,
    write_raw,
)
from tools.base import Tool
from tools.result import ToolResult

_PREVIEW_LIMIT = 60


def _quote_start(text: str) -> str:
    head = text if len(text) <= _PREVIEW_LIMIT else text[:_PREVIEW_LIMIT] + '...'
    return repr(head)


def _validate_edits(edits: Any, resolved: Path) -> ToolResult | None:
    if not isinstance(edits, list) or not edits:
        return ToolResult.err(
            f'edit_file needs edits: a non-empty list of {{"search": ..., "replace": ...}} objects for {resolved}.',
            code='bad-arguments',
            hint='Pass at least one edit; put every change to this file in the one edits list.',
        )
    for idx, edit in enumerate(edits, 1):
        if not isinstance(edit, dict):
            return ToolResult.err(
                f'Edit {idx} of {len(edits)} must be an object with "search" and "replace" string fields, got {type(edit).__name__}.',
                code='bad-arguments',
            )
        if not isinstance(edit.get('search'), str):
            return ToolResult.err(
                f'Edit {idx} of {len(edits)} is missing a string "search" field.',
                code='bad-arguments',
            )
        if not isinstance(edit.get('replace'), str):
            return ToolResult.err(
                f'Edit {idx} of {len(edits)} is missing a string "replace" field; pass "" to delete the match.',
                code='bad-arguments',
            )
    return None


class EditFile(Tool):

    name = 'edit_file'
    description = (
        'Edit a single file with a list of literal search/replace edits — put all the changes '
        'you want in ONE call. Each search is literal, whitespace-significant, and must match '
        'the file exactly once. Edits apply in order, all or nothing: if one fails, nothing is '
        'written. The result is a before/after diff with line numbers.'
    )
    alternative = 'write_file'
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'path': {
                'type': 'string',
                'description': 'The single file to edit: relative to the project root, or an absolute path inside it.',
            },
            'edits': {
                'type': 'array',
                'description': (
                    'The edits to apply to this file, in order. All changes to a file go in this one list.'
                ),
                'minItems': 1,
                'items': {
                    'type': 'object',
                    'properties': {
                        'search': {
                            'type': 'string',
                            'description': (
                                'The exact literal text to find. Whitespace-significant; must appear '
                                'exactly once in the file as it stands after the earlier edits.'
                            ),
                        },
                        'replace': {
                            'type': 'string',
                            'description': (
                                'The replacement text. Whitespace-significant. '
                                'An empty string deletes the matched text.'
                            ),
                        },
                    },
                    'required': ['search', 'replace'],
                },
            },
        },
        'required': ['path', 'edits'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        path_arg = kwargs.get('path')
        raw_path = path_arg if isinstance(path_arg, str) else ''
        edits = kwargs.get('edits')

        resolved, error = resolve_existing_file(raw_path)
        if error is not None:
            return error
        assert resolved is not None

        stale_error = freshness_gate(resolved)
        if stale_error is not None:
            return stale_error

        invalid = _validate_edits(edits, resolved)
        if invalid is not None:
            return invalid
        assert isinstance(edits, list)

        try:
            raw = read_raw(resolved)
        except UnicodeDecodeError:
            return ToolResult.err(
                f'{resolved} is not valid UTF-8 and cannot be edited.',
                code='decode-error',
                hint='Re-save the file as UTF-8 first.',
            )

        ending = detect_ending(raw)
        if ending == 'mixed':
            return ToolResult.err(
                f'{resolved} mixes \\r\\n and \\n line endings and cannot be edited without rewriting unrelated lines.',
                code='mixed-line-endings',
                hint='Normalize the file to one line ending, re-read it, then edit it.',
            )

        content = normalize(raw)

        new_content = content
        total = len(edits)
        for idx, edit in enumerate(edits, 1):
            search = normalize(edit['search'])
            replace = normalize(edit['replace'])
            count = new_content.count(search)
            if count == 0:
                hint = (
                    "Check the exact text with read_file. The search text must not include "
                    "read_file's display-only line-number prefixes (the '     1\\t' column)."
                )
                if looks_line_numbered(search):
                    hint = (
                        "Your search text includes read_file's line-number prefixes "
                        "(the '     1\\t' column) — those are display-only. Strip them so "
                        "the search matches the real file content."
                    )
                return ToolResult.err(
                    f'Edit {idx} of {total}: the search string was not found in {resolved}: {_quote_start(search)}',
                    code='not-found',
                    hint=hint,
                )
            if count > 1:
                return ToolResult.err(
                    (
                        f'Edit {idx} of {total}: found {count} occurrences of the search string in '
                        f'{resolved}; the edit was refused because the match must be unique: '
                        f'{_quote_start(search)}'
                    ),
                    code='not-unique',
                    hint='Include more surrounding context in the search string.',
                )
            new_content = new_content.replace(search, replace, 1)

        if new_content == content:
            body = f'Applied {total} edits to {resolved}; the file content is unchanged.'
        else:
            diff_text = '\n'.join(
                difflib.unified_diff(
                    content.splitlines(),
                    new_content.splitlines(),
                    fromfile=str(resolved),
                    tofile=str(resolved),
                    lineterm='',
                )
            )
            body = f'Applied {total} edits to {resolved}.\n{diff_text}'

        write_raw(resolved, restore(new_content, ending))

        finalize_write(resolved)

        return ToolResult.ok(body, occurrences=total)
