from __future__ import annotations

from pathlib import Path
from typing import Any

from tools._lint import LintIssue, run_lint
from tools._sandbox import resolve_in_root
from tools.base import Tool
from tools.result import ToolResult

_MAX_RENDERED_ISSUES = 150

_SEVERITY_RANK = {'error': 0, 'warning': 1, 'info': 2, 'hint': 3}


def _sort_key(issue: LintIssue) -> tuple[int, str, int, int]:
    return (_SEVERITY_RANK.get(issue.severity, 4), issue.path, issue.line, issue.col)


class Lint(Tool):
    name = 'lint'
    description = (
        'Run configured static-analysis linters over a single file or the whole '
        'project. Defaults: ruff for Python, eslint for JavaScript/TypeScript, '
        'phpstan for PHP, cargo clippy for Rust (see the `linters` config block). '
        'Clippy checks whole Cargo workspaces and reports the issues inside the '
        'requested path, compiler errors included. Returns normalized, '
        'severity-sorted issue lines capped at a fixed count. A language whose '
        'linter binary is missing (or whose output could not be parsed) is '
        'reported separately instead of failing the call.'
    )
    action = 'lint the file or project'
    oversize_hint = 'pass path to scope the lint to a single file or subdirectory'
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'path': {
                'type': 'string',
                'description': (
                    'File or directory to lint: relative to the project root, or an absolute path inside it. '
                    'Defaults to the whole project when omitted.'
                ),
            },
        },
    }

    def run(self, **kwargs: Any) -> ToolResult:
        root = Path.cwd()
        raw_path = kwargs.get('path') if isinstance(kwargs.get('path'), str) else ''

        target_paths: list[str] | None = None
        if raw_path:
            try:
                resolved = resolve_in_root(root, raw_path)
            except ValueError as exc:
                return ToolResult.err(str(exc), code='path-escapes-root')

            if not resolved.exists():
                return ToolResult.err(f'{resolved} does not exist.', code='not-found')

            target_paths = [str(resolved)]

        report = run_lint(target_paths, str(root))

        lines: list[str] = []

        sorted_issues = sorted(report.issues, key=_sort_key)
        shown = sorted_issues[:_MAX_RENDERED_ISSUES]
        for issue in shown:
            lines.append(
                f'{issue.path}:{issue.line}:{issue.col} {issue.rule} '
                f'{issue.severity} {issue.message}'
            )

        remaining = len(sorted_issues) - len(shown)
        if remaining > 0:
            lines.append(f'+{remaining} more')

        if report.unavailable:
            lines.append('unavailable:')
            for lang in sorted(report.unavailable):
                lines.append(f'  {lang}: {report.unavailable[lang]}')

        if not lines:
            return ToolResult.ok('no issues', count=0)

        return ToolResult.ok(
            '\n'.join(lines),
            count=len(report.issues),
            unavailable_count=len(report.unavailable),
        )
