from __future__ import annotations

import json
import os
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from runtime.process import run_one_shot

EXTENSION_LANGUAGE: dict[str, str] = {
    '.py': 'python',
    '.js': 'javascript',
    '.jsx': 'javascript',
    '.mjs': 'javascript',
    '.cjs': 'javascript',
    '.ts': 'typescript',
    '.tsx': 'typescript',
    '.php': 'php',
    '.rs': 'rust',
}

DEFAULT_LINTERS: dict[str, dict[str, list[str]]] = {
    'python': {'command': ['ruff', 'check', '--output-format', 'json']},
    'javascript': {'command': ['eslint', '--format', 'json']},
    'typescript': {'command': ['eslint', '--format', 'json']},
    'php': {'command': ['phpstan', 'analyse', '--error-format', 'json', '--no-progress', '--level', '0']},
    'rust': {'command': ['cargo', 'clippy', '--workspace', '--all-targets', '--message-format=json']},
}

_SKIP_DIRS = frozenset({
    '.git', 'node_modules', 'venv', '.venv', '__pycache__', 'dist', 'build',
    'vendor', '.tox', '.mypy_cache', '.pytest_cache', '.ruff_cache', 'target',
})

_LINT_TIMEOUT_SECONDS = 60


@dataclass(frozen=True, slots=True)
class LintIssue:
    """A single normalized lint finding."""

    path: str
    line: int
    col: int
    rule: str
    severity: str
    message: str
    source: str


@dataclass(slots=True)
class LintReport:
    """The result of a :func:`run_lint` call."""

    issues: list[LintIssue] = field(default_factory=list)
    unavailable: dict[str, str] = field(default_factory=dict)


def _relpath(filename: str, project_root: Path) -> str:
    try:
        return os.path.relpath(filename, project_root)
    except ValueError:
        return filename


def _abspath(filename: str, project_root: Path) -> str:
    return str((project_root / filename).resolve())


def _parse_ruff(stdout: str, project_root: Path) -> list[LintIssue]:
    data = json.loads(stdout) if stdout.strip() else []
    if not isinstance(data, list):
        raise ValueError('unexpected ruff output shape (expected a JSON array)')

    issues: list[LintIssue] = []
    for item in data:
        loc = item.get('location') or {}
        issues.append(LintIssue(
            path=_abspath(str(item.get('filename', '')), project_root),
            line=int(loc.get('row') or 0),
            col=int(loc.get('column') or 0),
            rule=str(item.get('code') or ''),
            severity=str(item.get('severity') or 'error').lower(),
            message=str(item.get('message') or ''),
            source='ruff',
        ))
    return issues


def _parse_eslint(stdout: str, project_root: Path) -> list[LintIssue]:
    data = json.loads(stdout) if stdout.strip() else []
    if not isinstance(data, list):
        raise ValueError('unexpected eslint output shape (expected a JSON array)')

    severity_map = {1: 'warning', 2: 'error'}
    issues: list[LintIssue] = []
    for file_entry in data:
        path = _abspath(str(file_entry.get('filePath', '')), project_root)
        for m in file_entry.get('messages') or []:
            issues.append(LintIssue(
                path=path,
                line=int(m.get('line') or 0),
                col=int(m.get('column') or 0),
                rule=str(m.get('ruleId') or 'syntax-error'),
                severity=severity_map.get(m.get('severity'), 'error'),
                message=str(m.get('message') or ''),
                source='eslint',
            ))
    return issues


def _parse_phpstan(stdout: str, project_root: Path) -> list[LintIssue]:
    data = json.loads(stdout) if stdout.strip() else {}
    if not isinstance(data, dict):
        raise ValueError('unexpected phpstan output shape (expected a JSON object)')

    files = data.get('files') or {}
    if not isinstance(files, dict):
        raise ValueError('unexpected phpstan output shape (missing "files" object)')

    issues: list[LintIssue] = []
    for filepath, info in files.items():
        path = _abspath(str(filepath), project_root)
        for m in (info or {}).get('messages') or []:
            issues.append(LintIssue(
                path=path,
                line=int(m.get('line') or 0),
                col=0,
                rule=str(m.get('identifier') or 'phpstan'),
                severity='error',
                message=str(m.get('message') or ''),
                source='phpstan',
            ))
    return issues


def _parse_clippy(stdout: str, project_root: Path) -> list[LintIssue]:
    issues: list[LintIssue] = []
    for line in stdout.splitlines():
        if not line.startswith('{'):
            continue
        record = json.loads(line)
        if record.get('reason') != 'compiler-message':
            continue
        message = record.get('message') or {}
        level = message.get('level')
        span = next((s for s in message.get('spans') or [] if s.get('is_primary')), None)
        if level not in ('error', 'warning') or span is None:
            continue
        issue = LintIssue(
            path=_abspath(str(span.get('file_name', '')), project_root),
            line=int(span.get('line_start') or 0),
            col=int(span.get('column_start') or 0),
            rule=str((message.get('code') or {}).get('code') or ''),
            severity=level,
            message=str(message.get('message') or ''),
            source='clippy',
        )
        if issue not in issues:
            issues.append(issue)
    return issues


_PARSERS: dict[str, Callable[[str, Path], list[LintIssue]]] = {
    'python': _parse_ruff,
    'javascript': _parse_eslint,
    'typescript': _parse_eslint,
    'php': _parse_phpstan,
    'rust': _parse_clippy,
}


def _load_linters_config(project_root: Path) -> dict[str, dict]:
    config_path = Path(os.environ.get('CODING_AGENT_CONFIG', 'config.json'))
    if not config_path.is_absolute():
        config_path = project_root / config_path

    configured: dict = {}
    if config_path.exists():
        try:
            with open(config_path, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
            block = data.get('linters')
            if isinstance(block, dict):
                configured = block
        except (OSError, ValueError):
            configured = {}

    merged = {lang: dict(entry) for lang, entry in DEFAULT_LINTERS.items()}
    for lang, entry in configured.items():
        if isinstance(entry, dict) and isinstance(entry.get('command'), list):
            merged[lang] = entry
    return merged


def _detect_languages_in_dir(directory: Path) -> set[str]:
    found: set[str] = set()
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith('.')]
        for fname in files:
            lang = EXTENSION_LANGUAGE.get(Path(fname).suffix.lower())
            if lang:
                found.add(lang)
        if found >= set(_PARSERS):
            break
    return found


def run_lint(paths: list[str] | None, project_root: str) -> LintReport:
    project_root_path = Path(project_root).resolve()
    linters_cfg = _load_linters_config(project_root_path)

    targets = paths if paths else [str(project_root_path)]

    lang_targets: dict[str, list[str]] = {}
    for target in targets:
        target_path = Path(target)
        if not target_path.is_absolute():
            target_path = project_root_path / target_path
        target_path = target_path.resolve()

        if target_path.is_dir():
            for lang in _detect_languages_in_dir(target_path):
                rel = _relpath(str(target_path), project_root_path)
                lang_targets.setdefault(lang, [])
                if rel not in lang_targets[lang]:
                    lang_targets[lang].append(rel)
        elif target_path.is_file():
            lang = EXTENSION_LANGUAGE.get(target_path.suffix.lower())
            if lang is None:
                continue
            rel = _relpath(str(target_path), project_root_path)
            lang_targets.setdefault(lang, [])
            if rel not in lang_targets[lang]:
                lang_targets[lang].append(rel)

    issues: list[LintIssue] = []
    unavailable: dict[str, str] = {}

    for lang, rel_targets in lang_targets.items():
        entry = linters_cfg.get(lang)
        if entry is None:
            continue

        command = entry.get('command')
        if not command:
            unavailable[lang] = 'no command configured'
            continue

        binary = command[0]
        binary_path = shutil.which(binary)
        if binary_path is None and not (os.path.isabs(binary) and os.path.exists(binary)):
            unavailable[lang] = f"'{binary}' not found on PATH"
            continue

        parser = _PARSERS.get(lang)
        if parser is None:
            unavailable[lang] = f'no result parser for language {lang!r}'
            continue

        runner = _RUNNERS.get(lang, _run_on_targets)
        lang_issues, reason = runner(command, parser, rel_targets, project_root_path)
        if reason:
            unavailable[lang] = reason
            continue
        issues.extend(lang_issues)

    return LintReport(issues=issues, unavailable=unavailable)


def _run_on_targets(
    command: list[str],
    parser: Callable[[str, Path], list[LintIssue]],
    rel_targets: list[str],
    project_root: Path,
) -> tuple[list[LintIssue], str]:
    cmd_str = ' '.join(shlex.quote(tok) for tok in list(command) + rel_targets)
    result = run_one_shot(cmd_str, str(project_root), timeout_seconds=_LINT_TIMEOUT_SECONDS)
    if result.get('timed_out'):
        return [], f"'{command[0]}' timed out after {_LINT_TIMEOUT_SECONDS}s"
    try:
        return parser(str(result.get('stdout', '')), project_root), ''
    except (ValueError, TypeError, KeyError):
        stderr_text = str(result.get('stderr', '') or '')
        first_line = next((ln for ln in stderr_text.splitlines() if ln.strip()), '')
        return [], first_line or f"'{command[0]}' exited {result.get('exit_code')} with unparseable output"


def _manifest_dirs(target: Path, project_root: Path) -> list[Path]:
    for directory in [target, *target.parents] if target.is_dir() else target.parents:
        if (directory / 'Cargo.toml').is_file():
            return [directory]
        if directory == project_root:
            break
    found: list[Path] = []
    if target.is_dir():
        for root, dirs, files in os.walk(target):
            if 'Cargo.toml' in files:
                found.append(Path(root))
                dirs[:] = []
            else:
                dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith('.')]
    return found


def _run_per_workspace(
    command: list[str],
    parser: Callable[[str, Path], list[LintIssue]],
    rel_targets: list[str],
    project_root: Path,
) -> tuple[list[LintIssue], str]:
    workspaces: dict[Path, list[Path]] = {}
    for rel in rel_targets:
        target = (project_root / rel).resolve()
        for manifest_dir in _manifest_dirs(target, project_root):
            located = run_one_shot(
                'cargo locate-project --workspace --message-format plain',
                str(manifest_dir),
                timeout_seconds=_LINT_TIMEOUT_SECONDS,
            )
            if located.get('exit_code') != 0:
                return [], next(iter(str(located.get('stderr', '')).splitlines()), 'cargo locate-project failed')
            workspace = Path(str(located.get('stdout', '')).strip()).parent
            workspaces.setdefault(workspace, []).append(target)

    issues: list[LintIssue] = []
    cmd_str = ' '.join(shlex.quote(tok) for tok in command)
    for workspace, targets in workspaces.items():
        result = run_one_shot(cmd_str, str(workspace), timeout_seconds=_LINT_TIMEOUT_SECONDS)
        if result.get('timed_out'):
            return [], f"'{command[0]}' timed out after {_LINT_TIMEOUT_SECONDS}s in {workspace}"
        try:
            found = parser(str(result.get('stdout', '')), workspace)
        except (ValueError, TypeError, KeyError):
            found = None
        if found is None or (result.get('exit_code') != 0 and not any(i.severity == 'error' for i in found)):
            stderr_lines = str(result.get('stderr', '')).splitlines()
            return [], next(
                (ln for ln in stderr_lines if ln.startswith('error')),
                f"'{command[0]}' exited {result.get('exit_code')} in {workspace} without reporting why",
            )
        for issue in found:
            location = Path(issue.path)
            if any(location == t or t in location.parents for t in targets):
                issues.append(issue)
    return issues, ''


_RUNNERS = {
    'rust': _run_per_workspace,
}
WHOLE_WORKSPACE_LANGUAGES = frozenset(_RUNNERS)
