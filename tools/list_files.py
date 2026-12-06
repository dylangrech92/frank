import fnmatch
from pathlib import Path
from typing import Any

from tools.base import Tool
from tools.result import ToolResult


_LISTED_PATHS = ('.git', '.coding_agent', '__pycache__')


def _load_gitignore_patterns(root: Path) -> list[str]:
    gitignore = root / '.gitignore'
    if not gitignore.is_file():
        return []

    patterns: list[str] = []
    for line in gitignore.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        patterns.append(stripped)
    return patterns


def _should_skip(name: str, is_dir: bool, patterns: list[str]) -> bool:
    if name in _LISTED_PATHS:
        return True

    if not patterns:
        return False

    for pat in patterns:
        if pat.endswith('/'):
            if is_dir and fnmatch.fnmatch(name, pat.rstrip('/')):
                return True
            continue

        if fnmatch.fnmatch(name, pat):
            return True

    return False


class ListFiles(Tool):
    """Lists the project file tree while respecting gitignore rules."""

    name = 'list_files'
    description = (
        'Lists a directory tree while respecting gitignore rules. The first line is '
        "the directory's absolute path; the indented entries below it are its contents."
    )
    action = 'list files'
    oversize_hint = 'pass a subdirectory path'
    parallel_safe = True
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'path': {
                'type': 'string',
                'description': 'The directory to list: relative to the project root, or an absolute path anywhere.',
            },
        },
        'required': [],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        raw_path: str = kwargs.get('path', '.') if isinstance(kwargs.get('path'), str) else '.'
        target_root = Path.cwd()

        target = (target_root / Path(raw_path).expanduser()).resolve()

        if not target.exists() or not target.is_dir():
            return ToolResult.err(
                f'{target} does not exist or is not a directory.',
                code='not-a-directory',
            )

        patterns = _load_gitignore_patterns(target_root)
        lines: list[str] = [f'{target}/']
        entries = 0

        def _recurse(dir_path: Path, depth: int) -> None:
            nonlocal entries
            indent = '  ' * depth
            for entry in sorted(dir_path.iterdir(), key=lambda e: (not e.is_dir(), e.name)):
                name = entry.name
                if _should_skip(name, entry.is_dir(), patterns):
                    continue
                lines.append(f'{indent}{name}/' if entry.is_dir() else f'{indent}{name}')
                entries += 1
                if entry.is_dir():
                    _recurse(entry, depth + 1)

        _recurse(target, 1)

        return ToolResult.ok('\n'.join(lines), entries=entries)
