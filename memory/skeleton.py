from __future__ import annotations

import ast
import re
import sys
import threading
from pathlib import Path
from typing import Any

from tools.list_files import _load_gitignore_patterns, _should_skip

try:
    from lsp.manager import EXTENSION_LANGUAGES, path_to_uri
    from lsp.locations import flatten_symbols
except Exception:  # pragma: no cover - the lsp package should always import cleanly
    EXTENSION_LANGUAGES: dict[str, str] = {}
    path_to_uri = None
    flatten_symbols = None


CANDIDATE_WINDOW = 40
FILES_WITH_SYMBOLS = 15
SYMBOLS_PER_FILE = 8
LSP_TIMEOUT = 1.5
CHARS_PER_TOKEN_PROXY = 3.2

_KIND_PRIORITY = {
    'class': 0, 'struct': 0, 'enum': 0, 'interface': 0,
    'function': 1, 'constructor': 1,
    'method': 2,
}

_STOPWORDS = frozenset({
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'being', 'but', 'by',
    'can', 'do', 'does', 'for', 'from', 'had', 'has', 'have', 'if', 'in',
    'into', 'is', 'it', 'its', 'of', 'on', 'onto', 'or', 'our', 'over',
    'please', 'should', 'so', 'than', 'that', 'the', 'their', 'them', 'then',
    'there', 'these', 'this', 'those', 'to', 'up', 'was', 'we', 'were',
    'what', 'when', 'where', 'which', 'who', 'why', 'will', 'with', 'would',
    'you', 'your',
})


_CAMEL_BOUNDARY_1 = re.compile(r'(?<=[a-z0-9])(?=[A-Z])')
_CAMEL_BOUNDARY_2 = re.compile(r'(?<=[A-Z])(?=[A-Z][a-z])')
_NON_ALNUM = re.compile(r'[^a-zA-Z0-9]+')


def _split_identifier(text: str) -> list[str]:
    step = _CAMEL_BOUNDARY_1.sub(' ', text)
    step = _CAMEL_BOUNDARY_2.sub(' ', step)
    step = _NON_ALNUM.sub(' ', step)
    return [t.lower() for t in step.split() if t]


def _tokenize(text: str, *, min_len: int = 2) -> set[str]:
    return {t for t in _split_identifier(text) if len(t) >= min_len and t not in _STOPWORDS}


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    try:
        import tiktoken

        enc = tiktoken.get_encoding('cl100k_base')
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


_CACHE_LOCK = threading.Lock()
_TREE_CACHE: dict[str, tuple[tuple, list[str]]] = {}
_SYMBOL_CACHE: dict[str, tuple[float, list[dict], str]] = {}


def _tree_signature(root: Path, patterns: list[str]) -> tuple:
    try:
        root_mtime = root.stat().st_mtime
    except OSError:
        return (0.0, ())

    children: list[tuple[str, float]] = []
    try:
        for entry in sorted(root.iterdir(), key=lambda e: e.name):
            if _should_skip(entry.name, entry.is_dir(), patterns):
                continue
            try:
                children.append((entry.name, entry.stat().st_mtime))
            except OSError:
                continue
    except OSError:
        pass

    return (root_mtime, tuple(children))


def _walk_project(root: Path, patterns: list[str]) -> list[str]:
    files: list[str] = []

    def _recurse(dir_path: Path) -> None:
        try:
            entries = sorted(dir_path.iterdir(), key=lambda e: (not e.is_dir(), e.name))
        except OSError:
            return
        for entry in entries:
            if _should_skip(entry.name, entry.is_dir(), patterns):
                continue
            if entry.is_dir():
                _recurse(entry)
            else:
                files.append(str(entry.relative_to(root)))

    _recurse(root)
    return files


def _cached_walk(root: Path) -> list[str]:
    key = str(root)
    patterns = _load_gitignore_patterns(root)
    signature = _tree_signature(root, patterns)

    with _CACHE_LOCK:
        cached = _TREE_CACHE.get(key)
        if cached is not None and cached[0] == signature:
            return cached[1]

    files = _walk_project(root, patterns)
    with _CACHE_LOCK:
        _TREE_CACHE[key] = (signature, files)
    return files


def _check_lsp_manager() -> Any | None:
    try:
        import main as main_module  # pylint: disable=import-outside-toplevel
    except Exception:
        return None
    return getattr(main_module, 'MANAGER', None)


def _lsp_symbols(abs_path: Path, language: str, manager: Any) -> list[dict] | None:
    if flatten_symbols is None or path_to_uri is None:
        return None

    try:
        client = manager.get_client(language, spawn=False)
    except Exception:
        return None
    if not client.ready:
        return None

    try:
        manager.ensure_document_open(str(abs_path))
        result = client.request(
            'textDocument/documentSymbol',
            {'textDocument': {'uri': path_to_uri(str(abs_path))}},
            timeout=LSP_TIMEOUT,
        )
    except Exception as exc:
        print(
            f"memory.skeleton: LSP documentSymbol failed for {abs_path} ({exc!r}); "
            f"falling back to static extraction",
            file=sys.stderr,
        )
        return None

    return [
        {'name': s['name'], 'kind': s['kind'], 'line': s['line'], 'depth': s['depth']}
        for s in flatten_symbols(result)
    ]


def _python_symbols(source: str, rel_path: str) -> list[dict]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        print(f"memory.skeleton: could not parse {rel_path} ({exc}); skipping its symbols", file=sys.stderr)
        return []

    out: list[dict] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            out.append({'name': node.name, 'kind': 'class', 'line': node.lineno - 1, 'depth': 0})
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append({'name': member.name, 'kind': 'method', 'line': member.lineno - 1, 'depth': 1})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append({'name': node.name, 'kind': 'function', 'line': node.lineno - 1, 'depth': 0})

    return out


_GENERIC_DEF_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r'^\s*(?:export\s+)?(?:default\s+)?class\s+([A-Za-z_$][\w$]*)'), 'class'),
    (re.compile(r'^\s*(?:export\s+)?(?:async\s+)?function\s*\*?\s+([A-Za-z_$][\w$]*)'), 'function'),
    (re.compile(r'^\s*(?:public\s+|private\s+|protected\s+|static\s+)+function\s+([A-Za-z_]\w*)'), 'method'),
    (re.compile(r'^\s*function\s+([A-Za-z_]\w*)'), 'function'),
]


_RUST_ITEM = r'^(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:(?:const|async|unsafe|default)\s+|extern\s+"[^"]*"\s+)*'

_RUST_DEF_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(_RUST_ITEM + r'fn\s+([A-Za-z_]\w*)'), 'function'),
    (re.compile(_RUST_ITEM + r'struct\s+([A-Za-z_]\w*)'), 'struct'),
    (re.compile(_RUST_ITEM + r'enum\s+([A-Za-z_]\w*)'), 'enum'),
    (re.compile(_RUST_ITEM + r'trait\s+([A-Za-z_]\w*)'), 'trait'),
    (
        re.compile(
            r'^(\s*)(?:unsafe\s+)?impl(?:\s*<[^>]*(?:<[^>]*>[^>]*)*>)?\s+'
            r'(?:[\w:]+(?:<[^{]*?>)?\s+for\s+)?([A-Za-z_][\w:]*)'
        ),
        'impl',
    ),
]

_RUST_TEST_MODULE = re.compile(r'^#\[cfg\(test\)\]')


def _regex_symbols(source: str) -> list[dict]:
    out: list[dict] = []
    for i, line in enumerate(source.splitlines()):
        for pattern, kind in _GENERIC_DEF_PATTERNS:
            m = pattern.match(line)
            if m:
                out.append({'name': m.group(1), 'kind': kind, 'line': i, 'depth': 0})
                break
    return out


def _rust_symbols(source: str) -> list[dict]:
    out: list[dict] = []
    for i, line in enumerate(source.splitlines()):
        if _RUST_TEST_MODULE.match(line):
            break
        for pattern, kind in _RUST_DEF_PATTERNS:
            m = pattern.match(line)
            if m:
                out.append({'name': m.group(2), 'kind': kind, 'line': i, 'depth': 1 if m.group(1) else 0})
                break
    return out


def _extract_symbols(root: Path, rel_path: str, manager: Any | None) -> tuple[list[dict], str]:
    abs_path = root / rel_path
    try:
        mtime = abs_path.stat().st_mtime
    except OSError:
        return [], 'none'

    cache_key = str(abs_path)
    with _CACHE_LOCK:
        cached = _SYMBOL_CACHE.get(cache_key)
        if cached is not None and cached[0] == mtime:
            return cached[1], cached[2]

    suffix = abs_path.suffix.lower()
    language = EXTENSION_LANGUAGES.get(suffix)

    symbols: list[dict] = []
    source = 'none'

    if language is not None and manager is not None:
        lsp_syms = _lsp_symbols(abs_path, language, manager)
        if lsp_syms:
            symbols, source = lsp_syms, 'lsp'

    if not symbols:
        try:
            text = abs_path.read_text(encoding='utf-8', errors='replace')
        except OSError as exc:
            print(f"memory.skeleton: could not read {rel_path} ({exc!r}); skipping its symbols", file=sys.stderr)
            text = None

        if text is not None:
            if suffix == '.py':
                symbols, source = _python_symbols(text, rel_path), 'ast'
            elif suffix == '.rs':
                symbols, source = _rust_symbols(text), 'regex'
            else:
                symbols, source = _regex_symbols(text), 'regex'

    with _CACHE_LOCK:
        _SYMBOL_CACHE[cache_key] = (mtime, symbols, source)

    return symbols, source


_TEST_DIR_NAMES = frozenset({'test', 'tests', '__tests__', 'spec', 'specs'})
_TEST_PATH_PENALTY = 0.5


def _is_test_path(rel_path: str) -> bool:
    p = Path(rel_path)
    if any(part.lower() in _TEST_DIR_NAMES for part in p.parts[:-1]):
        return True
    stem = p.stem.lower()
    return (
        stem.startswith('test_')
        or stem.endswith(('_test', '.test', '_spec', '.spec'))
    )


def _path_score(rel_path: str, task_tokens: set[str]) -> float:
    if not task_tokens:
        return 0.0
    p = Path(rel_path)
    filename_tokens = _tokenize(p.stem)
    dir_tokens = _tokenize('/'.join(p.parts[:-1])) if len(p.parts) > 1 else set()
    return 3.0 * len(task_tokens & filename_tokens) + 1.0 * len(task_tokens & dir_tokens)


def _rank_symbols(symbols: list[dict], task_tokens: set[str]) -> list[dict]:
    def keyfn(sym: dict) -> tuple:
        unmatched = 0 if (task_tokens & _tokenize(sym.get('name', ''))) else 1
        return (unmatched, _KIND_PRIORITY.get(sym.get('kind', ''), 3), sym.get('line', 0))

    return sorted(symbols, key=keyfn)


def _matched_symbol_count(symbols: list[dict], task_tokens: set[str]) -> int:
    return sum(1 for s in symbols if task_tokens & _tokenize(s.get('name', '')))


def _render_file_block(entry: dict[str, Any], max_symbols: int) -> str:
    lines = [entry['path']]
    for sym in entry['symbols'][:max_symbols]:
        indent = '  ' * (1 + min(sym.get('depth', 0), 2))
        lines.append(f"{indent}{sym['kind']} {sym['name']} — line {sym['line'] + 1}")
    return '\n'.join(lines)


def _fit_blocks(items: list[dict[str, Any]], char_budget: int) -> tuple[list[str], bool]:
    kept: list[str] = []
    used = 0
    truncated = False

    for item in items:
        if item['kind'] == 'text':
            text = item['text']
            if text.startswith('##') and kept:
                text = '\n' + text
            cost = len(text) + 1
            if kept and used + cost > char_budget:
                truncated = True
                continue
            kept.append(text)
            used += cost
            continue

        entry = item['entry']
        placed = False
        for n in range(len(entry['symbols']), -1, -1):
            candidate = _render_file_block(entry, n)
            cost = len(candidate) + 1
            if not kept or used + cost <= char_budget:
                kept.append(candidate)
                used += cost
                placed = True
                if n < len(entry['symbols']):
                    truncated = True
                break
        if not placed:
            truncated = True

    return kept, truncated


def build_skeleton(project_root: str, task_text: str, token_budget: int = 1200) -> str:
    try:
        return _build_skeleton_inner(project_root, task_text, token_budget)
    except Exception as exc:
        print(
            f"memory.skeleton: build_skeleton failed for {project_root!r} "
            f"({type(exc).__name__}: {exc}); returning a minimal degraded skeleton",
            file=sys.stderr,
        )
        return (
            "# Project skeleton (degraded)\n"
            f"Task: {task_text}\n"
            f"Could not derive a skeleton for {project_root} — {type(exc).__name__}: {exc}\n"
        )


def _build_skeleton_inner(project_root: str, task_text: str, token_budget: int) -> str:
    root = Path(project_root).resolve()
    if not root.is_dir():
        print(
            f"memory.skeleton: {root} is not a directory; returning a minimal degraded skeleton",
            file=sys.stderr,
        )
        return f"# Project skeleton (degraded)\nTask: {task_text}\n{root} is not a directory.\n"

    files = _cached_walk(root)
    task_tokens = _tokenize(task_text)

    manager = _check_lsp_manager()
    if manager is None:
        print(
            "memory.skeleton: no LSP manager available in this process — using static "
            "AST (Python) / regex (other languages) symbol extraction",
            file=sys.stderr,
        )

    ranked_by_path = sorted(files, key=lambda f: (-_path_score(f, task_tokens), f))
    candidates = ranked_by_path[:CANDIDATE_WINDOW]

    scored: list[dict[str, Any]] = []
    for rel_path in candidates:
        path_score = _path_score(rel_path, task_tokens)
        symbols, source = _extract_symbols(root, rel_path, manager)
        matched = _matched_symbol_count(symbols, task_tokens)
        final_score = path_score + 2.0 * min(6, matched)
        if _is_test_path(rel_path):
            final_score *= _TEST_PATH_PENALTY
        scored.append({
            'path': rel_path,
            'score': final_score,
            'symbols': _rank_symbols(symbols, task_tokens)[:SYMBOLS_PER_FILE],
            'source': source,
        })

    scored.sort(key=lambda e: (-e['score'], e['path']))
    relevant = [e for e in scored if e['score'] > 0][:FILES_WITH_SYMBOLS]

    dir_counts: dict[str, int] = {}
    for f in files:
        parts = Path(f).parts
        top = parts[0] if len(parts) > 1 else '.'
        dir_counts[top] = dir_counts.get(top, 0) + 1

    header = (
        f"# Project skeleton — {root.name}\n"
        f"Task: {task_text}\n"
        f"{len(files)} files tracked (gitignore-aware)\n"
    )

    items: list[dict[str, Any]] = [
        {'kind': 'text', 'text': f"## Most relevant files ({len(relevant)} of {len(files)}, ranked)"},
    ]
    if relevant:
        for entry in relevant:
            items.append({'kind': 'file', 'entry': entry})
    else:
        items.append({
            'kind': 'text',
            'text': '(no strong path/symbol match for this task — see project shape below)',
        })

    items.append({'kind': 'text', 'text': '## Project shape (all directories, gitignore-aware)'})
    for d, n in sorted(dir_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        label = '(root)' if d == '.' else f"{d}/"
        items.append({'kind': 'text', 'text': f"{label} — {n} file{'s' if n != 1 else ''}"})

    char_budget = int(token_budget * CHARS_PER_TOKEN_PROXY)
    kept, truncated = _fit_blocks(items, char_budget)
    text = header + '\n'.join(kept)

    while kept and _estimate_tokens(text) > token_budget:
        kept.pop()
        truncated = True
        text = header + '\n'.join(kept)

    if truncated:
        text += (
            f"\n\n… output truncated to fit the {token_budget}-token budget "
            "(lowest-ranked files/symbols dropped first) …"
        )

    return text
