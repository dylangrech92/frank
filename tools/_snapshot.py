from __future__ import annotations

import os
from pathlib import Path

from tools._sandbox import IGNORED_DIRS, emit_mutation

MAX_SNAPSHOT_FILES = 20000

MAX_RENDERED_PATHS = 5


def snapshot_tree(root: Path) -> dict[str, tuple[int, int]] | None:
    snapshot: dict[str, tuple[int, int]] = {}
    count = 0
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if not d.startswith('.') and d not in IGNORED_DIRS
            ]
            for filename in filenames:
                if filename.startswith('.'):
                    continue
                count += 1
                if count > MAX_SNAPSHOT_FILES:
                    return None
                full = os.path.join(dirpath, filename)
                try:
                    stat = os.stat(full)
                except OSError:
                    continue
                snapshot[full] = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None
    return snapshot


def diff_snapshots(
    before: dict[str, tuple[int, int]],
    after: dict[str, tuple[int, int]],
) -> tuple[list[str], list[str], list[str]]:
    before_paths = set(before)
    after_paths = set(after)
    created = sorted(after_paths - before_paths)
    deleted = sorted(before_paths - after_paths)
    changed = sorted(p for p in before_paths & after_paths if before[p] != after[p])
    return created, deleted, changed


def publish_snapshot_diff(
    before: dict[str, tuple[int, int]],
    after: dict[str, tuple[int, int]],
) -> tuple[list[str], list[str], list[str]]:
    created, deleted, changed = diff_snapshots(before, after)
    for path in created:
        emit_mutation('created', path)
    for path in deleted:
        emit_mutation('deleted', path)
    for path in changed:
        emit_mutation('changed', path)
    return created, deleted, changed


def render_mutation_line(
    root: Path,
    created: list[str],
    deleted: list[str],
    changed: list[str],
) -> str:
    segments = [
        seg for seg in (
            _format_kind('created', created),
            _format_kind('changed', changed),
            _format_kind('deleted', deleted),
        )
        if seg is not None
    ]
    if not segments:
        return ''
    return f"(this command modified project files — {'; '.join(segments)})"


def _format_kind(label: str, paths: list[str]) -> str | None:
    if not paths:
        return None
    shown = paths[:MAX_RENDERED_PATHS]
    joined = ', '.join(shown)
    extra = len(paths) - len(shown)
    if extra > 0:
        joined += f', +{extra} more'
    return f'{label}: {joined}'
