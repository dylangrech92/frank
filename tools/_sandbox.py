from __future__ import annotations

import sys
from pathlib import Path

IGNORED_DIRS = frozenset({'.git', '.coding_agent', '__pycache__', 'node_modules', '.venv', 'venv'})


def resolve_in_root(root: str | Path, candidate: str | Path) -> Path:
    root_path = Path(root).resolve()
    cand_path = Path(candidate)

    if cand_path.is_absolute():
        raise ValueError(
            f"absolute paths are not allowed; paths must be given relative "
            f"to the project root. Got: {candidate!r}"
        )

    resolved = (root_path / cand_path).resolve()

    if resolved == root_path or resolved.is_relative_to(root_path):
        return resolved

    raise ValueError(
        f"path escapes the project root: {candidate!r} "
        f"resolves to {resolved}, which is not under {root_path}"
    )


def resolve_existing_file(root: str | Path, candidate: str | Path) -> Path:
    resolved = resolve_in_root(root, candidate)
    if not resolved.is_file():
        raise ValueError(
            f"target file not found: {candidate!r} (resolved to {resolved})"
        )
    return resolved


MUTATION_SUBSCRIBERS: list[callable] = []  # type: ignore[assignment]


def subscribe_mutations(callback: callable) -> None:
    MUTATION_SUBSCRIBERS.append(callback)


def log_mutation_to_stderr(event: dict) -> None:
    print(f"mutation: {event['kind']} {event['path']}", file=sys.stderr)


subscribe_mutations(log_mutation_to_stderr)

KIND_TYPES = ('created', 'changed', 'deleted')


def emit_mutation(kind: str, path: str | Path) -> None:
    event: dict = {
        'kind': kind,
        'path': str(path),
    }

    if kind not in KIND_TYPES:
        raise ValueError(
            f"invalid kind {kind!r}; must be one of {', '.join(map(repr, KIND_TYPES))}"
        )

    for subscriber in MUTATION_SUBSCRIBERS:
        try:
            subscriber(event)
        except Exception as exc:
            print(f'subscriber error on mutation event: {subscriber}: {type(exc).__name__}({exc!r})', file=sys.stderr)

