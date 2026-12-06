import os
from dataclasses import dataclass

from memory.store import open_store
from memory.embedding import shared_embedder


@dataclass
class MemoryContext:
    store: object
    embedder: object
    project_root: str


_CONTEXTS: dict[str, MemoryContext] = {}


def get_memory(project_root: str | None = None) -> MemoryContext:
    root = os.path.abspath(project_root or os.getcwd())
    cached = _CONTEXTS.get(root)
    if cached is not None:
        return cached
    store = open_store(root)
    ctx = MemoryContext(store=store, embedder=shared_embedder(), project_root=root)
    _CONTEXTS[root] = ctx
    return ctx

