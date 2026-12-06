from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    context_limit: int = 128000
    stream: bool = True


@dataclass(frozen=True, slots=True)
class Config:
    llm: LLMConfig
    vision: LLMConfig | None = None
    language_servers: dict = field(default_factory=dict)
    debug_adapters: dict = field(default_factory=dict)
    test_runners: dict = field(default_factory=dict)
    compaction: dict = field(default_factory=dict)
    linters: dict = field(default_factory=dict)
    browser: dict = field(default_factory=dict)


_REQUIRED_LLM_KEYS = ('base_url', 'api_key', 'model')
_EXTRA_LLM_KEYS = ('temperature', 'max_tokens', 'context_limit', 'stream')


def _llm_from(raw: object, block: str) -> LLMConfig:
    if not isinstance(raw, dict):
        raise ValueError(f"'{block}' block is missing or not a mapping")

    data: dict[str, Any] = {}
    for key in _REQUIRED_LLM_KEYS:
        if key not in raw:
            raise ValueError(f"missing required '{block}.{key}'")
        data[key] = raw[key]

    for key in _EXTRA_LLM_KEYS:
        if key in raw:
            data[key] = raw[key]

    return LLMConfig(**data)


def load(path: str | Path = 'config.json') -> Config:
    path = Path(path)
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        raise FileNotFoundError(f"config file not found at '{path.resolve()}' — create config.json with your LLM settings")
    data = json.loads(text)

    llm = _llm_from(data.get('llm'), 'llm')

    vision = _llm_from(data['vision'], 'vision') if 'vision' in data else None

    future_blocks = ('language_servers', 'debug_adapters', 'test_runners', 'compaction', 'linters', 'browser')
    passthru: dict[str, dict] = {}
    for k in future_blocks:
        if k in data and isinstance(data[k], dict):
            passthru[k] = data[k]

    import os as _os
    for _block in ('language_servers', 'debug_adapters'):
        entries = passthru.get(_block)
        if isinstance(entries, dict):
            for _entry in entries.values():
                if isinstance(_entry, dict) and isinstance(_entry.get('command'), list):
                    _entry['command'] = [
                        _os.path.expanduser(_os.path.expandvars(_tok)) if isinstance(_tok, str) else _tok
                        for _tok in _entry['command']
                    ]

    return Config(llm=llm, vision=vision, **passthru)
