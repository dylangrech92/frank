from __future__ import annotations

import shutil

from tools.result import ToolResult

IGNORE_GLOB = '!.coding_agent'


def locate_rg() -> tuple[str | None, ToolResult | None]:
    rg = shutil.which('rg')
    if rg is None:
        return None, ToolResult.err(
            'The ripgrep binary rg was not found on PATH.',
            code='missing-engine',
            hint='Install it with: brew install ripgrep',
        )
    return rg, None


def strip_dot_prefix(lines: list[str]) -> list[str]:
    return [line[2:] if line.startswith('./') else line for line in lines]
