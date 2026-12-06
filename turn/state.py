from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _TurnState:
    turn_report: dict
    cap: int
    window: int
    comp_cfg: dict
    est: int = 0
    compactions: int = 0
    streamed: int = 0
    needs_verification: bool = False
    empty_answer_nudge_fired: bool = False
    files_changed_seen: set[str] = field(default_factory=set)
    preimages: dict[str, str | None] = field(default_factory=dict)
    seen_errors: dict[tuple[str, str], int] = field(default_factory=dict)
    seen_calls: dict[tuple[str, str], int] = field(default_factory=dict)
    seen_renders: dict[tuple[str, str], tuple[str, int, int]] = field(default_factory=dict)
    seen_texts: dict[str, int] = field(default_factory=dict)
    mutated_paths: set[str] = field(default_factory=set)
    mutation_events: int = 0
    blocked_streak: int = 0
    terminal_report: dict | None = None
