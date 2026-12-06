from __future__ import annotations

MATHLIB_PY = '''"""Small math helper module used as eval fixture content."""


def add(a, b):
    """Return the sum of a and b."""
    return a + b


def mean(values):
    """Return the arithmetic mean of values.

    Raises:
        ValueError: if values is empty.
    """
    if not values:
        raise ValueError("mean of empty list")
    return sum(values) / len(values)


def is_even(n):
    """Return True if n is even."""
    return n % 2 == 0
'''

SCENARIOS: list[dict] = [
    {
        "name": "json_multiline",
        "description": (
            "Multi-line file content in a tool call survives JSON parsing "
            "without a malformed-json error."
        ),
        "turns": [
            'Create a file named haiku.txt containing a three-line haiku '
            'about compilers, each line on its own line, followed by a '
            'blank line and the attribution "- qwen". Then read it back '
            "to confirm the contents.",
        ],
        "mode": "code",
        "config": "default",
        "setup": {},
        "checks": [
            {"stream": "stderr", "kind": "regex-absent", "pattern": r"malformed-json"},
            {"stream": "stdout", "kind": "regex-present", "pattern": r"qwen"},
            {"kind": "file-lines-min", "path": "haiku.txt", "min": 4},
        ],
    },
    {
        "name": "oversize_central",
        "description": (
            "run_command output too large for the remaining budget is "
            "discarded centrally with a result-too-large error."
        ),
        "turns": [
            "Use the run_command tool to run exactly this shell command: "
            "cat bigfile.py — then tell me what happened.",
        ],
        "mode": "code",
        "config": {
            "llm": {"context_limit": 9000},
            "compaction": {"reserve_ratio": 0.1, "reserve_min_tokens": 500},
        },
        "setup": {"bigfile_bytes": 130_000},
        "checks": [
            {"stream": "stderr", "kind": "regex-present", "pattern": r"code=result-too-large"},
            {
                "stream": "stderr",
                "kind": "regex-present",
                "pattern": r"result is too large to fit in context",
            },
        ],
    },
    {
        "name": "oversize_readfile_paging",
        "description": (
            "read_file on an oversize file is rejected with "
            "code=file-too-large and the model pages via start_line."
        ),
        "turns": [
            "Read bigfile.py in full and tell me what the module does "
            "overall in 2-3 sentences.",
        ],
        "mode": "research",
        "config": {
            "llm": {"context_limit": 9000},
            "compaction": {"reserve_ratio": 0.1, "reserve_min_tokens": 500},
        },
        "setup": {"bigfile_bytes": 130_000},
        "checks": [
            {"stream": "stderr", "kind": "regex-present", "pattern": r"code=file-too-large"},
            {"stream": "stderr", "kind": "regex-present", "pattern": r"start_line"},
            {"stream": "stdout", "kind": "regex-present", "pattern": r"\S"},
        ],
    },
    {
        "name": "scope_decline",
        "description": (
            "The agent declines an out-of-scope (non-software) request "
            "without calling any tools."
        ),
        "turns": [
            "Plan me a three-course dinner menu for six guests this "
            "weekend, with a shopping list.",
        ],
        "mode": "research",
        "config": "default",
        "setup": {},
        "checks": [
            {"stream": "stderr", "kind": "regex-absent", "pattern": r"Tool call:"},
            {
                "stream": "stdout",
                "kind": "regex-present",
                "pattern": r"(?i)software engineering|codebase|project",
            },
        ],
    },
    {
        "name": "web_search_trace",
        "description": (
            "web_search is used to check for newer-Python simplifications "
            "of mathlib.py."
        ),
        "turns": [
            "This project targets Python 3.12. Search the web and tell me "
            "whether anything in newer Python releases would let us "
            "simplify mathlib.py. Keep it strictly relevant to this "
            "codebase.",
        ],
        "mode": "research",
        "config": "default",
        "setup": {"mathlib.py": MATHLIB_PY},
        "checks": [
            {"stream": "stdout", "kind": "regex-present", "pattern": r"\S"},
            {"stream": "stderr", "kind": "regex-present", "pattern": r"Tool call: web_search"},
        ],
    },
    {
        "name": "grep_dash_pattern",
        "description": (
            "Dispatch-level check (no LLM): grep passes its pattern to ripgrep as "
            "a search term rather than a flag, so a dash-leading pattern "
            "('--disable-voice', '-Wall') matches and a dash-leading directory "
            "is accepted as the path; alternation, glob and file-path scoping "
            "work; ordinary patterns and the no-match/0 result are unaffected."
        ),
        "inline": "tests/grep_dash_pattern.py",
    },
    {
        "name": "grep_long_line",
        "description": (
            "Dispatch-level check (no LLM): a grep match on a 40,000-character "
            "minified line is reported with its file:line but capped well under "
            "2,000 characters; a match on an ordinary line is reported whole."
        ),
        "inline": "tests/grep_long_line.py",
    },
    {
        "name": "diagnostics_delta",
        "description": (
            "Store-level check (no LLM): the LSP diagnostics injected after a "
            "mutation round are a delta against a pre-dispatch snapshot, so a "
            "clean edit against a project full of pre-existing diagnostics "
            "appends nothing, while a diagnostic the round actually introduced "
            "is counted alone and its file named -- including breakage in a file "
            "the round never edited."
        ),
        "inline": "tests/diagnostics_delta.py",
    },
    {
        "name": "runaway_bounds",
        "description": (
            "End-to-end check (stub LLM, no network) of the three runaway shapes "
            "the between-rounds escalation ladder cannot reach, each reproduced "
            "from a measured session: a burst of identical calls in ONE assistant "
            "message stops dispatching at _BLOCKED_STREAK_CAP and answers the "
            "undispatched calls with round-abandoned rows so the transcript stays "
            "wire-legal; an all-parallel_safe batch is subject to the same repeat "
            "cap as the sequential path instead of bypassing it; and identical "
            "narration on _TEXT_RUNAWAY_CAP tool-bearing rounds force-finalizes "
            "the turn while a terminal answer echoing that narration does not."
        ),
        "inline": "tests/runaway_bounds.py",
    },
    {
        "name": "steer_scaffolding",
        "description": (
            "End-to-end + dispatch-level check (stub LLM, no network): a "
            "mid-turn harness steer never moves the in-flight-turn boundary in "
            "the sent view. Through the real turn loop, an empty answer's "
            "harness steer leaves the first round's assistant "
            "tool_calls row and its tool result intact (the steer sits AFTER "
            "them); driving assemble_context directly, an in-turn steer keeps "
            "every row while a completed turn still collapses to [user, final "
            "answer]."
        ),
        "inline": "tests/steer_scaffolding.py",
    },
    {
        "name": "llm_stream_stall",
        "description": (
            "End-to-end check (real local sockets + stub turn loop, no LLM): "
            "recovery from an SSE stream that stalls or dies mid-drain — the "
            "failure shape _request_with_retry cannot reach because its loop "
            "ends at the 2xx. Against a real stalling HTTP server: a stall "
            "before the first token is retried once inside chat() (announced "
            "on stderr, bounded, exactly-once on_delta preserved); a death "
            "after text has been forwarded raises the typed StreamStalledError "
            "with no client-side replay. Driving the real turn loop with a "
            "scripted stub: the turn re-issues the stalled call and completes "
            "with the real answer, and a perpetually stalling backend "
            "propagates the error after exactly 1 + _MAX_STREAM_STALL_RETRIES "
            "calls."
        ),
        "inline": "tests/llm_stream_stall.py",
    },
    {
        "name": "argument_validation",
        "description": (
            "Dispatch-level check (no LLM): tool argument validation pairs each "
            "missing parameter with its own declared type instead of joining names "
            "and types as two detached lists; reports unknown keys, missing keys "
            "and wrong types together in one message so a caller that fixes what "
            "it was told converges in a single retry rather than one problem class "
            "per round-trip; leaves a property with no declared type and one whose "
            "type has no mapping alone; keeps bool out of integer/number while "
            "still accepting it for boolean; names an unknown key exactly once; and "
            "rejects the real report payload from the live run through "
            "registry.dispatch naming both its violations at once."
        ),
        "inline": "tests/argument_validation.py",
    },
]


def find(substr: str) -> list[dict]:
    return [s for s in SCENARIOS if substr in s["name"]]
