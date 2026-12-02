"""Declarative eval scenarios replaying proven live-agent behavior.

Each entry in ``SCENARIOS`` is a plain dict:

    name:        unique scenario id (also used for --only substring matching
                 and for the output/result filenames).
    description: one-line human summary, printed in --list output.
    turns:       list of single-line prompt strings piped to the agent's
                 stdin, one per line, in order (EOF after the last one).
    mode:        required alongside 'turns' — one of modes.mode_names(),
                 passed as the child process's --mode. --mode is mandatory
                 for every agent-launching run, so a live (non-inline)
                 scenario without a valid 'mode' fails loudly at import time
                 (see run.py's _validate_scenarios) rather than silently
                 defaulting or crashing main.py's argv parsing at run time.
                 Choose the mode that actually carries the tool(s) the
                 scenario's turns exercise (e.g. a scenario that creates
                 files needs 'code'; a pure read needs any mode, since
                 read_file is common — 'research' is the safe read-only
                 default; web_search/web_read exist only in 'research').
    config:      'default' to run unmodified against the repo's config.json,
                 or a dict deep-merged on top of it (e.g. to shrink
                 llm.context_limit so compaction/oversize paths trigger).
    setup:       dict of relative-path -> file content to materialize inside
                 a fresh temp project dir before the run. The special key
                 'bigfile_bytes' generates a ~N-byte python-ish text file
                 named bigfile.py instead of a literal-content entry.
    checks:      list of assertion dicts evaluated over the captured run.
                 Every check has a 'kind' plus kind-specific keys:
                   - 'regex-present': {'stream': 'stdout'|'stderr', 'pattern': str}
                       Fails unless `pattern` matches somewhere on `stream`.
                   - 'regex-absent':  {'stream': ..., 'pattern': str}
                       Fails if `pattern` matches anywhere on `stream`.
                   - 'ordered':       {'stream': ..., 'patterns': [str, ...]}
                       Fails unless each pattern in order is found starting
                       search after the previous match's end.
                   - 'regex-note':    {'stream': ..., 'pattern': str}
                       Informational only — never fails; reported in the
                       results table as NOTE-PRESENT / NOTE-ABSENT.
                   - 'file-lines-min': {'path': str, 'min': int}
                       Fails unless the file (relative to the temp project
                       dir) exists and has at least `min` non-empty-file
                       lines (counts newlines; a file must have >= min
                       lines to pass).
    inline:      (mutually exclusive with turns/config/setup) path to a
                 python script (relative to the evals/ dir) that is run
                 directly with the current interpreter instead of spawning
                 main.py; it must exit 0 to pass and non-zero to fail. Used
                 for dispatch-level checks that need no live LLM.
"""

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
        "name": "compaction_e2e",
        "description": (
            "End-to-end check (stub LLM, no network): the deterministic "
            "replacement for the old live compaction scenario. Under a tiny "
            "context_limit the compaction ladder fires on every run — it splices "
            "a digest back under the cap, re-injects the original request as the "
            "task anchor, prunes tool scaffolding past the fold, and completes "
            "the turn; and when the summarizer cannot shrink, the overflow "
            "force_fold engages instead of hanging. Model-recall quality is "
            "intentionally out of scope (a model property, not a harness one)."
        ),
        "inline": "compaction_e2e.py",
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
        "name": "search_focus_trace",
        "description": (
            "web_search is used to check for newer-Python simplifications "
            "of mathlib.py; the [focus] nudge is reported informationally "
            "only (fires only when the model over-searches)."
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
            {"stream": "stderr", "kind": "regex-note", "pattern": r"\[focus\]"},
        ],
    },
    {
        "name": "inline_loop_guard",
        "description": (
            "Dispatch-level check (no LLM): the loop-guard steer suffix "
            "is absent on the first identical failing dispatch and "
            "present on the second."
        ),
        "inline": "inline_loop_guard.py",
    },
    {
        "name": "repeat_call_guard",
        "description": (
            "Dispatch-level check (no LLM): the success-path loop-guard "
            "steer is absent on the first identical successful call and "
            "present on the second; errors are not double-steered; the "
            "hard-cap constant and run_command/run_tests exemption are set."
        ),
        "inline": "repeat_call_guard.py",
    },
    {
        "name": "repeat_dedup_render",
        "description": (
            "End-to-end check (stub LLM, no network): a repeated identical "
            "successful read-only call is deduped — its full body replaced by a "
            "short stub from repeat #2 on — while safety conditions force the "
            "full body instead: a fingerprint mismatch when a re-read reflects a "
            "just-applied edit, and a compaction since the last full render (both "
            "would otherwise strand the model). Verification tools (run_command) "
            "are deduped to a [no-change] stub only when nothing has been modified "
            "since the identical run; a mutation between runs (or changed output) "
            "forces the full body and re-stamps, and read-only dedup ignores the "
            "mutation stamp."
        ),
        "inline": "repeat_dedup_render.py",
    },
    {
        "name": "verify_scratch_contract",
        "description": (
            "Dispatch-level check (no LLM): verify_scratch honors its full "
            "contract with real subprocesses — pass/fail exit codes, "
            "invalid-interpreter rejected with zero side effects, cwd is the "
            "real project root, and the temp file never leaks."
        ),
        "inline": "verify_scratch_contract.py",
    },
    {
        "name": "compaction_tail_prune",
        "description": (
            "Dispatch-level check (no LLM): after compaction folds past the "
            "last user message, the assembled tail carries no tool results or "
            "tool_calls; a new post-compaction user turn still keeps its "
            "in-flight tool scaffolding verbatim."
        ),
        "inline": "compaction_tail_prune.py",
    },
    {
        "name": "steer_channel",
        "description": (
            "Dispatch-level check (no LLM): append_steer persists a user-role "
            "message with the [harness] prefix and steer flag (round-tripped "
            "through resume); the provider payload strips the steer key; the "
            "compaction summarizer labels the steer 'harness' not 'user'; a "
            "plain append_user message is unaffected."
        ),
        "inline": "steer_channel.py",
    },
    {
        "name": "file_ops",
        "description": (
            "Dispatch-level check (no LLM): the file ops tools write_file and "
            "edit_file correctly create nested files, overwrite after a read, "
            "gate unwritten files with code=not-read-yet, refuse writes "
            "targeting directories with code=not-a-file, truncate small files "
            "on empty-contents write, refuse destructive-partial-overwrites "
            "while leaving the original bytes on disk, allow legitimate "
            "rewrites, support edit_file's unique-match search/replace with "
            "proper not-found / not-unique / not-read-yet error reporting, and "
            "refuse both tools with code=file-changed-on-disk (naming both "
            "possible causes) when the file changed after the last read."
        ),
        "inline": "file_ops.py",
    },
    {
        "name": "find_symbol_actions",
        "description": (
            "Dispatch-level check (no LLM, no language server): find_symbol's "
            "action parameter routes each action to its own LSP method, sends "
            "references' includeDeclaration under the key 'context' rather than "
            "any other name, forwards the server's own 0-based position without "
            "the -1 shift the deleted position-taking tools applied, reports a "
            "missing symbol as an error for every action except search, refuses "
            "an ambiguous name without issuing a request for an arbitrary "
            "candidate, honours path as the disambiguator, rejects an unknown "
            "action before any LSP traffic, and renders hover contents instead "
            "of leaking the raw envelope."
        ),
        "inline": "find_symbol_actions.py",
    },
    {
        "name": "find_dash_query",
        "description": (
            "Dispatch-level check (no LLM): find passes its query to ripgrep as a "
            "search term rather than a flag, so a dash-leading query "
            "('--disable-voice', '-Wall') matches literally and fuzzily and a "
            "dash-leading directory is accepted as the path; ordinary queries and "
            "the no-match/0 result are unaffected."
        ),
        "inline": "find_dash_query.py",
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
        "inline": "diagnostics_delta.py",
    },
    {
        "name": "loop_guard_escalation",
        "description": (
            "End-to-end check (stub LLM, no network): a model that re-issues an "
            "identical blocked call is force-finalized by the harness after "
            "_BLOCKED_STREAK_CAP consecutive blocks (with a fold-surviving steer "
            "emitted first); the give-up envelope is synthesized truthfully from "
            "turn_report — naming applied files + verification runs, never "
            "claiming work is 'unavailable', and stamping verified with the same "
            "formula as a normal finalize; a real dispatch between blocks resets "
            "the streak so escalation never fires prematurely; and a blocked-round "
            "steer survives _prune_messages while the tool scaffolding before it drops."
        ),
        "inline": "loop_guard_escalation.py",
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
        "inline": "runaway_bounds.py",
    },
    {
        "name": "repro_steer",
        "description": (
            "End-to-end check (stub LLM, no network): the first relevant file "
            "mutation of a turn that has run nothing to observe the problem gets "
            "a fold-surviving reproduce-before-edit steer (user role, "
            "STEER_PREFIX) plus a 'repro-steer: fired' telemetry line, fired once "
            "per turn; a prior FAILING run_command suppresses it (exit-status-"
            "agnostic, since verification_runs records every run); and a second "
            "edit in the same turn does not append a second steer."
        ),
        "inline": "repro_steer.py",
    },
    {
        "name": "steer_scaffolding",
        "description": (
            "End-to-end + dispatch-level check (stub LLM, no network): a "
            "mid-turn harness steer never moves the in-flight-turn boundary in "
            "the sent view. Through the real turn loop, an unverified edit's "
            "reproduce-before-edit steer leaves the first round's assistant "
            "tool_calls row and its tool result intact (the steer sits AFTER "
            "them); driving _prune_messages directly, an in-turn steer keeps "
            "every row while a completed turn still collapses to [user, final "
            "answer]; and a post-compaction tail with no real user folds its "
            "tool scaffolding while the steer row rides through."
        ),
        "inline": "steer_scaffolding.py",
    },
    {
        "name": "compaction_force_fold",
        "description": (
            "Dispatch-level check (no LLM): the overflow-ladder force_fold "
            "advances the watermark past all but the most recent messages with "
            "no summarizer call — seeds a marker when no summary exists, "
            "preserves an existing one, walks the boundary off an orphaning "
            "tool row, and refuses when nothing remains to fold."
        ),
        "inline": "compaction_force_fold.py",
    },
    {
        "name": "record_graph",
        "description": (
            "Dispatch-level check (no LLM): the unified `record` graph tool writes "
            "each kind and echoes the new node id; a pivot supersedes a decision by "
            "TITLE (edge + superseded_at stamp); an ambiguous title lists candidates "
            "and refuses the whole write; an unknown title refuses transactionally; "
            "and supersedes by raw id still works."
        ),
        "inline": "record_graph.py",
    },
    {
        "name": "find_dead_code_contract",
        "description": (
            "Dispatch-level check (no LLM): find_dead_code flags a genuinely "
            "unused Python function via vulture (path:line + % confidence, "
            "count >= 1, adapter='vulture'); a clean file reports count == 0; a "
            "nonexistent path errors code='not-found'; and a directory with only "
            "a non-Python file errors code='no-adapter'. Skips if vulture is "
            "absent from PATH."
        ),
        "inline": "find_dead_code_contract.py",
    },
    {
        "name": "run_command_mutations",
        "description": (
            "Dispatch-level check (no LLM): run_command's foreground path "
            "snapshot-diffs the project tree and publishes 'created'/'changed'/"
            "'deleted' mutation events for files a shell command touches; writes "
            "into __pycache__/ and dot-dirs emit nothing; a pure read stays "
            "silent; and the timeout path still fires the event for a file "
            "written before the kill. Every event carries an absolute path."
        ),
        "inline": "run_command_mutations.py",
    },
    {
        "name": "run_command_grounding",
        "description": (
            "Dispatch-level check (no LLM): run_command appends a grounding "
            "line to a NONZERO-exit render naming the exit code and the concrete "
            "absolute working directory (so a hallucinated cd self-corrects), "
            "while a zero-exit render and the timeout render carry no such line "
            "(no token tax on success); and the tool description states commands "
            "already run at the project root so a cd is never needed."
        ),
        "inline": "run_command_grounding.py",
    },
    {
        "name": "consolidation_ops",
        "description": (
            "Dispatch-level check (no LLM): consolidation's op-apply seam "
            "(apply_ops) writes a DECISION node; a PIVOT supersedes a decision by "
            "EXACT TITLE (edge + superseded_at stamp) and by raw id; an unknown "
            "pivot title writes nothing and is counted as a noop; and an ADD atom "
            "op still writes a fact row after the refactor."
        ),
        "inline": "consolidation_ops.py",
    },
    {
        "name": "llm_idle_ceiling",
        "description": (
            "Dispatch-level check (no LLM, no network): the streaming path's "
            "no-progress ceiling. Driving _read_sse_response directly, a source "
            "that sends only keep-alives and empty deltas raises ResponseIdleError "
            "within the idle limit + 1s and its message reports the idle time and "
            "the discarded work; a stream producing answer text for 4x the limit "
            "completes; reasoning and tool-call fragments also count as progress "
            "and a 'still generating' notice reaches stderr while they stream; a "
            "normal stream (usage chunk + [DONE]) still parses unchanged; and "
            "driving chat() end-to-end, a breach raises after exactly one request "
            "issue — it never retries."
        ),
        "inline": "llm_idle_ceiling.py",
    },
    {
        "name": "agent_watchdog",
        "description": (
            "Process-level check (real child processes, no LLM): the agent "
            "supervisor shared by the MCP server and the benchmark runner stops "
            "a run only after the idle limit passes with no stderr output. A "
            "child writing newline-free stderr for 4x the limit finishes; a "
            "silent child is stopped and the grandchild it started dies with "
            "its process group; stdout-only output does not count as activity; "
            "a 256 KB stdin prompt arrives whole; the optional hard cap still "
            "stops a busy child; and the MCP runner turns an idle stop into an "
            "error naming the cause, returns the envelope on a normal exit, and "
            "kills the agent when the call is cancelled."
        ),
        "inline": "agent_watchdog.py",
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
        "inline": "llm_stream_stall.py",
    },
    {
        "name": "verify_tool_wiring",
        "description": (
            "End-to-end check (stub LLM, no network): every steer the harness "
            "can fire names only tools present in the active mode — code "
            "mode's post-mutation reproduce-before-edit nudge never names "
            "run_tests (absent from code mode by design); "
            "turn.verification._available_verification_tools() returns exactly "
            "the verification tools each mode actually carries (research: none, "
            "code: run_command+verify_scratch, qa: "
            "run_command+run_tests+verify_scratch, performance_debug: "
            "run_command, verify: none); and a mode carrying zero verification "
            "tools never fires the nudge at all rather than naming a tool it "
            "cannot call."
        ),
        "inline": "verify_tool_wiring.py",
    },
    {
        "name": "verify_mode_contract",
        "description": (
            "End-to-end check (stub LLM, no network, no browser): verify "
            "mode's evidence gate refuses an unevidenced 'pass' and an "
            "incoherent top-level verdict through real dispatch, and refuses "
            "report entirely outside verify mode; a REJECTED report leaves the "
            "turn running while an ACCEPTED one ends it on the spot, publishing "
            "the structured payload on turn_report and leaving verified=None (a "
            "verify run changes no files); a screenshot never moves the turn "
            "boundary, never writes base64 into the transcript, never escapes "
            "the image budget in the assembled context, and never inflates the "
            "compaction token estimate; and the envelope reports trace only "
            "when trace.zip is really on disk."
        ),
        "inline": "verify_mode_contract.py",
    },
    {
        "name": "profile_tools_contract",
        "description": (
            "Dispatch-level check (no LLM): the four profiling tools "
            "(profile_command, profile_hotspots, profile_memory, trace_execution) "
            "each honor their documented contracts — valid invocations succeed, "
            "bad arguments are rejected with appropriate error codes, and the "
            "tools respect their read-only or measurement-only constraints."
        ),
        "inline": "profile_tools_contract.py",
    },
    {
        "name": "mode_wiring",
        "description": (
            "Dispatch-level check (no LLM): the --mode CLI flag is mandatory — "
            "missing or unknown values fail fast, before any LLM call; "
            "activate_mode(m) + schemas() is exactly mode m's declared tool set "
            "for every mode, no extras or duplicates; dispatch() of an "
            "out-of-mode tool returns code=not-in-mode and never executes "
            "(proven by a real absent side-effect file); each mode's prose "
            "recommendations are a subset of its declared tools while its "
            "explicitly forbidden tools (e.g. code mode's run_tests) are "
            "absent from that mode's tools, and mcp_server.py's four literal "
            "mode strings are valid modes.MODES keys; every live scenario's "
            "constructed argv "
            "carries a valid --mode; and each mode's schema token cost is "
            "reported."
        ),
        "inline": "mode_wiring.py",
    },
    {
        "name": "envelope_net_changes",
        "description": (
            "End-to-end check (stub LLM, no network): the result envelope's "
            "files_changed entries are annotated with reverted only on a KNOWN "
            "net no-op. A file edited then written back byte-for-byte is flagged "
            "reverted while verified stays True; a create-then-delete is flagged; "
            "a file left changed carries no reverted key; and a file whose first "
            "mutation is a run_command shell side effect (no capturable "
            "pre-image) is never flagged even when a later call restores its "
            "original content — unknown is never guessed."
        ),
        "inline": "envelope_net_changes.py",
    },
    {
        "name": "report_issue_contract",
        "description": (
            "Dispatch-level check (no LLM): report_issue reaches every mode in "
            "modes.MODES; "
            "appends YAML-parseable entries to the install-dir log, creating it "
            "when absent and preserving earlier entries byte-for-byte; multi-line "
            "text becomes an indented '|2' block scalar so an embedded '---' line "
            "cannot split the log, while ambiguous single-line text round-trips "
            "quoted; the entry is stamped with the activated mode; filing a report "
            "emits ZERO mutation events (never pollutes files_changed or arms the "
            "verification gate); blank/missing/non-string input errors with a "
            "kebab-case code and writes nothing; oversize text is capped and "
            "flagged truncated; and the tool is neither parallel_safe nor exempt "
            "from the repeat-call cap. Fails loudly if PyYAML is absent, since "
            "no check in the contract can run without it."
        ),
        "inline": "report_issue_contract.py",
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
        "inline": "argument_validation.py",
    },
    {
        "name": "vision_provider_contract",
        "description": (
            "End-to-end check (two real local chat-completions stubs, no LLM): "
            "the optional 'vision' provider block. A config without it parses to "
            "vision=None while one with it parses both providers independently, "
            "and the shared validator names 'vision.<key>' when a required key is "
            "missing. With the block configured, a captured screenshot produces "
            "exactly ONE toolless request to the vision endpoint carrying the "
            "real PNG's bytes, the transcript gets a text row naming the saved "
            "path (without moving the turn boundary), the call is billed to the "
            "session's usage totals, and a real turn afterwards puts zero image "
            "parts on the MAIN endpoint's wire while carrying the description. "
            "Without the block the vision endpoint is never called and the image "
            "reaches the main provider exactly as before. Every vision failure — "
            "unreachable endpoint, empty description — appends a row stating the "
            "image is NOT attached instead of falling back to pixels. Also covers "
            "the on-demand 'vision' tool: advertised in every mode iff the block "
            "is configured, in none when it is not; a scripted call routes exactly "
            "one image to the vision stub alone and returns its text; a stub "
            "failure (500 or empty content) is a loud tool error, never a silent "
            "success."
        ),
        "inline": "vision_provider_contract.py",
    },
    {
        "name": "llm_reasoning_roundtrip",
        "description": (
            "End-to-end check (real local chat-completions stub, chunked SSE, "
            "no LLM): reasoning-trace capture and resend. Streamed "
            "delta.reasoning_content pieces accumulate into ChatResponse.reasoning "
            "without ever reaching on_delta; non-streaming message.reasoning_content "
            "lands in the same field ('' when absent). Driving the real turn "
            "loop against the recording stub: a tool_calls-bearing assistant "
            "row carries its round's exact trace under 'reasoning_content' on the next "
            "request (the field name the backend accepts inbound), a completed "
            "turn's final answer keeps its trace across turns after history "
            "pruning, and a reasoning-free round adds no 'reasoning_content' key at "
            "all."
        ),
        "inline": "llm_reasoning_roundtrip.py",
    },
]


def find(substr: str) -> list[dict]:
    """Return scenarios whose name contains *substr* (case-sensitive substring match)."""
    return [s for s in SCENARIOS if substr in s["name"]]
