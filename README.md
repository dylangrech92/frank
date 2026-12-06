# Frank

An LLM-powered coding agent that acts as a headless IDE. It connects an LLM to a project through real tooling — LSP code intelligence, DAP debugging, sandboxed file operations, terminal access, test runners, profilers, a real browser, and web search.

Frank is designed as a **companion to an orchestrator agent** — the orchestrator (Claude, opencode, GPT, or any MCP-compatible host) handles planning, sequencing, and user interaction. It delegates the deep code work to Frank via five mode-scoped tools: `research` (read-only), `code` (implement), `qa` (run tests and debug), `performance_debug` (measure), and `verify` (drive a real browser and return an evidence-backed verdict). Each tool invocation spins up a one-shot agent run against the target project.

Frank can also be used directly from the CLI as an interactive REPL or one-shot command.

---

## Quick start

### 1. Install dependencies

Python 3.10+ is required. Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

This creates a `.venv` and installs the pinned dependencies from the committed `uv.lock`: `requests`, `mcp`, `psutil` and `playwright` for the agent itself; `onnxruntime`, `onnx`, `numpy`, `transformers`, `huggingface-hub` and `sqlite-vec` for the local embeddings that `web_search` uses to route a query to the right providers; `ddgs` for the `web_search` DuckDuckGo fallback. Run the agent with `uv run python main.py --mode <mode>`, or activate `.venv` and run `python main.py --mode <mode>` directly — see [Run directly from the CLI](#3b-run-directly-from-the-cli) for the available modes.

`verify` mode additionally needs a Chromium build. Install it once into the repo's own `.browsers/` directory (where the browser session looks for it, rather than the user-global Playwright cache):

```bash
uv run python scripts/install_browsers.py
```

Every other mode runs without it.

The first `web_search` that needs provider routing downloads the `Alibaba-NLP/gte-modernbert-base` ONNX model (about 600 MB) to `~/.cache/coding_agent/models/`; set `CODING_AGENT_EMBED_MODEL` to an existing `model.onnx` to skip the download. If the model can't load, `web_search` skips routing and uses its fallback providers.

Optional packages (the agent degrades gracefully without each one):

| Package | What it enables |
|---|---|
| `tiktoken` | Accurate token counting (falls back to chars/4) |
| `trafilatura` | Clean HTML extraction for `web_read` |

### 2. Configure

```bash
cp config.example.json config.json
```

Edit `config.json` and set the `llm` block to point at any OpenAI-compatible endpoint (vLLM, Ollama, LMStudio, OpenAI itself, etc.):

```json
{
  "llm": {
    "base_url": "http://localhost:11434/v1",
    "api_key": "your-api-key",
    "model": "qwen2.5-coder:32b",
    "context_limit": 128000
  }
}
```

An optional `vision` block — a sibling of `llm`, with the same keys, pointing at a vision-capable endpoint — keeps images off the main model entirely: a screenshot taken in `verify` mode is sent to that provider alone and only its text description is spliced into the conversation, so a text-only main model can still drive a browser verification. Configuring it also adds a `vision` tool, available in every mode, that the model can call on demand to ask about any image, given as a web URL, a relative path or an absolute path. Leave the block out and screenshots are attached to the main model as before, with no `vision` tool available.

The rest of the config (linters, language servers, debug adapters) comes pre-filled with sensible defaults. See `config.example.json` for all options.

A `language_servers` entry can also carry `initialization_options` (sent in `initialize` and returned for `workspace/configuration` requests) and `wait_until_quiescent` (hold every query until the server reports `experimental/serverStatus` with `quiescent: true`, at most 120 seconds). The Rust entry uses both: install the server with `rustup component add rust-analyzer` and point `command` at the binary inside the stable toolchain (`rustup which rust-analyzer --toolchain stable` prints it). Going through the rustup shim breaks in projects that pin a toolchain: the shim looks for rust-analyzer in the pinned toolchain, and `rustup run stable` forces the stable compiler onto the project's own cargo builds. The Rust entry searches dependency crates for symbols and runs clippy when a file is saved. `settle_seconds` makes the diagnostics attached to an edit wait, up to that many seconds each time, for the server to finish its background work: before a round that can change files, so the baseline already holds the project's existing diagnostics, and after the save, so the diagnostics the edit caused are in. For rust-analyzer that work is indexing and the clippy run, so compiler errors and clippy warnings arrive with the edit that caused them. The `lint` tool runs `cargo clippy` over the whole Cargo workspace and reports only the issues inside the requested path; edits skip it, since the server's clippy run already covers them.

Rust debugging uses `lldb-dap` from the Xcode command line tools (`xcrun lldb-dap`). `debug_start` builds the target with cargo first, giving the workspace's own crates full debug info: a dev profile that limits debug info to line tables leaves no variables to inspect. Those builds get their own artifacts, so regular builds stay cached. rustc's LLDB pretty-printers are loaded, so `String`, `Vec` and other standard types show their values.

### 3a. Run as an MCP server (recommended for orchestrators)

```bash
uv run python mcp_server.py
```

This exposes five tools over stdio MCP transport:

- **`research(prompt, working_dir)`** — read-only investigation. Returns natural-language findings.
- **`code(prompt, working_dir)`** — implement changes. Returns JSON with files-changed and verification status.
- **`qa(prompt, working_dir)`** — run tests and debug. Returns JSON with test results.
- **`performance_debug(prompt, working_dir)`** — measure-first performance analysis of a target project: resource usage, wall time, hotspots, allocation sites, iteration counts, and nesting depth. Returns a measured report as a JSON envelope with status, answer, files_changed, and duration.
- **`verify(prompt, working_dir)`** — drive a real browser against a running system and return a verdict. Every `pass` assertion must cite evidence captured during the run (an accessibility snapshot, console output, a network response, an HTTP status, a URL, or a screenshot), or the report is refused and the agent has to try again. Returns a JSON envelope with `verdict` (`pass` / `fail` / `inconclusive`), the plan, the per-assertion evidence breakdown, observations, and the paths to the run's artifacts and Playwright trace.

**Browser prerequisite:** `verify` needs the Chromium build installed by `scripts/install_browsers.py` (see [Install dependencies](#1-install-dependencies)). Without it the first browser call fails loudly rather than silently reporting an unverifiable result.

**Profiling prerequisites:** Python profiling is fully bundled. Node profiling needs Node.js >= 12 on `PATH`. PHP profiling needs PHP with Xdebug >= 3.1. A missing runtime produces an explicit `interpreter-unavailable` or `xdebug-unavailable` error rather than silently degrading. The interpreter path can be overridden with `CODING_AGENT_PY_BIN`, `CODING_AGENT_NODE_BIN`, or `CODING_AGENT_PHP_BIN` (see `.env.example`). Rust profiling needs macOS and its built-in `sample` and `leaks` tools; Xcode is not required. `profile_hotspots` samples the program's stacks every millisecond, and `profile_memory` reports what it leaked at exit, grouped by the stack that allocated it. A Rust target is built with cargo in release mode with line tables, packed into a `.dSYM` so library code shows its file and line; a build failure is reported as `build-failed`.

Register it in your orchestrator's MCP config. For example, in opencode (`~/.config/opencode/opencode.jsonc`):

```json
{
  "mcp": {
    "frank": {
      "type": "local",
      "command": ["/path/to/frank/.venv/bin/python", "/path/to/frank/mcp_server.py"]
    }
  }
}
```

Or in Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "frank": {
      "command": "/path/to/frank/.venv/bin/python",
      "args": ["/path/to/frank/mcp_server.py"]
    }
  }
}
```

### 3b. Run directly from the CLI

`--mode` is required for every launch that talks to an LLM — it selects the tool set (`research`, `code`, `qa`, `performance_debug`, or `verify`) loaded into the request from turn 0.

```bash
# Interactive REPL
uv run python main.py --mode code

# One-shot task (final answer to stdout, telemetry to stderr)
uv run python main.py --mode research -p "Find all uses of the deprecated API and list the files"

# One-shot with JSON result envelope (for scripting / piping)
echo "Add a docstring to foo()" | uv run python main.py --mode code -p - --json

# Resume a previous session
uv run python main.py --list-sessions
uv run python main.py --mode qa --session 2026-07-11T14-30-00-12345
```

Run from inside the target project directory — the launch CWD becomes the sandboxed project root.

---

## How it works

Frank treats every IDE operation as an LLM-driveable tool. Every launch declares a mode — `research`, `code`, `qa`, `performance_debug`, or `verify` — and the LLM receives that mode's complete tool set with full schemas from turn 0. There is no discovery step and no way to load a tool outside the declared mode; each mode carries exactly the tools its task needs, which keeps context lean without making the model guess what's callable.

**Tool categories:**
- **Navigation**: `find_symbol` (name search, plus `action=` for definition / references / implementations / type_definition / hover), `call_hierarchy`, `document_symbols`
- **Reading**: `read_file` (at most 5,000 characters per call; larger files are read by line range). In a mode that edits, the first read of a file opens it in its language server and states how many errors it already has, so the errors reported after an edit are only the ones the edit caused
- **Editing**: `write_file` (create/new or full overwrite), `edit_file` (batched targeted search/replace edits that keep the file's line endings), `delete_file`
- **Terminal**: `run_command`, `read_output`, `stop_process`
- **Testing**: `run_tests`
- **Debugging** (DAP): `set_breakpoint`, `debug_start`, `debug_control`, `debug_inspect`, `debug_stop`
- **Profiling**: `profile_command`, `profile_hotspots`, `profile_memory`, `trace_execution`
- **Browser** (Playwright, `verify` mode): `navigate`, `snapshot`, `click`, `fill`, `press`, `hover_element`, `select_option`, `scroll`, `wait_for`, `screenshot`, `console_logs`, `network_requests`, `http_request`, `handle_dialog`, `report`
- **Web**: `web_search`, `web_read`
- **Search**: `grep` (ripgrep regex), `find_files`, `list_files`
- **Planning**: `plan` (the agent's to-do list for the run)
- **Harness feedback**: `report_issue` (log a tool or harness failure for the maintainer)

**No per-project memory.** Frank is stateless across runs by design: it is called by an orchestrator that owns its own memory, so the agent keeps no knowledge store, runs no orientation pass before a task, and consolidates nothing afterwards. Each run starts from the code on disk plus what the mode's tools can read.

**Session transcripts** are full-fidelity JSON arrays of native OpenAI messages, stored under `<project>/.coding_agent/sessions/`. An advisory lock prevents concurrent writes to the same transcript. Sessions can be resumed with `--session <id>`.

---

## Long-running tasks and MCP timeouts

MCP clients impose a request timeout on tool calls (the MCP SDK defaults to 60 seconds; some hosts like opencode default to 30). Since Frank spawns a subprocess that makes its own LLM calls, a complex task can easily take minutes.

Frank's MCP server sends **progress heartbeats** every 10 seconds while the subprocess runs. Clients that set `resetTimeoutOnProgress` (opencode does this by default) will reset their timeout clock on each heartbeat, so a run can take as long as it needs.

The server has no total time limit. It stops the agent only when it goes quiet: 30 minutes with no stderr output (tool calls, context sizes, streamed text, or a "still generating" notice while a long reply is produced). The agent is then killed together with the language servers it started.

**Host compatibility:**

| Host | Heartbeats work? | Why |
|---|---|---|
| **opencode** | Yes | Sets `resetTimeoutOnProgress: true` in its MCP client |
| **Claude Desktop / Claude Code** | Likely not | Uses the MCP SDK default (`resetTimeoutOnProgress: false`). Known to timeout on long-running tools. |

If your host doesn't reset on progress, the workaround is to use the CLI directly (`uv run python main.py --mode code -p - --json`), which has no time limit of its own (a single LLM reply is still abandoned after 30 minutes without progress), or keep MCP tool calls small enough to finish within the host's window.

---

## Dashboard

Frank records per-session usage telemetry (runtime, token counts, tool calls) to `stats.json` (gitignored). Open `dashboard.html` in a browser to view an interactive chart of token consumption and KPIs. The data file is regenerated after each session — no server required.

---

## Environment variables

See `.env.example` for all supported variables. The key ones:

- `CODING_AGENT_PHP_ADAPTER` — path to the vscode-php-debug adapter (for PHP debugging)
- `CODING_AGENT_JS_ADAPTER` — path to the js-debug dapDebugServer.js (for JS debugging)
- `CODING_AGENT_PY_BIN` — override the Python interpreter used by the profiling tools
- `CODING_AGENT_NODE_BIN` — override the Node.js interpreter used by the profiling tools
- `CODING_AGENT_PHP_BIN` — override the PHP interpreter used by the profiling tools
- `CODING_AGENT_EMBED_MODEL` — override the local embedding model path used by `web_search` provider routing
- `CODING_AGENT_LSP_TRACE=1` — trace LSP protocol messages to stderr
- `CODING_AGENT_DAP_TRACE=1` — trace DAP protocol messages to stderr

---

## Project structure

```
main.py             CLI entry point (REPL + one-shot modes)
mcp_server.py       MCP server (research / code / qa / performance_debug / verify tools)
modes.py            The five modes; each launch declares exactly one
agent.py            Agent loop: turn orchestration and tool dispatch
turn/               Per-turn helpers (guards, steering, verification, rendering)
config.py           Config loading and validation
llm.py              OpenAI-compatible chat-completions client
session.py          Live conversation state (messages, summary, usage totals)
session_store.py    Transcript files on disk (read / write / list)
session_context.py  Assembling the message list sent to the LLM
session_lock.py     Advisory single-writer lock on a transcript
compaction.py       Reactive context compaction
jsonrpc.py          JSON-RPC framing for LSP/DAP
diagnostics.py      Diagnostic store (LSP publishDiagnostics)
ui.py               Terminal output formatting
stats.py            Per-session usage telemetry
tools/              One file per tool (auto-discovered via registry.py)
lsp/                LSP client + manager (language servers)
dap/                DAP client + manager (debug adapters)
runtime/            Process runner, test runner, web fetch, browser session, web search
samples/            Sample projects for testing (Python, JS, PHP)
evals/              Evaluation harness and scenarios
```

## License

MIT
