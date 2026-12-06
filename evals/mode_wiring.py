from __future__ import annotations

import os
import re
import subprocess
import sys
import time


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _section(text: str, start_marker: str, end_marker: str | None) -> str:
    start = text.find(start_marker)
    if start == -1:
        return ""
    if end_marker is None:
        return text[start:]
    end = text.find(end_marker, start)
    return text[start:] if end == -1 else text[start:end]


def _mentioned_tools(section_text: str, universe: set[str]) -> set[str]:
    return {name for name in universe if re.search(rf"\b{re.escape(name)}\b", section_text)}


def check_missing_mode_fails_fast() -> list[str]:
    failures: list[str] = []
    try:
        main_py = os.path.join(_REPO_ROOT, "main.py")
        start = time.monotonic()
        proc = subprocess.run(
            [sys.executable, main_py, "-p", "x"],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=_REPO_ROOT,
        )
        elapsed = time.monotonic() - start

        if proc.returncode == 0:
            failures.append(f"missing --mode: expected nonzero exit, got 0 (stderr: {proc.stderr[:300]!r})")
        if "--mode" not in proc.stderr:
            failures.append(f"missing --mode: stderr does not name '--mode': {proc.stderr[:500]!r}")
        if elapsed > 5:
            failures.append(f"missing --mode: took {elapsed:.2f}s (expected <5s, i.e. fail before any LLM call)")
    except subprocess.TimeoutExpired:
        failures.append("missing --mode: subprocess timed out after 10s (should fail fast)")
    except Exception as exc:
        failures.append(f"Exception in check_missing_mode_fails_fast: {type(exc).__name__}: {exc}")

    return failures


def check_bogus_mode_fails_fast() -> list[str]:
    failures: list[str] = []
    try:
        main_py = os.path.join(_REPO_ROOT, "main.py")
        start = time.monotonic()
        proc = subprocess.run(
            [sys.executable, main_py, "-p", "x", "--mode", "bogus_mode_xyz"],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=_REPO_ROOT,
        )
        elapsed = time.monotonic() - start

        if proc.returncode == 0:
            failures.append(f"--mode bogus_mode_xyz: expected nonzero exit, got 0 (stderr: {proc.stderr[:300]!r})")
        if elapsed > 5:
            failures.append(f"--mode bogus_mode_xyz: took {elapsed:.2f}s (expected <5s)")
    except subprocess.TimeoutExpired:
        failures.append("--mode bogus_mode_xyz: subprocess timed out after 10s (should fail fast)")
    except Exception as exc:
        failures.append(f"Exception in check_bogus_mode_fails_fast: {type(exc).__name__}: {exc}")

    return failures


def check_per_mode_schemas_exact() -> list[str]:
    failures: list[str] = []
    try:
        from modes import MODES
        import tools.registry as registry

        registry.discover()

        for mode_name, mode in MODES.items():
            registry.activate_mode(mode_name)
            schema_names = [s["function"]["name"] for s in registry.schemas()]

            if len(schema_names) != len(set(schema_names)):
                dupes = sorted({n for n in schema_names if schema_names.count(n) > 1})
                failures.append(f"mode {mode_name!r}: schemas() has duplicate name(s): {dupes}")

            declared = set(mode.tools)
            actual = set(schema_names)
            if declared != actual:
                missing = declared - actual
                extra = actual - declared
                failures.append(
                    f"mode {mode_name!r}: schemas() mismatch vs modes.MODES — "
                    f"missing {sorted(missing)}, extra {sorted(extra)}"
                )

            for tool_name in mode.tools:
                if registry.get_tool(tool_name) is None:
                    failures.append(f"mode {mode_name!r}: declared tool {tool_name!r} does not resolve in the registry")

    except Exception as exc:
        failures.append(f"Exception in check_per_mode_schemas_exact: {type(exc).__name__}: {exc}")

    return failures


def check_dispatch_out_of_mode_blocked() -> list[str]:
    import tempfile

    failures: list[str] = []
    try:
        import tools.registry as registry

        saved_mode = registry.current_mode()
        registry.activate_mode("research")

        tmp = tempfile.mkdtemp(prefix="mode-wiring-dispatch-")
        marker_name = "should_not_exist.txt"
        marker_path = os.path.join(tmp, marker_name)

        result = registry.dispatch("write_file", {"path": marker_name, "contents": "x"})

        if result.status != "error" or result.code != "not-in-mode":
            failures.append(
                f"out-of-mode dispatch: expected status='error' code='not-in-mode', "
                f"got status={result.status!r} code={getattr(result, 'code', None)!r}"
            )
        if os.path.exists(marker_path):
            failures.append("out-of-mode dispatch executed anyway — the file was created on disk")

        if saved_mode is not None:
            registry.activate_mode(saved_mode)

    except Exception as exc:
        failures.append(f"Exception in check_dispatch_out_of_mode_blocked: {type(exc).__name__}: {exc}")

    return failures


def check_drift_guard() -> list[str]:
    import ast

    failures: list[str] = []
    try:
        from modes import CONDITIONAL_TOOLS, MODES
        import tools.registry as registry

        registry.discover()
        all_tool_names = set(registry._registry)

        conditional_unknown = CONDITIONAL_TOOLS - all_tool_names
        if conditional_unknown:
            failures.append(
                f"modes.CONDITIONAL_TOOLS names unregistered tool(s): {sorted(conditional_unknown)}"
            )

        covered: set[str] = set()
        for mode_name, mode in MODES.items():
            tools_section = _section(mode.instructions, "Tools to use:", "Constraints:")
            if not tools_section:
                tools_section = _section(mode.instructions, "Workflow:", "Constraints:")
            constraints_section = _section(mode.instructions, "Constraints:", "\nReturn ")
            if not tools_section:
                failures.append(
                    f"mode {mode_name!r}: no 'Tools to use:' or 'Workflow:' section — "
                    f"the drift guard's positive half has nothing to check"
                )
            if not constraints_section:
                failures.append(
                    f"mode {mode_name!r}: no 'Constraints:' section — the drift "
                    f"guard's inverse half has nothing to check"
                )

            recommended = _mentioned_tools(tools_section, all_tool_names)
            forbidden = _mentioned_tools(constraints_section, all_tool_names)

            not_declared = recommended - set(mode.tools)
            if not_declared:
                failures.append(
                    f"mode {mode_name!r}: 'Tools to use:' recommends {sorted(not_declared)} "
                    f"but they are absent from mode.tools"
                )

            wrongly_present = forbidden & set(mode.tools)
            if wrongly_present:
                failures.append(
                    f"mode {mode_name!r}: 'Constraints:' forbids {sorted(wrongly_present)} "
                    f"but they are present in mode.tools (prose/tool-list contradiction)"
                )

            unknown = [t for t in mode.tools if t not in all_tool_names]
            if unknown:
                failures.append(f"mode {mode_name!r} declares unknown tool(s): {unknown}")

            covered.update(mode.tools)

        orphans = all_tool_names - covered - CONDITIONAL_TOOLS
        if orphans:
            failures.append(f"tool(s) registered but not reachable from any mode: {sorted(orphans)}")

        conditional_redundant = CONDITIONAL_TOOLS & covered
        if conditional_redundant:
            failures.append(
                f"modes.CONDITIONAL_TOOLS names {sorted(conditional_redundant)}, already present "
                f"in a mode's static tools tuple — conditional membership is redundant there"
            )

        mcp_server_path = os.path.join(_REPO_ROOT, "mcp_server.py")
        with open(mcp_server_path, encoding="utf-8") as f:
            source = f.read()
        tree = ast.parse(source, filename=mcp_server_path)

        mcp_mode_calls: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                func_name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if func_name == "_run_agent" and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        mcp_mode_calls.add(first.value)

        expected = {"research", "code", "qa", "performance_debug", "verify"}
        if mcp_mode_calls != expected:
            failures.append(
                f"mcp_server.py's _run_agent call sites name {sorted(mcp_mode_calls)}, "
                f"expected exactly {sorted(expected)}"
            )
        for m in mcp_mode_calls:
            if m not in MODES:
                failures.append(f"mcp_server.py calls _run_agent with mode {m!r}, not a key of modes.MODES")

    except Exception as exc:
        failures.append(f"Exception in check_drift_guard: {type(exc).__name__}: {exc}")

    return failures


def check_print_mode_token_costs() -> list[str]:
    import json as json_mod

    try:
        from modes import MODES
        import tools.registry as registry

        registry.discover()
        for mode_name in MODES:
            registry.activate_mode(mode_name)
            schema_json = json_mod.dumps(registry.schemas())
            approx_tokens = len(schema_json) // 4
            print(f"mode {mode_name!r}: {len(MODES[mode_name].tools)} tools, ~{approx_tokens} schema tokens")
    except Exception as exc:
        print(f"check_print_mode_token_costs: {type(exc).__name__}: {exc}", file=sys.stderr)

    return []


def check_live_scenarios_declare_valid_mode() -> list[str]:
    import tempfile
    from pathlib import Path

    failures: list[str] = []
    try:
        import run as eval_run
        from scenarios import SCENARIOS
        from modes import mode_names

        valid_modes = set(mode_names())
        live_scenarios = [s for s in SCENARIOS if not s.get("inline")]

        if not live_scenarios:
            failures.append("no live (non-inline) scenarios found — cannot check argv construction")

        fake_cfg_path = Path(tempfile.gettempdir()) / "mode-wiring-fake-config.json"

        for scenario in live_scenarios:
            for smoke in (True, False):
                cmd = eval_run.build_live_cmd(scenario, fake_cfg_path, smoke)
                branch = "smoke" if smoke else "live"
                if "--mode" not in cmd:
                    failures.append(
                        f"scenario {scenario['name']!r} ({branch} branch): argv has no '--mode' flag: {cmd}"
                    )
                    continue
                idx = cmd.index("--mode")
                if idx + 1 >= len(cmd):
                    failures.append(f"scenario {scenario['name']!r} ({branch} branch): '--mode' has no value: {cmd}")
                    continue
                mode_value = cmd[idx + 1]
                if mode_value not in valid_modes:
                    failures.append(
                        f"scenario {scenario['name']!r} ({branch} branch): --mode value {mode_value!r} "
                        f"not in modes.mode_names() {sorted(valid_modes)}: {cmd}"
                    )

    except Exception as exc:
        failures.append(f"Exception in check_live_scenarios_declare_valid_mode: {type(exc).__name__}: {exc}")

    return failures


def main() -> int:
    all_failures: list[str] = []

    checks = [
        ("missing-mode-fails-fast", check_missing_mode_fails_fast),
        ("bogus-mode-fails-fast", check_bogus_mode_fails_fast),
        ("per-mode-schemas-exact", check_per_mode_schemas_exact),
        ("dispatch-out-of-mode-blocked", check_dispatch_out_of_mode_blocked),
        ("drift-guard", check_drift_guard),
        ("mode-token-costs", check_print_mode_token_costs),
        ("live-scenarios-declare-valid-mode", check_live_scenarios_declare_valid_mode),
    ]

    for check_name, check_fn in checks:
        try:
            failures = check_fn()
        except Exception as exc:
            failures = [f"{check_name} raised {type(exc).__name__}: {exc}"]

        for failure in failures:
            print(f"FAIL [{check_name}]: {failure}", file=sys.stderr)
            all_failures.append(failure)

    if all_failures:
        return 1

    print(
        "PASS: mode-gating wiring is correct (argv gate, schemas, dispatch gate, "
        "drift guard, live-scenario argv)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
