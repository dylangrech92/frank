from __future__ import annotations

import glob
import os
import shlex
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PY = shlex.quote(sys.executable)


def _dispatch(name: str, arguments: dict):
    from tools.registry import dispatch

    return dispatch(name, arguments)


def _body_text(result) -> str:
    return result.body if isinstance(result.body, str) else str(result.body)


_PY_HOTSPOTS_SNIPPET = (
    "def hot():\n"
    "    return 1\n"
    "\n"
    "def main():\n"
    "    for _ in range(300):\n"
    "        hot()\n"
    "\n"
    "main()\n"
)

_PY_RANKING_SNIPPET = (
    "import email.parser, json, argparse, decimal\n"
    "\n"
    "def busy():\n"
    "    total = 0\n"
    "    for i in range(2_000_000):\n"
    "        total += i * i\n"
    "    return total\n"
    "\n"
    "busy()\n"
)

_PY_MEMORY_SNIPPET = "data = [('x%0100d' % i) for i in range(50000)]\n"

_TRACE_SNIPPET = (
    "def hot():\n"
    "    return 1\n"
    "\n"
    "def rec(n):\n"
    "    if n <= 0:\n"
    "        return 0\n"
    "    return 1 + rec(n - 1)\n"
    "\n"
    "def main():\n"
    "    for _ in range(1234):\n"
    "        hot()\n"
    "    rec(15)\n"
    "\n"
    "main()\n"
)

_NODE_HOTSPOTS_SNIPPET = (
    "function hot() {\n"
    "  let s = 0;\n"
    "  for (let i = 0; i < 3000000; i++) { s += i; }\n"
    "  return s;\n"
    "}\n"
    "function main() {\n"
    "  for (let i = 0; i < 20; i++) { hot(); }\n"
    "}\n"
    "main();\n"
)

_NODE_MEMORY_SNIPPET = (
    "let data = [];\n"
    "for (let i = 0; i < 200000; i++) {\n"
    "  data.push({ i: i, s: 'x'.repeat(20) });\n"
    "}\n"
    "console.log(data.length);\n"
)

_PHP_HOTSPOTS_SNIPPET = (
    "<?php\n"
    "function hot() {\n"
    "    return 1;\n"
    "}\n"
    "function main() {\n"
    "    for ($i = 0; $i < 300; $i++) {\n"
    "        hot();\n"
    "    }\n"
    "}\n"
    "main();\n"
)


def check_not_in_mode_gate() -> list[str]:
    failures: list[str] = []
    result = _dispatch('profile_command', {'cmd': f'{PY} -c "print(1)"'})
    if result.status != 'error':
        failures.append(f"not-in-mode gate: expected status='error', got {result.status!r}")
    if result.code != 'not-in-mode':
        failures.append(f"not-in-mode gate: expected code='not-in-mode', got {result.code!r}")
    return failures


def check_profile_command_happy() -> list[str]:
    failures: list[str] = []
    result = _dispatch('profile_command', {'cmd': f'{PY} -c "print(42)"'})
    if result.status != 'success':
        failures.append(
            f"profile_command happy: expected success, got {result.status!r} "
            f"code={result.code!r} body={result.body!r}"
        )
        return failures
    body = _body_text(result).lower()
    for expected in ('wall', 'cpu', 'peak rss'):
        if expected not in body:
            failures.append(f"profile_command happy: body missing {expected!r}: {body!r}")
    return failures


def check_profile_command_deny_list() -> list[str]:
    failures: list[str] = []
    result = _dispatch('profile_command', {'cmd': 'rm -rf /'})
    if result.status != 'error':
        failures.append(f"deny-list: expected status='error', got {result.status!r}")
    if result.code != 'destructive-command-blocked':
        failures.append(f"deny-list: expected code='destructive-command-blocked', got {result.code!r}")
    return failures


def check_profile_command_timeout() -> list[str]:
    failures: list[str] = []
    result = _dispatch(
        'profile_command',
        {'cmd': f'{PY} -c "import time; time.sleep(30)"', 'timeout': 1},
    )
    if result.status != 'error':
        failures.append(f"timeout: expected status='error', got {result.status!r}")
    if result.code != 'timeout':
        failures.append(f"timeout: expected code='timeout', got {result.code!r}")
    return failures


def check_profile_hotspots_python() -> list[str]:
    failures: list[str] = []
    result = _dispatch('profile_hotspots', {'language': 'python', 'snippet': _PY_HOTSPOTS_SNIPPET})
    if result.status != 'success':
        failures.append(
            f"profile_hotspots python: expected success, got {result.status!r} "
            f"code={result.code!r} body={result.body!r}"
        )
        return failures
    body = _body_text(result)
    if 'hot' not in body:
        failures.append(f"profile_hotspots python: body missing 'hot': {body!r}")
    if '300' not in body:
        failures.append(f"profile_hotspots python: body missing '300': {body!r}")
    return failures


def check_profile_hotspots_ranking() -> list[str]:
    failures: list[str] = []
    result = _dispatch(
        'profile_hotspots',
        {'language': 'python', 'snippet': _PY_RANKING_SNIPPET, 'top': 3},
    )
    if result.status != 'success':
        return [f"ranking: expected success, got {result.status!r} body={result.body!r}"]
    body = _body_text(result)
    tottimes: list[float] = []
    names: list[str] = []
    for line in body.splitlines():
        cells = line.split()
        if len(cells) >= 4 and cells[0].isdigit():
            tottimes.append(float(cells[1]))
            names.append(cells[3])
    if len(tottimes) != 3:
        failures.append(f"ranking: expected 3 table rows, parsed {len(tottimes)}: {body!r}")
    if not any(n.endswith(':busy') for n in names):
        failures.append(f"ranking: busy() missing from the top-3 table: {names!r}")
    if tottimes != sorted(tottimes, reverse=True):
        failures.append(f"ranking: rows not hottest-first by tottime: {tottimes!r}")
    return failures


def check_profile_memory_python() -> list[str]:
    failures: list[str] = []
    result = _dispatch('profile_memory', {'language': 'python', 'snippet': _PY_MEMORY_SNIPPET})
    if result.status != 'success':
        failures.append(
            f"profile_memory python: expected success, got {result.status!r} "
            f"code={result.code!r} body={result.body!r}"
        )
        return failures
    body = _body_text(result)
    if 'Peak:' not in body:
        failures.append(f"profile_memory python: body missing 'Peak:': {body!r}")
    if 'site' not in body:
        failures.append(f"profile_memory python: body missing a 'site' column: {body!r}")
    return failures


def check_trace_execution() -> list[str]:
    failures: list[str] = []
    result = _dispatch('trace_execution', {'snippet': _TRACE_SNIPPET})
    if result.status != 'success':
        failures.append(
            f"trace_execution: expected success, got {result.status!r} "
            f"code={result.code!r} body={result.body!r}"
        )
        return failures
    body = _body_text(result)
    if '1234' not in body:
        failures.append(f"trace_execution: body missing '1234' call count: {body!r}")
    if 'max stack depth' not in body:
        failures.append(f"trace_execution: body missing 'max stack depth': {body!r}")
    return failures


def check_mutation_truthfulness() -> list[str]:
    from tools import _sandbox

    failures: list[str] = []
    events: list[dict] = []

    def _recorder(event: dict) -> None:
        events.append(event)

    _sandbox.subscribe_mutations(_recorder)
    target = REPO_ROOT / 'perf_contract_out.txt'
    try:
        if target.exists():
            target.unlink()
        cmd = f'{PY} -c "open(\'perf_contract_out.txt\', \'w\').write(\'x\')"'
        result = _dispatch('profile_command', {'cmd': cmd})
        if result.status != 'success':
            failures.append(
                f"mutation truthfulness: expected success, got {result.status!r} "
                f"code={result.code!r} body={result.body!r}"
            )
            return failures
        body = _body_text(result)
        if 'perf_contract_out.txt' not in body:
            failures.append(
                f"mutation truthfulness: body does not name perf_contract_out.txt: {body!r}"
            )
        created = [
            e for e in events
            if e.get('kind') == 'created' and str(e.get('path', '')).endswith('perf_contract_out.txt')
        ]
        if not created:
            failures.append(
                f"mutation truthfulness: no 'created' mutation event for perf_contract_out.txt, "
                f"recorded events: {events!r}"
            )
    finally:
        if _recorder in _sandbox.MUTATION_SUBSCRIBERS:
            _sandbox.MUTATION_SUBSCRIBERS.remove(_recorder)
        if target.exists():
            target.unlink()
    return failures


def check_tempdir_leak() -> list[str]:
    failures: list[str] = []
    tmp_dir = Path(tempfile.gettempdir())
    leaked = sorted(glob.glob(str(tmp_dir / f'perf_profile_{os.getpid()}_*')))
    if leaked:
        failures.append(f"tempdir leak: perf_profile_* entries remained: {leaked}")
    return failures


def check_profile_memory_os_exit() -> list[str]:
    failures: list[str] = []
    result = _dispatch('profile_memory', {'language': 'python', 'snippet': 'import os; os._exit(0)'})
    if result.status != 'error':
        failures.append(f"profile_memory os._exit: expected status='error', got {result.status!r}")
    if result.code != 'profile-result-missing':
        failures.append(
            f"profile_memory os._exit: expected code='profile-result-missing', got {result.code!r}"
        )
    return failures


def check_is_module_passthrough() -> list[str]:
    failures: list[str] = []
    result = _dispatch(
        'profile_hotspots',
        {'language': 'python', 'target': 'this', 'is_module': True},
    )
    if result.status != 'success':
        failures.append(
            f"is_module passthrough: expected success, got {result.status!r} "
            f"code={result.code!r} body={result.body!r}"
        )
    return failures


def check_profile_memory_bad_arguments() -> list[str]:
    failures: list[str] = []

    neither = _dispatch('profile_memory', {'language': 'python'})
    if neither.status != 'error' or neither.code != 'bad-arguments':
        failures.append(
            f"profile_memory neither target nor snippet: expected error code='bad-arguments', "
            f"got status={neither.status!r} code={neither.code!r}"
        )

    both = _dispatch(
        'profile_memory',
        {'language': 'python', 'target': 'a.py', 'snippet': 'x'},
    )
    if both.status != 'error' or both.code != 'bad-arguments':
        failures.append(
            f"profile_memory both target and snippet: expected error code='bad-arguments', "
            f"got status={both.status!r} code={both.code!r}"
        )
    return failures


def check_node_profiling() -> list[str]:
    failures: list[str] = []
    if shutil.which('node') is None:
        print("SKIP node (binary absent)")
        return failures

    hotspots = _dispatch('profile_hotspots', {'language': 'node', 'snippet': _NODE_HOTSPOTS_SNIPPET})
    if hotspots.status != 'success':
        failures.append(
            f"node profile_hotspots: expected success, got {hotspots.status!r} "
            f"code={hotspots.code!r} body={hotspots.body!r}"
        )

    memory = _dispatch('profile_memory', {'language': 'node', 'snippet': _NODE_MEMORY_SNIPPET})
    if memory.status != 'success':
        failures.append(
            f"node profile_memory: expected success, got {memory.status!r} "
            f"code={memory.code!r} body={memory.body!r}"
        )
    else:
        body = _body_text(memory)
        if 'self_bytes' not in body:
            failures.append(f"node profile_memory: body missing 'self_bytes': {body!r}")
    return failures


def check_php_profiling() -> list[str]:
    failures: list[str] = []
    if shutil.which('php') is None:
        print("SKIP php (binary absent)")
        return failures

    from runtime.profiling import php_xdebug_status, which_interpreter

    php_bin = which_interpreter('php')
    status = php_xdebug_status(php_bin) if php_bin else 'missing'

    result = _dispatch('profile_hotspots', {'language': 'php', 'snippet': _PHP_HOTSPOTS_SNIPPET})

    if status == 'missing':
        if result.status != 'error':
            failures.append(f"php xdebug-unavailable: expected status='error', got {result.status!r}")
        if result.code != 'xdebug-unavailable':
            failures.append(
                f"php xdebug-unavailable: expected code='xdebug-unavailable', got {result.code!r}"
            )
    else:
        if result.status != 'success':
            failures.append(
                f"php profile_hotspots: expected success, got {result.status!r} "
                f"code={result.code!r} body={result.body!r}"
            )
        else:
            body = _body_text(result)
            if 'calls' not in body and 'Time' not in body:
                failures.append(
                    f"php profile_hotspots: body missing a 'calls'/'Time' cachegrind column: {body!r}"
                )
    return failures


def main() -> int:
    os.chdir(REPO_ROOT)

    from tools import registry

    all_failures: list[str] = []

    def _run(description: str, check: Callable[[], list[str]]) -> None:
        failures = check()
        if failures:
            print(f"FAIL: {description}", file=sys.stderr)
            for f in failures:
                print(f"  {f}", file=sys.stderr)
            all_failures.extend(failures)
        else:
            print(f"PASS: {description}")

    _run("not-in-mode gate rejects profile_command before any mode is active", check_not_in_mode_gate)
    registry.activate_mode('performance_debug')

    _run("profile_command happy path reports wall/cpu/peak rss", check_profile_command_happy)
    _run("profile_command deny-list blocks a destructive command", check_profile_command_deny_list)
    _run("profile_command timeout reports code='timeout'", check_profile_command_timeout)

    _run("profile_hotspots python reports hot()'s exact 300 calls", check_profile_hotspots_python)
    _run("profile_hotspots python ranks the hottest function first", check_profile_hotspots_ranking)

    _run("profile_memory python reports Peak: + a site table", check_profile_memory_python)

    _run("trace_execution reports 1234 calls + max stack depth", check_trace_execution)

    _run(
        "mutation truthfulness: profile_command names + publishes the file it wrote",
        check_mutation_truthfulness,
    )

    _run("no perf_profile_<pid>_* tempdir leak (checks 1-6)", check_tempdir_leak)

    _run("profile_memory os._exit(0) -> profile-result-missing", check_profile_memory_os_exit)
    _run("profile_hotspots is_module passthrough runs `python -m this`", check_is_module_passthrough)
    _run(
        "profile_memory bad-arguments (missing / conflicting target+snippet)",
        check_profile_memory_bad_arguments,
    )

    _run("node profile_hotspots + profile_memory", check_node_profiling)

    _run("php profile_hotspots (xdebug-aware)", check_php_profiling)

    _run("no perf_profile_<pid>_* tempdir leak (full run)", check_tempdir_leak)

    if all_failures:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
