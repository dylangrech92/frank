from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from runtime.cargo_build import CargoBuildError
from runtime.profiling import (
    fmt_bytes,
    fmt_seconds,
    format_streams,
    make_artifact_dir,
    parse_cachegrind,
    parse_heapprofile,
    php_xdebug_status,
    render_top_table,
    run_measured,
    tail_lines,
    which_interpreter,
    write_python_bootstrap,
)
from runtime.profiling.rust import has_custom_allocator, parse_leaks, prepare_program
from tools._sandbox import resolve_existing_file
from tools._snapshot import publish_snapshot_diff, render_mutation_line, snapshot_tree
from tools.base import Tool
from tools.result import ToolResult

_SNIPPET_SUFFIXES: dict[str, str] = {
    'python': '.py',
    'node': '.js',
    'php': '.php',
}


def _render_python_memory(
    result_path: str, top: int,
) -> str | None:
    try:
        with open(result_path, 'r', encoding='utf-8') as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None

    current_bytes = data.get('current_bytes', 0)
    peak_bytes = data.get('peak_bytes', 0)
    top_entries = data.get('top', [])
    target_error = data.get('target_error')

    lines: list[str] = []
    lines.append(f'Current: {fmt_bytes(current_bytes)}, Peak: {fmt_bytes(peak_bytes)}')
    lines.append('')

    rows: list[tuple] = []
    for entry in top_entries:
        file_ = entry.get('file', '')
        line = entry.get('line', 0)
        size = entry.get('size_bytes', 0)
        count = entry.get('count', 0)
        site = f'{file_}:{line}'
        rows.append((
            fmt_bytes(size),
            str(count),
            site,
        ))

    headers = ['size', 'count', 'site']
    table = render_top_table(headers, rows, top, 'sites')
    if table:
        lines.append(table)

    if target_error:
        lines.append('')
        lines.append(f'target raised: {target_error}')

    return '\n'.join(lines)


def _render_node_memory(
    artifact_dir: str, top: int,
) -> str:
    import glob  # noqa: PLC0415 — stdlib, allowed here.

    files = sorted(glob.glob(os.path.join(artifact_dir, '*.heapprofile')))
    if not files:
        return ''

    merged: list[dict] = []
    seen: set[tuple[str, str, int]] = set()
    for path in files:
        try:
            items = parse_heapprofile(path)
        except ValueError:
            continue
        for item in items:
            key = (
                item.get('function', ''),
                item.get('file', ''),
                item.get('line', 0),
            )
            if key not in seen:
                merged.append(item)
                seen.add(key)
            else:
                for existing in merged:
                    if (
                        existing['function'] == item['function']
                        and existing['file'] == item['file']
                        and existing['line'] == item['line']
                    ):
                        existing['self_bytes'] += item['self_bytes']
                        existing['total_bytes'] += item['total_bytes']
                        break

    merged.sort(key=lambda r: r['self_bytes'], reverse=True)

    rows: list[tuple] = []
    for item in merged:
        rows.append((
            fmt_bytes(item.get('self_bytes', 0)),
            fmt_bytes(item.get('total_bytes', 0)),
            item.get('function', '(anonymous)'),
        ))

    headers = ['self_bytes', 'total_bytes', 'function']
    table = render_top_table(headers, rows, top, 'functions')

    lines: list[str] = []
    if table:
        lines.append(table)
    lines.append('')
    lines.append(
        'Note: V8 --heap-prof data is allocation-sampling-based and '
        'approximate, unlike python exact counts.'
    )

    return '\n'.join(lines)


def _render_php_memory(
    artifact_dir: str, top: int,
) -> str:
    import glob  # noqa: PLC0415

    files = sorted(glob.glob(os.path.join(artifact_dir, 'cachegrind.out.*')))
    if not files:
        return ''

    data = parse_cachegrind(files[0])
    events = data.get('events', [])

    memory_event = None
    for event in events:
        if event.lower().startswith('memory'):
            memory_event = event
            break

    if memory_event is None:
        return ''

    rows: list[tuple] = []
    for func in data.get('functions', []):
        name = func.get('function', '(unknown)')
        file_ = func.get('file', '')
        self_cost = func.get('self', {}).get(memory_event, 0)
        inc_cost = func.get('inclusive', {}).get(memory_event, 0)
        calls = func.get('calls', 0)
        label = f'{file_}:{name}' if file_ else name
        rows.append((
            str(calls),
            fmt_bytes(self_cost),
            fmt_bytes(inc_cost),
            label,
        ))

    headers = ['calls', f'self {memory_event}', f'inclusive {memory_event}', 'function']
    return render_top_table(headers, rows, top, 'functions')


def _render_leaks(report: dict, top: int) -> str:
    lines = [f'Physical footprint at exit: {report["footprint"]} (peak {report["peak"]})']
    if not report['leaks']:
        lines.append('No leaks found.')
        return '\n'.join(lines)
    lines.append(f'Leaks: {report["leaks"]} allocations, {fmt_bytes(report["bytes"])}')
    for group in report['groups'][:top]:
        lines += ['', f'{group["count"]} leaked ({group["size"]}) — {group["kind"]}']
        lines += [f'    {function}  {location}' for function, location in group['frames'][:8]]
    if len(report['groups']) > top:
        lines += ['', f'(top {top} of {len(report["groups"])} leak stacks)']
    return '\n'.join(lines)


def _profile_rust(
    root: Path, target: str, snippet: str, args: list[str], top: int, timeout: int,
) -> ToolResult:
    leaks = shutil.which('leaks')
    if leaks is None:
        return ToolResult.err(
            'Rust memory profiling needs the macOS leaks tool, which is not on PATH.',
            code='profiler-unavailable',
            hint='Use profile_command for peak RSS instead.',
        )
    if target:
        try:
            target = str(resolve_existing_file(root, target))
        except ValueError as exc:
            return ToolResult.err(
                str(exc),
                code='missing-target',
                hint='Provide a target path that exists in the project.',
            )
    artifact_dir = make_artifact_dir()
    try:
        try:
            program, cwd = prepare_program(root, target, snippet, artifact_dir)
        except CargoBuildError as exc:
            return ToolResult.err(
                str(exc),
                code='build-failed',
                hint='Fix the build error, or pass the main file of a binary or test target.',
            )
        graph = os.path.join(artifact_dir, 'run.memgraph')
        cmd = 'MallocStackLogging=1 ' + shlex.join(
            [leaks, '--atExit', f'--outputGraph={graph}', '--', program, *args],
        )
        before = snapshot_tree(root)
        result = run_measured(cmd, str(cwd), timeout_seconds=timeout)
        after = snapshot_tree(root)
        mutation_line = ''
        if before is not None and after is not None:
            created, deleted, changed = publish_snapshot_diff(before, after)
            mutation_line = render_mutation_line(root, created, deleted, changed)
        stdout = '\n'.join(
            ln for ln in result.stdout.splitlines() if not ln.startswith('Output graph successfully written')
        )
        stderr = '\n'.join(ln for ln in result.stderr.splitlines() if not ln.startswith('leaks('))

        if result.timed_out or not os.path.isfile(graph):
            lines = [
                f'Profiled program timed out after {timeout} seconds.' if result.timed_out else
                f'leaks wrote no memory graph (exit code {result.exit_code}).',
                f'--- stderr ---\n{tail_lines(stderr)}',
            ]
            if mutation_line:
                lines.append(mutation_line)
            return ToolResult.err(
                '\n'.join(lines),
                code='timeout' if result.timed_out else 'profile-artifact-missing',
                hint='The program must exit on its own for leaks to inspect it.',
            )

        analysis = subprocess.run([leaks, graph], capture_output=True, text=True, timeout=300)
        report = parse_leaks(analysis.stdout)
        if report['leaks'] is None:
            return ToolResult.err(
                f'leaks could not read its memory graph:\n{tail_lines(analysis.stderr or analysis.stdout)}',
                code='profile-result-missing',
                hint='Run the program with profile_command to check it starts and exits cleanly.',
            )
        allocator = has_custom_allocator(program)
        lines = [
            'Language: rust',
            f'Program: {program}',
            f'Working directory: {cwd}',
            f'Wall time: {fmt_seconds(result.wall_s)}',
            '',
        ]
        if allocator:
            lines += [
                'This program sets its own #[global_allocator] (such as mimalloc or '
                'jemalloc). leaks sees only memory allocated through the system '
                'malloc, so the results below miss everything that allocator hands out.',
                '',
            ]
        elif allocator is None:
            lines += ['Could not read the program\'s symbols (nm) to check for a custom global allocator.', '']
        lines += [
            _render_leaks(report, top),
            '',
            'leaks lists memory still allocated but unreachable at exit, not '
            'every allocation; the footprint includes malloc stack logging\'s '
            'own pages.  leaks does not pass on the program\'s exit code, so '
            'read stderr for a panic.',
        ]
        if mutation_line:
            lines += ['', mutation_line]
        lines += ['', format_streams(tail_lines(stdout), tail_lines(stderr))]
        return ToolResult.ok('\n'.join(lines), timed_out=False)
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


class ProfileMemory(Tool):
    name = 'profile_memory'
    description = (
        'Profiles a target script (or snippet) and renders a top-N table of '
        'memory allocations.  Supports python (tracemalloc), node (V8 '
        '--heap-prof), php (Xdebug cachegrind with Memory event) and rust '
        '(macOS leaks).  For rust it reports the memory still allocated but '
        'unreachable when the program exits, grouped by the stack that '
        'allocated it, plus the physical footprint; target and snippet work '
        'as in profile_hotspots.  A NONZERO exit with an artifact present is '
        'still reported as success.'
    )
    action = 'profile the memory usage'
    oversize_hint = 'lower top or focus on a specific allocation site'
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'language': {
                'type': 'string',
                'enum': ['python', 'node', 'php', 'rust'],
                'description': 'The language/runtime to profile.',
            },
            'target': {
                'type': 'string',
                'description': (
                    'Path to the script to profile, relative to the project root or absolute inside it. Exactly '
                    'one of target or snippet must be provided.'
                ),
            },
            'snippet': {
                'type': 'string',
                'description': (
                    'Source code to profile. Written to a temporary file '
                    'outside the project tree. Exactly one of target or '
                    'snippet must be provided.'
                ),
            },
            'args': {
                'type': 'array',
                'items': {'type': 'string'},
                'description': (
                    'Arguments forwarded to the profiled program.'
                ),
            },
            'is_module': {
                'type': 'boolean',
                'description': (
                    'Python only: run target with -m as a module name.'
                ),
            },
            'top': {
                'type': 'integer',
                'description': (
                    'Number of top entries to show. Range 1-50. Default 15.'
                ),
            },
            'timeout': {
                'type': 'integer',
                'description': (
                    'Maximum seconds to wait for the profiled program. '
                    'Default 120.'
                ),
            },
        },
        'required': ['language'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        language_raw = kwargs.get('language')
        language = language_raw if isinstance(language_raw, str) else ''
        target_raw = kwargs.get('target')
        target = target_raw if isinstance(target_raw, str) else ''
        snippet_raw = kwargs.get('snippet')
        snippet = snippet_raw if isinstance(snippet_raw, str) else ''
        args_raw = kwargs.get('args')
        args: list[str] = args_raw if isinstance(args_raw, list) else []
        is_module_raw = kwargs.get('is_module')
        is_module = is_module_raw if isinstance(is_module_raw, bool) else False
        top_raw = kwargs.get('top')
        top: int = top_raw if isinstance(top_raw, int) else 15
        timeout_raw = kwargs.get('timeout')
        timeout: int = timeout_raw if isinstance(timeout_raw, int) else 120

        if language not in ('python', 'node', 'php', 'rust'):
            return ToolResult.err(
                f'language must be one of: python, node, php, rust. Got {language!r}.',
                code='bad-arguments',
                hint='Set language to one of: python, node, php, rust.',
            )

        if not target and not snippet:
            return ToolResult.err(
                'Exactly one of "target" or "snippet" must be provided.',
                code='bad-arguments',
                hint='Provide either a target path or a snippet, but not both.',
            )

        if target and snippet:
            return ToolResult.err(
                'Exactly one of "target" or "snippet" must be provided.',
                code='bad-arguments',
                hint='Provide either a target path or a snippet, but not both.',
            )

        if not (1 <= top <= 50):
            return ToolResult.err(
                f'top must be an integer between 1 and 50. Got {top}.',
                code='bad-arguments',
                hint='Set top to an integer in the range 1..50.',
            )

        if timeout <= 0:
            return ToolResult.err(
                'timeout must be a positive integer.',
                code='bad-arguments',
                hint='Set timeout to a positive integer (seconds).',
            )

        if language != 'python' and is_module:
            return ToolResult.err(
                'is_module is only valid for python.',
                code='bad-arguments',
                hint='Set language to "python" to use is_module.',
            )

        if is_module and snippet:
            return ToolResult.err(
                'is_module is only valid with "target", not "snippet".',
                code='bad-arguments',
                hint='Provide a target path (not a snippet) when is_module is true.',
            )

        root = Path.cwd()

        if language == 'rust':
            return _profile_rust(root, target, snippet, args, top, timeout)

        interpreter = which_interpreter(language)
        if interpreter is None:
            env_key = {
                'python': 'CODING_AGENT_PY_BIN',
                'node': 'CODING_AGENT_NODE_BIN',
                'php': 'CODING_AGENT_PHP_BIN',
            }[language]
            return ToolResult.err(
                f'{language} interpreter not found. Set {env_key} to override.',
                code='interpreter-unavailable',
                hint=f'Set the {env_key} environment variable to point to the interpreter.',
            )

        script_path: str | None = None
        tmp_file: str | None = None

        if target and is_module:
            script_path = target
        elif target:
            try:
                resolved = resolve_existing_file(root, target)
            except ValueError as exc:
                return ToolResult.err(
                    str(exc),
                    code='missing-target',
                    hint='Provide a target path that exists in the project.',
                )
            script_path = str(resolved)
        else:
            suffix = _SNIPPET_SUFFIXES.get(language, '')
            fd, tmp_path = tempfile.mkstemp(suffix=suffix, prefix='profile_memory_')
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as fh:
                    fh.write(snippet)
                script_path = tmp_path
                tmp_file = tmp_path
            except OSError as exc:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                return ToolResult.err(
                    f'Failed to write snippet to temp file: {exc}',
                    code='bad-arguments',
                    hint='The snippet content may be invalid.',
                )

        artifact_dir = make_artifact_dir()

        try:
            before = snapshot_tree(root)

            if language == 'python':
                result_path = os.path.join(artifact_dir, 'memory_result.json')
                config = {
                    'target': script_path,
                    'is_module': is_module,
                    'args': args,
                    'result_path': result_path,
                }
                bootstrap_path = write_python_bootstrap('tracemalloc', config, artifact_dir)
                cmd = shlex.join([interpreter, bootstrap_path])
                artifact_pattern = result_path

            elif language == 'node':
                cmd = shlex.join([
                    interpreter, '--heap-prof', '--heap-prof-dir',
                    artifact_dir, script_path,
                ] + args)
                artifact_pattern = os.path.join(artifact_dir, '*.heapprofile')

            else:
                xdebug_status = php_xdebug_status(interpreter)
                if xdebug_status == 'missing':
                    return ToolResult.err(
                        f'Xdebug is not available for {interpreter}.',
                        code='xdebug-unavailable',
                        hint='Install or enable Xdebug for this PHP binary.',
                    )
                php_args: list[str] = [
                    interpreter,
                    '-dxdebug.mode=profile',
                    f'-dxdebug.output_dir={artifact_dir}',
                    '-dxdebug.use_compression=0',
                    script_path,
                ]
                if xdebug_status == 'available':
                    php_args.insert(1, '-dzend_extension=xdebug')
                cmd = shlex.join(php_args + args)
                artifact_pattern = os.path.join(artifact_dir, 'cachegrind.out.*')

            result = run_measured(cmd, str(root), timeout_seconds=timeout)

            after = snapshot_tree(root)
            mutation_line = ''
            if before is not None and after is not None:
                created, deleted, changed = publish_snapshot_diff(before, after)
                mutation_line = render_mutation_line(root, created, deleted, changed)

            if result.timed_out:
                stderr_tail = tail_lines(result.stderr)
                lines = [
                    f'Profiled program timed out after {timeout} seconds.',
                    'No profile artifact survives a kill — the program must '
                    'terminate on its own for the profiler to write its file.',
                    f'--- stderr ---\n{stderr_tail}',
                ]
                if mutation_line:
                    lines.append(mutation_line)
                return ToolResult.err(
                    '\n'.join(lines),
                    code='timeout',
                    hint='Try a longer timeout or a smaller program.',
                )

            import glob as _glob  # noqa: PLC0415
            if language == 'python':
                has_artifact = True
            elif language == 'node':
                has_artifact = bool(_glob.glob(artifact_pattern))
            else:
                has_artifact = bool(_glob.glob(artifact_pattern))

            if not has_artifact:
                stderr_tail = tail_lines(result.stderr)
                lines = [
                    f'Profile artifact missing. Program exited with code '
                    f'{result.exit_code}.',
                    f'--- stderr ---\n{stderr_tail}',
                    'The program must terminate on its own for the profiler '
                    'to write its file.',
                ]
                if mutation_line:
                    lines.append(mutation_line)
                return ToolResult.err(
                    '\n'.join(lines),
                    code='profile-artifact-missing',
                    hint='Ensure the profiled program terminates normally so the profiler can write its output.',
                )

            lines: list[str] = []
            lines.append(f'Language: {language}')
            lines.append(f'Interpreter: {interpreter}')
            lines.append(f'Wall time: {fmt_seconds(result.wall_s)}')
            lines.append('')

            if language == 'python':
                table = _render_python_memory(artifact_pattern, top)
                if table is None:
                    stderr_tail = tail_lines(result.stderr)
                    lines = [
                        'Failed to read memory profile result.',
                        f'--- stderr ---\n{stderr_tail}',
                    ]
                    if mutation_line:
                        lines.append(mutation_line)
                    return ToolResult.err(
                        '\n'.join(lines),
                        code='profile-result-missing',
                        hint='The tracer produced a result file but it could not be parsed.',
                    )
                lines.append(table)

            elif language == 'node':
                table = _render_node_memory(artifact_dir, top)
                lines.append(table)

            else:
                table = _render_php_memory(artifact_dir, top)
                if not table:
                    stderr_tail = tail_lines(result.stderr)
                    lines = [
                        'Xdebug cachegrind artifact present, but this build '
                        'records no Memory events — only Time/Cache events are '
                        'available.',
                        f'--- stderr ---\n{stderr_tail}',
                    ]
                    if mutation_line:
                        lines.append(mutation_line)
                    return ToolResult.err(
                        '\n'.join(lines),
                        code='profile-artifact-missing',
                        hint='This Xdebug build does not record memory allocation events.',
                    )
                lines.append(table)

            if mutation_line:
                lines.append('')
                lines.append(mutation_line)

            stdout_tail = tail_lines(result.stdout)
            stderr_tail = tail_lines(result.stderr)
            streams = format_streams(stdout_tail, stderr_tail)
            lines.append('')
            lines.append(streams)

            if result.exit_code != 0:
                lines.append('')
                lines.append(
                    f'(exit code {result.exit_code} — this program ran in '
                    f'working directory {root}; programs always run there, a '
                    f'cd into the project is never needed)'
                )

            return ToolResult.ok(
                '\n'.join(lines),
                exit_code=result.exit_code,
                timed_out=False,
            )

        finally:
            try:
                shutil.rmtree(artifact_dir)
            except OSError:
                pass
            if tmp_file is not None:
                try:
                    os.unlink(tmp_file)
                except OSError:
                    pass
