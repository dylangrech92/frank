from __future__ import annotations

import os
import shlex
import tempfile
from pathlib import Path
from typing import Any

from runtime.process import run_one_shot
from tools.base import Tool
from tools.result import ToolResult

_INTERPRETER_SUFFIXES: dict[str, str] = {
    'python': '.py',
    'python3': '.py',
    'node': '.js',
    'php': '.php',
    'bash': '.sh',
    'sh': '.sh',
    'rust': '.rs',
}

_COMPILED: dict[str, str] = {
    'rust': 'rustc --edition 2024 -o {binary} {source} && {binary}',
}

_MODULE_PATH_VARS: dict[str, str] = {
    'python': 'PYTHONPATH',
    'python3': 'PYTHONPATH',
    'node': 'NODE_PATH',
}


class VerifyScratch(Tool):
    name = 'verify_scratch'
    description = (
        'Verifies a change end-to-end by running a THROWAWAY snippet against the '
        'real project. The harness itself is never written into the project '
        'tree: your snippet is written to a temporary file OUTSIDE the project '
        'tree and executed with the project root as the working directory, so '
        'imports and relative paths resolve exactly as they would for the real '
        'code; the temp file is deleted afterward. Use this to verify a fix '
        'instead of adding verification/repro code to a production file or '
        'repurposing its `if __name__ == "__main__"` block — doing that '
        "silently breaks the file's real entry point. Caution: the snippet "
        'runs with write access to the project root, so it should not write '
        'into project files. Returns stdout, stderr, and exit_code; a zero '
        "exit code means the snippet's assertions passed. A rust snippet is "
        'compiled with rustc as a standalone program and then run: it can use '
        "the standard library only, not the project's crates or its dependencies."
    )
    action = 'run the verification snippet'
    oversize_hint = 'have the snippet print only the summary/assertions, not full data dumps'
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'snippet': {
                'type': 'string',
                'description': (
                    'The verification code to run. Written to a temporary file '
                    'outside the project tree and executed with the project root '
                    'as the working directory.'
                ),
            },
            'interpreter': {
                'type': 'string',
                'enum': sorted(_INTERPRETER_SUFFIXES),
                'description': (
                    'The command used to execute the temp file. One of: '
                    f'{", ".join(sorted(_INTERPRETER_SUFFIXES))}. Defaults to "python".'
                ),
            },
            'timeout': {
                'type': 'integer',
                'description': 'Maximum seconds to wait for the snippet to finish. Default is 60.',
            },
        },
        'required': ['snippet'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        snippet = kwargs.get('snippet') if isinstance(kwargs.get('snippet'), str) else ''
        interpreter = kwargs.get('interpreter') if isinstance(kwargs.get('interpreter'), str) else ''
        interpreter = interpreter or 'python'
        timeout_raw = kwargs.get('timeout')
        timeout: int = timeout_raw if timeout_raw is not None else 60

        if not snippet:
            return ToolResult.err(
                'snippet is required and must be a non-empty string.',
                code='missing-snippet',
            )

        if interpreter not in _INTERPRETER_SUFFIXES:
            allowed = ', '.join(sorted(_INTERPRETER_SUFFIXES))
            return ToolResult.err(
                f'interpreter {interpreter!r} is not allowed.',
                code='invalid-interpreter',
                hint=f'interpreter must be one of: {allowed}.',
            )

        suffix = _INTERPRETER_SUFFIXES.get(interpreter, '')
        fd, tmp_path = tempfile.mkstemp(suffix=suffix, prefix='verify_scratch_')

        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as fh:
                fh.write(snippet)

            project_root = str(Path.cwd())
            template = _COMPILED.get(interpreter)
            if template is None:
                cmd = f'{interpreter} {shlex.quote(tmp_path)}'
            else:
                cmd = template.format(source=shlex.quote(tmp_path), binary=shlex.quote(tmp_path + '.bin'))
            path_var = _MODULE_PATH_VARS.get(interpreter)
            if path_var is not None:
                quoted_root = shlex.quote(project_root)
                cmd = f'{path_var}={quoted_root}${{{path_var}:+:${path_var}}} {cmd}'
            result = run_one_shot(cmd, project_root, timeout_seconds=timeout)

            if result['timed_out']:
                partial = result['stdout']
                stderr_part = result.get('stderr', '')
                if stderr_part:
                    body = (
                        f'--- stdout ---\n{partial}\n'
                        f'--- stderr ---\n{stderr_part}'
                    )
                else:
                    body = f'--- stdout ---\n{partial}'

                return ToolResult.err(
                    f'Verification snippet was killed after {timeout} seconds.\n\n{body}',
                    code='timeout',
                    hint=f'The snippet ran longer than {timeout}s. Try a shorter timeout or a narrower snippet.',
                )

            stdout_text = result['stdout']
            stderr_text = result.get('stderr', '')
            if stderr_text:
                output = (
                    f'--- stdout ---\n{stdout_text}\n'
                    f'--- stderr ---\n{stderr_text}'
                )
            else:
                output = f'--- stdout ---\n{stdout_text}'

            exit_code = result['exit_code']
            if exit_code not in (0, None):
                return ToolResult.err(
                    f'Verification snippet failed (exit code {exit_code}).\n\n{output}',
                    code='verification-failed',
                    hint="A non-zero exit code means the snippet's assertions did not pass. "
                    'Inspect the stdout/stderr above and fix the underlying issue.',
                    exit_code=exit_code,
                    timed_out=False,
                )

            return ToolResult.ok(
                output,
                exit_code=exit_code,
                timed_out=False,
            )
        finally:
            for leftover in (tmp_path, tmp_path + '.bin'):
                try:
                    os.unlink(leftover)
                except OSError:
                    pass
