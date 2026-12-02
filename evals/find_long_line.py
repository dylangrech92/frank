"""Dispatch-level check that find never returns a whole minified line (no LLM).

One match inside a minified bundle used to come back as the entire line: in a
measured run a single ``find`` result was 57k tokens, half the context window,
and pushed the turn into compaction. The tool now caps each reported line.

    (a) a match on a 40,000-character line is still reported with its file:line,
        but the result stays under 2,000 characters;
    (b) a match on an ordinary line is reported whole.

Exits 0 on success, 1 on any assertion failure. Runs with the repo root on
``sys.path``; all file work happens inside a temp dir that becomes the project
root via chdir.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def main() -> int:
    from tools import registry
    from tools.registry import dispatch

    registry.activate_mode('code')
    failures: list[str] = []
    original_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix='find-long-line-') as tmp:
        root = Path(tmp)
        (root / 'bundle.min.js').write_text('a' * 20_000 + 'NEEDLE' + 'b' * 20_000 + '\n', encoding='utf-8')
        (root / 'plain.py').write_text('x = 1\nNEEDLE_PLAIN = "kept whole"\n', encoding='utf-8')
        os.chdir(root)
        try:
            long_res = dispatch('find', {'query': 'NEEDLE'})
            plain_res = dispatch('find', {'query': 'NEEDLE_PLAIN'})
        finally:
            os.chdir(original_cwd)

    body = str(long_res.body)
    if long_res.status != 'success' or 'bundle.min.js:1' not in body:
        failures.append(f'the long-line match was not reported: status={long_res.status!r} body={body[:200]!r}')
    if len(body) >= 2_000:
        failures.append(f'a match on a 40,000-character line returned {len(body)} characters')
    if 'NEEDLE_PLAIN = "kept whole"' not in str(plain_res.body):
        failures.append(f'an ordinary line was not reported whole: {str(plain_res.body)[:200]!r}')

    for failure in failures:
        print(f'FAIL: {failure}', file=sys.stderr)
    if failures:
        return 1
    print('PASS: find caps a minified line and reports ordinary lines whole')
    return 0


if __name__ == '__main__':
    sys.exit(main())
