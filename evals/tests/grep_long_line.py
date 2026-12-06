from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


# Bug reported on 2026-12-02: a hit inside a minified bundle returned the whole line, one 57k-token result that forced compaction.
def main() -> int:
    from tools import registry
    from tools.registry import dispatch

    registry.activate_mode('code')
    failures: list[str] = []
    original_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix='grep-long-line-') as tmp:
        root = Path(tmp)
        (root / 'bundle.min.js').write_text('a' * 20_000 + 'NEEDLE' + 'b' * 20_000 + '\n', encoding='utf-8')
        (root / 'plain.py').write_text('x = 1\nNEEDLE_PLAIN = "kept whole"\n', encoding='utf-8')
        os.chdir(root)
        try:
            long_res = dispatch('grep', {'pattern': 'NEEDLE'})
            plain_res = dispatch('grep', {'pattern': 'NEEDLE_PLAIN'})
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
    print('PASS: grep caps a minified line and reports ordinary lines whole')
    return 0


if __name__ == '__main__':
    sys.exit(main())
