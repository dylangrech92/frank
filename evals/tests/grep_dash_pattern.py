from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


# Bug reported on 2026-08-02: a search pattern starting with a dash was parsed as a ripgrep flag and the run concluded the harness was broken.
def main() -> int:
    from tools import registry
    from tools.registry import dispatch

    failures: list[str] = []

    registry.activate_mode('code')

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    original_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix='grep-dash-eval-') as tmp:
        root = Path(tmp)
        os.chdir(root)
        try:
            _run_checks(dispatch, root, check)
        finally:
            os.chdir(original_cwd)

    for failure in failures:
        print(f'FAIL: {failure}', file=sys.stderr)
    print(f'grep_dash_pattern: {len(failures)} failure(s)')
    return 1 if failures else 0


def _run_checks(dispatch, root: Path, check) -> None:
    (root / 'build.sh').write_text(
        'run --disable-voice here\ncc -Wall main.c\nplain line\n', encoding='utf-8'
    )
    (root / 'notes.md').write_text('plain prose\n', encoding='utf-8')

    for pattern, expected in (('--disable-voice', 'build.sh:1'), ('-Wall', 'build.sh:2')):
        res = dispatch('grep', {'pattern': pattern})
        check(
            res.status == 'success' and expected in str(res.body),
            f'pattern {pattern!r} must match {expected}, '
            f'got status={res.status!r} code={res.code!r} body={str(res.body)[:120]!r}',
        )

    odd = root / '-tmpdir'
    odd.mkdir()
    (odd / 'x.txt').write_text('needle here\n', encoding='utf-8')
    res = dispatch('grep', {'pattern': 'needle', 'path': '-tmpdir'})
    check(
        res.status == 'success' and 'x.txt' in str(res.body),
        f'dash-leading path must be searched, got status={res.status!r} code={res.code!r}',
    )

    res = dispatch('grep', {'pattern': 'plain line'})
    check(
        res.status == 'success' and 'build.sh:3' in str(res.body),
        f'plain pattern regressed: status={res.status!r} body={str(res.body)[:120]!r}',
    )
    res = dispatch('grep', {'pattern': 'nothingmatchesthis'})
    check(
        res.status == 'success' and res.meta.get('match_count') == 0,
        f'a genuine no-match must stay success/0, got status={res.status!r} meta={res.meta!r}',
    )

    res = dispatch('grep', {'pattern': 'disable-voice|Wall|needle'})
    body = str(res.body)
    check(
        res.status == 'success' and res.meta.get('match_count') == 3
        and all(s in body for s in ('build.sh:1', 'build.sh:2', 'x.txt:1')),
        f'alternation must find all three terms, got meta={res.meta!r} body={body[:200]!r}',
    )

    res = dispatch('grep', {'pattern': 'plain', 'glob': '*.md'})
    body = str(res.body)
    check(
        res.status == 'success' and 'notes.md:1' in body and 'build.sh' not in body,
        f'glob *.md must search notes.md only, got body={body[:200]!r}',
    )
    res = dispatch('grep', {'pattern': 'plain', 'path': 'build.sh'})
    body = str(res.body)
    check(
        res.status == 'success' and body.strip() == f"{(root / 'build.sh').resolve()}:3:plain line",
        f'file-path scope must report build.sh:3 with its path, got body={body[:200]!r}',
    )

    (root / '.github').mkdir()
    (root / '.github' / 'ci.yml').write_text('image: hiddenmarker\n', encoding='utf-8')
    (root / '.git').mkdir()
    (root / '.git' / 'config').write_text('hiddenmarker in git\n', encoding='utf-8')
    res = dispatch('grep', {'pattern': 'hiddenmarker'})
    body = str(res.body)
    check(
        res.status == 'success' and '.github/ci.yml:1' in body and '.git/' not in body,
        f'.github must be searched and .git skipped, got body={body[:200]!r}',
    )

    res = dispatch('grep', {'pattern': 'foo('})
    check(
        res.status == 'error' and res.code == 'search-failed' and 'regex' in str(res.body).lower(),
        f'invalid regex must be search-failed with rg\'s parse error, '
        f'got status={res.status!r} code={res.code!r} body={str(res.body)[:160]!r}',
    )


if __name__ == '__main__':
    raise SystemExit(main())
