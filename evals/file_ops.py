from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def main() -> int:
    from tools import registry
    from tools.registry import dispatch

    failures: list[str] = []
    registry.activate_mode('code')

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    original_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix='file-ops-eval-') as tmp:
        base = Path(tmp).resolve()
        root = base / 'project'
        root.mkdir()
        os.chdir(root)
        try:
            _run_checks(dispatch, root, check)
            _check_read_outside_root(dispatch, base, check)
        finally:
            os.chdir(original_cwd)

    for f in failures:
        print(f'FAIL: {f}')
    if not failures:
        print('file_ops inline checks passed')
    return 1 if failures else 0


def _run_checks(dispatch, root: Path, check) -> None:  # type: ignore[no-untyped-def]
    res = dispatch('write_file', {
        'path': 'a/b/c.py',
        'contents': '# module c\nprint(1)\n',
    })
    check(res.status == 'success', f'create-new-nested failed: {res.body!r}')
    nested = root / 'a/b/c.py'
    check(
        nested.is_file()
        and nested.read_text(encoding='utf-8') == '# module c\nprint(1)\n',
        'nested create produced wrong content',
    )

    (root / 'owrite.txt').write_text('hello world\n', encoding='utf-8')
    dispatch('read_file', {'path': 'owrite.txt'})
    res = dispatch('write_file', {'path': 'owrite.txt', 'contents': 'overwritten\n'})
    check(res.status == 'success', f'overwrite-after-read failed: {res.body!r}')
    check(
        (root / 'owrite.txt').read_text(encoding='utf-8') == 'overwritten\n',
        'overwrite produced wrong content',
    )

    (root / 'unread_write.txt').write_text('initial content\n', encoding='utf-8')
    res = dispatch('write_file', {'path': 'unread_write.txt', 'contents': 'NEW\n'})
    check(
        res.status == 'error' and res.code == 'not-read-yet',
        f'unread write: expected not-read-yet, got status={res.status!r} code={res.code!r}',
    )

    (root / 'adir').mkdir()
    res = dispatch('write_file', {'path': 'adir', 'contents': 'x'})
    check(
        res.status == 'error' and res.code == 'not-a-file',
        f'dir-target: expected not-a-file, got status={res.status!r} code={res.code!r}',
    )

    (root / 'small_trunc.txt').write_text('tiny\n', encoding='utf-8')
    dispatch('read_file', {'path': 'small_trunc.txt'})
    res = dispatch('write_file', {'path': 'small_trunc.txt', 'contents': ''})
    check(res.status == 'success', f'empty-contents truncate failed: {res.body!r}')
    check(
        (root / 'small_trunc.txt').stat().st_size == 0,
        'empty-contents write did not truncate the file to 0 bytes',
    )

    big_content = 'X' * 5000 + '\n'
    (root / 'big.txt').write_text(big_content, encoding='utf-8')
    dispatch('read_file', {'path': 'big.txt'})

    original_bytes = big_content.encode('utf-8')

    tiny_payload = 'SHORT SNIPPET'
    res = dispatch('write_file', {
        'path': 'big.txt',
        'contents': tiny_payload,
    })
    check(
        res.status == 'error' and res.code == 'destructive-partial-overwrite',
        f'destructive-partial-overwrite guard refused incorrectly: '
        f'status={res.status!r} code={res.code!r} body={res.body!r}',
    )

    actual_after_refusal = (root / 'big.txt').read_bytes()
    check(
        actual_after_refusal == original_bytes,
        (
            'guard refused but wrote anyway: expected '
            f'{len(original_bytes)} bytes on disk, got {len(actual_after_refusal)}; '
            f'head={actual_after_refusal[:40]!r}'
        ),
    )

    legitimate_rewrite = '=' * 5000 + '\n'
    res = dispatch('write_file', {
        'path': 'big.txt',
        'contents': legitimate_rewrite,
    })
    check(
        res.status == 'success',
        f'legitimate full rewrite was blocked: {res.body!r}',
    )

    (root / 'uni_edit.txt').write_text('one\ntwo\nthree\n', encoding='utf-8')
    dispatch('read_file', {'path': 'uni_edit.txt'})
    res = dispatch('edit_file', {
        'path': 'uni_edit.txt',
        'search': 'two',
        'replace': 'TWO',
    })
    check(res.status == 'success', f'unique edit failed: {res.body!r}')
    check(
        (root / 'uni_edit.txt').read_text(encoding='utf-8') == 'one\nTWO\nthree\n',
        'unique edit produced wrong content',
    )

    (root / 'nf_edit.txt').write_text('foo bar baz\n', encoding='utf-8')
    dispatch('read_file', {'path': 'nf_edit.txt'})
    res = dispatch('edit_file', {
        'path': 'nf_edit.txt',
        'search': 'XYZNOTHERE',
        'replace': 'REPLACED',
    })
    check(
        res.status == 'error' and res.code == 'not-found',
        f'edit_file not-found expected, got status={res.status!r} code={res.code!r}',
    )

    (root / 'dup_edit.txt').write_text('aa\nbb\naa\ncc\n', encoding='utf-8')
    dispatch('read_file', {'path': 'dup_edit.txt'})
    before = (root / 'dup_edit.txt').read_bytes()
    res = dispatch('edit_file', {
        'path': 'dup_edit.txt',
        'search': 'aa',
        'replace': 'AA',
    })
    check(
        res.status == 'error' and res.code == 'not-unique',
        f'edit_file not-unique expected, got status={res.status!r} code={res.code!r}',
    )
    after = (root / 'dup_edit.txt').read_bytes()
    check(
        before == after,
        f'not-unique edit mutated the file (before!=after)',
    )

    (root / 'uredit.txt').write_text('abc\n', encoding='utf-8')
    res = dispatch('edit_file', {
        'path': 'uredit.txt',
        'search': 'abc',
        'replace': 'xyz',
    })
    check(
        res.status == 'error' and res.code == 'not-read-yet',
        f'edit_file unread expected not-read-yet, got status={res.status!r} code={res.code!r}',
    )

    (root / 'stale_edit.txt').write_text('p\nq\nr\n', encoding='utf-8')
    dispatch('read_file', {'path': 'stale_edit.txt'})
    (root / 'stale_edit.txt').write_text('p\nq\nr\nEXTRA\n', encoding='utf-8')
    res = dispatch('edit_file', {
        'path': 'stale_edit.txt',
        'search': 'q',
        'replace': 'Q',
    })
    check(
        res.status == 'error' and res.code == 'file-changed-on-disk',
        f'stale edit_file expected file-changed-on-disk, '
        f'got status={res.status!r} code={res.code!r}',
    )
    stale_edit_actual = (root / 'stale_edit.txt').read_bytes()
    check(
        stale_edit_actual == b'p\nq\nr\nEXTRA\n',
        (
            'edit_file refused but still wrote: '
            f'expected b\'p\\nq\\nr\\nEXTRA\\n\', '
            f'got {stale_edit_actual!r}'
        ),
    )
    body_str = str(res.body)
    check(
        'your own last edit' in body_str and 'another process' in body_str,
        (
            f'stale edit_file message did not name both causes: body={body_str!r}; '
            f'gate cannot distinguish a model re-write from an external process, '
            f'so singling out only one would send the model hunting a phantom cause '
            f'instead of simply re-reading.'
        ),
    )

    (root / 'stale_write.txt').write_text('aaa\n', encoding='utf-8')
    dispatch('read_file', {'path': 'stale_write.txt'})
    (root / 'stale_write.txt').write_text('aaa\nbbb\n', encoding='utf-8')
    res = dispatch('write_file', {
        'path': 'stale_write.txt',
        'contents': 'REPLACED\n',
    })
    check(
        res.status == 'error' and res.code == 'file-changed-on-disk',
        f'stale write_file expected file-changed-on-disk, '
        f'got status={res.status!r} code={res.code!r}',
    )
    stale_write_actual = (root / 'stale_write.txt').read_bytes()
    check(
        stale_write_actual == b'aaa\nbbb\n',
        (
            'write_file refused but still wrote: '
            f'expected b\'aaa\\nbbb\\n\', '
            f'got {stale_write_actual!r}'
        ),
    )


def _check_read_outside_root(dispatch, base: Path, check) -> None:  # type: ignore[no-untyped-def]
    outside = base / 'outside.txt'
    outside.write_text('outside the root\n', encoding='utf-8')
    for path in (str(outside), '../outside.txt'):
        res = dispatch('read_file', {'path': path})
        check(
            res.status == 'success' and 'outside the root' in str(res.body),
            f'read_file({path!r}) outside the root failed: '
            f'status={res.status!r} code={res.code!r} body={str(res.body)[:120]!r}',
        )


if __name__ == '__main__':
    sys.exit(main())
