from __future__ import annotations

import sys


def _diag(line: int, msg: str, severity: int | None = 1, tags: list[int] | None = None) -> dict:
    diagnostic: dict = {
        'severity': severity,
        'message': msg,
        'range': {
            'start': {'line': line, 'character': 0},
            'end': {'line': line, 'character': 1},
        },
    }
    if tags:
        diagnostic['tags'] = tags
    return diagnostic


EDITED = 'file:///project/tests/Feature/ContactTest.php'


def _noisy_store(store_cls):
    store = store_cls()
    for n in range(10):
        store.handle_publish({
            'uri': f'file:///project/app/Untouched{n}.php',
            'diagnostics': [_diag(1, "Undefined type 'Foo'"), _diag(2, "Undefined method 'bar'")],
        })
    store.handle_publish({'uri': EDITED, 'diagnostics': []})
    return store


# Bug reported on 2026-08-03: after a clean write the harness appended the project-wide diagnostic total to the result and the model chased errors it had not caused.
def main() -> int:
    from diagnostics import DiagnosticsStore

    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    store = _noisy_store(DiagnosticsStore)
    baseline = store.snapshot_issues()
    store.handle_publish({'uri': EDITED, 'diagnostics': []})
    out = store.summary(baseline)
    check(
        out is None,
        f'a clean edit against 20 pre-existing errors must append nothing, got {out!r}',
    )

    store = _noisy_store(DiagnosticsStore)
    baseline = store.snapshot_issues()
    store.handle_publish({'uri': EDITED, 'diagnostics': [_diag(11, "Undefined variable '$reponse'")]})
    out = str(store.summary(baseline))
    check('1 new error' in out, f'the 1 new error must be counted alone, got {out!r}')
    check('ContactTest.php' in out, f'the offending file must be named, got {out!r}')
    check('Untouched' not in out, f'a file the round did not break must not be named, got {out!r}')

    store = _noisy_store(DiagnosticsStore)
    baseline = store.snapshot_issues()
    store.handle_publish({
        'uri': 'file:///project/app/Untouched3.php',
        'diagnostics': [_diag(1, "Undefined type 'Foo'"), _diag(2, "Undefined method 'bar'"),
                        _diag(9, 'Call to undefined method contactForm()')],
    })
    out = str(store.summary(baseline))
    check('1 new error' in out, f'breakage in an unedited file must surface, got {out!r}')
    check('Untouched3.php' in out, f'the broken unedited file must be named, got {out!r}')

    store = DiagnosticsStore()
    store.handle_publish({'uri': EDITED, 'diagnostics': [_diag(40, 'pre-existing A'),
                                                        _diag(50, 'pre-existing B')]})
    baseline = store.snapshot_issues()
    store.handle_publish({'uri': EDITED, 'diagnostics': [_diag(42, 'pre-existing A'),
                                                        _diag(52, 'pre-existing B')]})
    out = store.summary(baseline)
    check(out is None, f'a pre-existing diagnostic that merely shifted line is not new, got {out!r}')

    store.handle_publish({'uri': EDITED, 'diagnostics': [_diag(42, 'pre-existing A'),
                                                        _diag(52, 'pre-existing B'),
                                                        _diag(60, 'pre-existing A')]})
    out = str(store.summary(baseline))
    check('1 new error' in out, f'a genuinely added duplicate message must count, got {out!r}')

    store = DiagnosticsStore()
    baseline = store.snapshot_issues()
    store.handle_publish({'uri': 'file:///project/a.php', 'diagnostics': [
        _diag(1, 'boom', severity=None), _diag(2, 'careful', severity=2),
        _diag(3, 'old api', tags=[2])]})
    out = str(store.summary(baseline))
    check('2 new errors' in out, f'a missing severity counts as an error, got {out!r}')
    check('1 new warning' in out, f'severity 2 counts as a warning, got {out!r}')
    check('[deprecated]' in out, f'the deprecated tag must surface, got {out!r}')

    store = DiagnosticsStore()
    baseline = store.snapshot_issues()
    for n in range(6):
        store.handle_publish({'uri': f'file:///project/f{n}.php', 'diagnostics': [_diag(1, f'e{n}')]})
    out = str(store.summary(baseline))
    check('+3 more' in out, f'the file list must cap at 3 with a +N more tail, got {out!r}')

    store = DiagnosticsStore()
    baseline = store.snapshot_issues()
    store.handle_publish({'uri': 'file:///project/a.php', 'diagnostics': [
        _diag(1, 'fyi', severity=3), _diag(2, 'hint', severity=4)]})
    out = store.summary(baseline)
    check(out is None, f'severities 3 and 4 must never reach a summary, got {out!r}')

    for failure in failures:
        print(f'FAIL: {failure}', file=sys.stderr)
    print(f'diagnostics_delta: {len(failures)} failure(s)')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
