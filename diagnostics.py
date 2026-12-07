import time
import threading
from collections import Counter

from lsp.manager import uri_to_path

_TAG_DEPRECATED = 2

_SUMMARY_FILE_CAP = 3


def _issue_key(uri: str, diagnostic: dict) -> tuple | None:
    severity = diagnostic.get("severity")
    if severity not in (1, 2, None):
        return None
    return (
        uri,
        severity,
        str(diagnostic.get("code", "")),
        diagnostic.get("message", ""),
    )


def _file_path(uri: str) -> str:
    try:
        return uri_to_path(uri)
    except Exception:
        return uri


def _same_problem(a: dict, b: dict) -> bool:
    return (
        a.get("source") != b.get("source")
        and a.get("range") == b.get("range")
        and a.get("severity") == b.get("severity")
        and (a.get("code") == b.get("code") or not a.get("code") or not b.get("code"))
    )


def _drop_repeats(diagnostics: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for diag in diagnostics:
        if not any(_same_problem(diag, other) for other in kept):
            kept.append(diag)
    return kept


def _is_syntax_error(diag: dict) -> bool:
    code = diag.get("code")
    source = diag.get("source")
    return diag.get("severity") in (1, None) and (
        (source == "Pyright" and code is None)
        or (source == "typescript" and isinstance(code, int) and 1000 <= code < 2000)
        or code in ("syntax-error", "P1001")
        or (isinstance(code, str) and code.startswith("css-"))
    )


def _start(diag: dict) -> tuple[int, int]:
    start = diag.get("range", {}).get("start", {})
    return int(start.get("line", 0)), int(start.get("character", 0))


def _first_syntax_error_only(diagnostics: list[dict]) -> list[dict]:
    syntax = [diag for diag in diagnostics if _is_syntax_error(diag)]
    return [min(syntax, key=_start)] if syntax else diagnostics


def _file_counts(uri: str, diagnostics: list[dict]) -> Counter:
    return Counter(key for key in (_issue_key(uri, diag) for diag in diagnostics) if key is not None)


def is_deprecated(diagnostic: dict) -> bool:
    return _TAG_DEPRECATED in (diagnostic.get("tags") or [])


class DiagnosticsStore:
    """Thread-safe store for LSP ``textDocument/publishDiagnostics`` output."""

    def __init__(self) -> None:
        self._diags: dict[str, list] = {}
        self._last_parsed: dict[str, list] = {}
        self._publish_counts: dict[str, int] = {}
        self.condition = threading.Condition()

    def handle_publish(self, params: dict) -> None:
        uri = params["uri"]
        diagnostics = _drop_repeats(params["diagnostics"])

        with self.condition:
            self._diags[uri] = diagnostics
            if not any(_is_syntax_error(diag) for diag in diagnostics):
                self._last_parsed[uri] = diagnostics
            self._publish_counts[uri] = self._publish_counts.get(uri, 0) + 1
            self.condition.notify_all()

    def purge(self, uri: str) -> None:
        with self.condition:
            self._diags.pop(uri, None)
            self._last_parsed.pop(uri, None)
            self._publish_counts.pop(uri, None)
            self.condition.notify_all()

    def snapshot_counts(self, uris: list[str]) -> dict[str, int]:
        with self.condition:
            return {uri: self._publish_counts.get(uri, 0) for uri in uris}

    def wait_for_publish(
        self,
        uris: list[str],
        baseline: dict[str, int],
        deadline_seconds: float = 2.0,
    ) -> bool:
        with self.condition:
            deadline = time.monotonic() + deadline_seconds
            while True:
                ok = True
                for uri in uris:
                    current = self._publish_counts.get(uri, 0)
                    base = baseline.get(uri, 0)
                    if current <= base:
                        ok = False
                        break

                if ok:
                    return True

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False

                self.condition.wait(timeout=remaining)

    def _issue_counts(self) -> Counter:
        counts: Counter = Counter()
        for uri, diags in self._diags.items():
            counts += _file_counts(uri, diags) | _file_counts(uri, self._last_parsed.get(uri, []))
        return counts

    def snapshot_issues(self) -> Counter:
        with self.condition:
            return self._issue_counts()

    def summary(self, baseline: Counter) -> str | None:
        with self.condition:
            remaining = self._issue_counts() - baseline
            if not remaining:
                return None

            errors = 0
            warnings = 0
            deprecated = 0
            files: list[str] = []
            seen_files: set[str] = set()

            for uri, diags in self._diags.items():
                for diag in _first_syntax_error_only(diags):
                    key = _issue_key(uri, diag)
                    if key is None or remaining[key] <= 0:
                        continue
                    remaining[key] -= 1

                    if diag.get("severity") == 2:
                        warnings += 1
                    else:
                        errors += 1

                    if is_deprecated(diag):
                        deprecated += 1

                    path = _file_path(uri)
                    if path not in seen_files:
                        seen_files.add(path)
                        files.append(path)

            parts: list[str] = []

            if errors > 0:
                error_word = "error" if errors == 1 else "errors"
                parts.append(f"{errors} new {error_word}")

            if warnings > 0:
                warning_word = "warning" if warnings == 1 else "warnings"
                parts.append(f"{warnings} new {warning_word}")

            if deprecated > 0:
                parts.append(f"{deprecated} [deprecated]")

            shown = files[:_SUMMARY_FILE_CAP]
            where = ", ".join(shown)
            if len(files) > len(shown):
                where += f" +{len(files) - len(shown)} more"

            return "⚠ " + ", ".join(parts) + f" in {where}"

    def problem_positions(self, uri: str) -> set[tuple[int, int]]:
        with self.condition:
            positions: set[tuple[int, int]] = set()
            for diag in self._diags.get(uri, []):
                if diag.get("severity") not in (1, 2, None):
                    continue
                line, character = _start(diag)
                positions.add((line + 1, character + 1))
            return positions

    def fails_to_parse(self, uri: str) -> bool:
        with self.condition:
            return any(_is_syntax_error(diag) for diag in self._diags.get(uri, []))

    def full(self, file_filter: str | None = None) -> list[tuple[str, dict]]:
        result: list[tuple[str, dict]] = []

        for uri, diags in self._diags.items():
            if file_filter:
                try:
                    path = uri_to_path(uri)
                    if not path.endswith(file_filter):
                        continue
                except Exception:  # noqa: E722
                    continue

            for diag in _first_syntax_error_only(diags):
                result.append((uri, diag))

        result.sort(
            key=lambda item: (
                item[0],
                item[1].get("range", {}).get("start", {}).get("line", 0),
            )
        )
        return result


STORE = DiagnosticsStore()
