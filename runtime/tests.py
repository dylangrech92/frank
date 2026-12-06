from __future__ import annotations

import os
import re
from pathlib import Path

from runtime.frameworks.cargo_runner import run_cargo
from runtime.frameworks.jest_runner import run_jest
from runtime.frameworks.phpunit_runner import run_phpunit
from runtime.frameworks.pytest_runner import run_pytest

RUNNERS = {
    "pytest": run_pytest,
    "jest": run_jest,
    "phpunit": run_phpunit,
    "cargo": run_cargo,
}
FRAMEWORKS = tuple(RUNNERS)


def detect_framework(
    target_dir: str,
    project_root: str,
    test_runners: dict[str, str] | None = None,
) -> tuple[str | None, str]:
    if test_runners is not None and test_runners:
        rel = os.path.relpath(target_dir, project_root)
        walked = []
        while True:
            walked.append("." if rel in ("", os.sep) else rel)
            if rel in ("", ".", os.sep):
                break
            rel = os.path.dirname(rel)

        for key in walked:
            value = test_runners.get(key)
            if value is None:
                continue
            if value not in FRAMEWORKS:
                return (None, f"config test_runners maps to unknown framework '{value}'")
            return (value, f"configured in test_runners for '{key}'")

    current = os.path.abspath(target_dir)
    project_abs = os.path.abspath(project_root)

    while True:
        for name in ("phpunit.xml", "phpunit.xml.dist"):
            if os.path.isfile(os.path.join(current, name)):
                return ("phpunit", f"found {name} in {current}")

        if os.path.isfile(os.path.join(current, "Cargo.toml")):
            return ("cargo", f"found Cargo.toml in {current}")

        jest_files = (
            "jest.config.js",
            "jest.config.cjs",
            "jest.config.mjs",
        )
        for jf in jest_files:
            path_val = os.path.join(current, jf)
            if os.path.isfile(path_val):
                return ("jest", f"found {jf} in {current}")

        pkg_json = os.path.join(current, "package.json")
        if os.path.isfile(pkg_json):
            try:
                with open(pkg_json, encoding="utf-8") as fh:
                    text_content = fh.read()
            except OSError:
                pass
            else:
                if '"jest"' in text_content:
                    return ("jest", f"found \"jest\" dependency in {pkg_json}")

        pytest_marker_files = (
            "pytest.ini",
            "pyproject.toml",
            "setup.cfg",
            "conftest.py",
        )
        for pmf in pytest_marker_files:
            if os.path.isfile(os.path.join(current, pmf)):
                return ("pytest", f"found {pmf} in {current}")

        tests_dir = os.path.join(current, "tests")
        if os.path.isdir(tests_dir):
            py_files = [
                entry.name
                for entry in Path(tests_dir).iterdir()
                if entry.is_file() and re.search(r"^test_.*\.py$", entry.name)
            ]
            if py_files:
                return ("pytest", f"found test file {py_files[0]} in tests/ directory")

        parent_dir = os.path.dirname(current)
        if parent_dir == current or current == project_abs:
            break
        current = parent_dir

    return (None, "no test framework markers found")


def run_framework(
    framework: str,
    target_dir: str,
    project_root: str,
    pattern: str | None = None,
    timeout: int = 120,
) -> dict:
    runner = RUNNERS.get(framework)
    if runner is None:
        return dict(
            framework=framework,
            degraded=True,
            tests=[],
            summary={"passed": 0, "failed": 0, "skipped": 0, "errors": 0, "total": 0},
            output_tail="",
            note=f"unknown framework '{framework}'",
        )
    try:
        return runner(target_dir, project_root, pattern, timeout)
    except Exception as exc:
        return dict(
            framework=framework,
            degraded=True,
            tests=[],
            summary={"passed": 0, "failed": 0, "skipped": 0, "errors": 0, "total": 0},
            output_tail=f"internal error: {exc}",
            note="internal error",
        )
