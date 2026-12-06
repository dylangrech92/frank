from __future__ import annotations

import json
import subprocess
from pathlib import Path

_NOT_A_LIBRARY = frozenset({"bin", "test", "bench", "example", "custom-build"})
_DEBUG_FLAGS = ["--config", "profile.dev.debug=true", "--config", "profile.test.debug=true"]
_RELEASE_FLAGS = [
    "--release",
    "--config", 'profile.release.debug="line-tables-only"',
    "--config", 'profile.release.split-debuginfo="packed"',
]


class CargoBuildError(Exception):
    """Raised when cargo cannot produce an executable for a Rust source file."""


def cargo(args: list[str], cwd: Path, check: bool = True) -> str:
    try:
        result = subprocess.run(["cargo", *args], cwd=cwd, capture_output=True, text=True, timeout=600)
    except FileNotFoundError as exc:
        raise CargoBuildError("cargo not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise CargoBuildError(f"cargo {' '.join(args)} timed out after 600s") from exc
    if check and result.returncode != 0:
        detail = next((ln for ln in result.stderr.splitlines() if ln.startswith("error")), result.stderr.strip())
        raise CargoBuildError(f"cargo {' '.join(args)} failed: {detail}")
    return result.stdout


def build_executable(root: str | Path, target: str, release: bool) -> tuple[str, Path]:
    source = Path(root, target).resolve()
    package_dir = next((d for d in source.parents if (d / "Cargo.toml").is_file()), None)
    if package_dir is None:
        raise CargoBuildError(f"{target} is not inside a Cargo package")

    metadata = json.loads(cargo(["metadata", "--no-deps", "--format-version", "1"], package_dir))
    manifest = package_dir / "Cargo.toml"
    package = next(p for p in metadata["packages"] if Path(p["manifest_path"]).resolve() == manifest)
    targets = package["targets"]
    chosen = next(
        (t for t in targets if Path(t["src_path"]).resolve() == source and {"bin", "test"} & set(t["kind"])),
        None,
    )
    if chosen is not None and "bin" in chosen["kind"]:
        build, is_test = ["build", "--bin", chosen["name"]], False
    elif chosen is not None:
        build, is_test = ["test", "--no-run", "--test", chosen["name"]], True
    else:
        libraries = [t for t in targets if not _NOT_A_LIBRARY & set(t["kind"])]
        binaries = [t for t in targets if "bin" in t["kind"]]
        if libraries:
            chosen, build = libraries[0], ["test", "--no-run", "--lib"]
        elif len(binaries) == 1:
            chosen, build = binaries[0], ["test", "--no-run", "--bin", binaries[0]["name"]]
        else:
            raise CargoBuildError(
                f"cannot tell which binary's tests cover {target}; pass the binary's main file instead"
            )
        is_test = True

    program = None
    errors: list[str] = []
    flags = _RELEASE_FLAGS if release else _DEBUG_FLAGS
    for line in cargo(build + flags + ["--message-format=json"], package_dir, check=False).splitlines():
        message = json.loads(line) if line.startswith("{") else {}
        if message.get("reason") == "compiler-message" and message["message"].get("level") == "error":
            errors.append(message["message"].get("rendered") or message["message"].get("message", ""))
        elif (
            message.get("reason") == "compiler-artifact"
            and message.get("executable")
            and message["target"]["name"] == chosen["name"]
            and message["profile"]["test"] == is_test
        ):
            program = message["executable"]
    if program is None:
        detail = errors[0] if errors else "no executable was produced"
        raise CargoBuildError(f"cargo {' '.join(build)} failed: {detail}")
    return program, package_dir
