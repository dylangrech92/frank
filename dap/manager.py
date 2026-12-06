from __future__ import annotations

import json
import os
import queue
import re
import subprocess
from pathlib import Path
from typing import Any

from dap.client import DAPClient


_SIZE_SUMMARY = re.compile(r"^size=(\d+)$")
_ELEMENTS_SHOWN = 10


class DebugUnavailableError(Exception):
    """Raised when a debug adapter is not configured or cannot start."""


class DAPManager:
    def __init__(self, config_adapters: dict, root_path: str) -> None:
        self._config_adapters = config_adapters
        self._root = os.path.realpath(root_path)
        self._client: DAPClient | None = None
        self._breakpoints: dict[str, list[dict]] = {}
        self._thread_id: int | None = None
        self._frame_id: int | None = None
        self._frames: list[dict] = []
        self._caps: dict = {}
        self._stop_queue: queue.Queue = queue.Queue()
        self._synthesizers: dict[str, Any] = {}
        self._synthesizers["python"] = self._synthesize_python
        self._synthesizers["php"] = self._synthesize_php
        self._synthesizers["javascript"] = self._synthesize_js
        self._synthesizers["rust"] = self._synthesize_rust
        self._parent_client: DAPClient | None = None
        self._server_proc = None

    @property
    def active(self) -> bool:
        return self._client is not None and self._client.alive

    def set_breakpoint(self, file: str, line: int, condition: str | None = None) -> dict:
        if os.path.isabs(file):
            abspath = os.path.realpath(file)
        else:
            abspath = os.path.realpath(os.path.join(self._root, file))

        bp_data: dict[str, Any] = {"line": line, "condition": condition}

        if abspath not in self._breakpoints:
            self._breakpoints[abspath] = [bp_data]
        else:
            found_idx: int | None = None
            for idx, entry in enumerate(self._breakpoints[abspath]):
                if entry["line"] == line:
                    found_idx = idx
                    break
            if found_idx is not None:
                self._breakpoints[abspath][found_idx] = bp_data
            else:
                self._breakpoints[abspath].append(bp_data)

        verified: bool | None = None
        if self.active:
            verified = self._send_breakpoints_for(abspath)

        return {
            "file": abspath,
            "line": line,
            "condition": condition,
            "verified": verified,
            "active": self.active,
        }

    def clear_breakpoint(self, file: str, line: int | None = None) -> int:
        if os.path.isabs(file):
            abspath = os.path.realpath(file)
        else:
            abspath = os.path.realpath(os.path.join(self._root, file))

        removed = 0

        if line is None:
            removed = len(self._breakpoints.pop(abspath, []))
        else:
            entries = self._breakpoints.get(abspath, [])
            original_count = len(entries)
            new_entries = [e for e in entries if e["line"] != line]
            removed = original_count - len(new_entries)
            if not new_entries:
                self._breakpoints.pop(abspath, None)
            else:
                self._breakpoints[abspath] = new_entries

        if self.active:
            self._send_breakpoints_for(abspath)

        return removed

    def list_breakpoints(self) -> list[dict]:
        result: list[dict] = []
        for abspath, entries in self._breakpoints.items():
            for entry in entries:
                result.append({
                    "file": abspath,
                    "line": entry["line"],
                    "condition": entry.get("condition"),
                })
        return result

    def start(self, target: str | None = None, config: dict | None = None, language: str = "python") -> dict:
        cmd_entry = self._config_adapters.get(language)
        if cmd_entry is None:
            raise DebugUnavailableError(f"debug adapter not configured for {language}")

        if self._client is not None:
            self.stop()

        command = cmd_entry["command"]
        for tok in command:
            if "${" in tok:
                raise DebugUnavailableError(
                    f"debug adapter for {language} is not fully configured (unresolved {tok}); "
                    f"set the required environment variable"
                )
            if os.sep in tok and tok.rsplit(".", 1)[-1] in ("js", "py") and not os.path.exists(tok):
                raise DebugUnavailableError(f"debug adapter script not found for {language}: {tok}")

        if cmd_entry.get("transport") == "tcp":
            return self._start_tcp_session(target, config, language, command)

        launch_config = config if config is not None else self._synthesize(target, language)
        try:
            self._client = DAPClient.spawn_stdio(command, cwd=self._root, name=f"debug-{language}")
        except FileNotFoundError as exc:
            raise DebugUnavailableError(f"debug adapter binary not found: {command[0]}") from exc

        self._client.on_event("stopped", lambda body: self._stop_queue.put(("stopped", body)))
        self._client.on_event("terminated", lambda body: self._stop_queue.put(("terminated", body)))
        self._client.on_event("exited", lambda body: None)

        caps = self._client.request(
            "initialize",
            {
                "clientID": "coding-agent",
                "adapterID": language,
                "linesStartAt1": True,
                "columnsStartAt1": True,
                "pathFormat": "path",
                "supportsRunInTerminalRequest": True,
                "supportsStartDebuggingRequest": True,
            },
            timeout=15.0,
        )
        self._caps = caps

        launch_seq = self._client.send_request_nowait("launch", launch_config)
        self._client.wait_event("initialized", timeout=15.0)
        self._send_all_breakpoints()
        self._client.request("configurationDone", {}, timeout=15.0)
        self._client.get_response(launch_seq, timeout=20.0)

        return self._await_stop(timeout=20.0)

    def control(self, action: str) -> dict:
        mapping = {
            "continue": "continue",
            "step_over": "next",
            "step_into": "stepIn",
            "step_out": "stepOut",
            "pause": "pause",
        }

        if action not in mapping:
            raise ValueError(f"unknown debug action: {action}")

        if not self.active:
            raise DebugUnavailableError("no active debug session")

        self._client.request(mapping[action], {"threadId": self._thread_id}, timeout=15.0)
        return self._await_stop(timeout=20.0)

    def evaluate(self, expression: str) -> dict:
        if not self.active:
            raise DebugUnavailableError("no active debug session")

        body = self._client.request(
            "evaluate",
            {"expression": expression, "frameId": self._frame_id, "context": "repl"},
            timeout=15.0,
        )
        return {
            "result": body.get("result"),
            "type": body.get("type"),
        }

    def variables(self, scope: str | None = None) -> dict:
        if not self.active:
            raise DebugUnavailableError("no active debug session")

        scopes_body = self._client.request(
            "scopes", {"frameId": self._frame_id}, timeout=15.0
        )
        out: dict[str, Any] = {}
        for sc in scopes_body.get("scopes", []):
            name = sc.get("name", "?")
            ref = sc.get("variablesReference", 0)
            if scope is not None and scope.lower() not in name.lower():
                continue
            if not ref:
                out[name] = {}
                continue
            vbody = self._client.request(
                "variables", {"variablesReference": ref}, timeout=15.0
            )
            out[name] = {v.get("name"): self._render_value(v) for v in vbody.get("variables", [])}
        return out

    def _render_value(self, variable: dict) -> Any:
        value = variable.get("value")
        size = _SIZE_SUMMARY.match(str(value))
        reference = variable.get("variablesReference", 0)
        if size is None or not reference:
            return value
        children = self._client.request(
            "variables",
            {"variablesReference": reference, "start": 0, "count": _ELEMENTS_SHOWN},
            timeout=15.0,
        ).get("variables", [])[:_ELEMENTS_SHOWN]
        more = ", ..." if int(size.group(1)) > len(children) else ""
        return f"{value} [{', '.join(str(c.get('value')) for c in children)}{more}]"

    def stack(self) -> list[dict]:
        return [
            {
                "id": f.get("id"),
                "name": f.get("name"),
                "file": (f.get("source") or {}).get("path"),
                "line": f.get("line"),
            }
            for f in self._frames
        ]

    def stop(self) -> dict:
        if self._client is not None:
            try:
                self._client.shutdown()
            finally:
                self._client = None

        if self._parent_client is not None:
            try:
                self._parent_client.shutdown()
            finally:
                self._parent_client = None

        if self._server_proc is not None:
            try:
                if self._server_proc.poll() is None:
                    self._server_proc.terminate()
                    try:
                        self._server_proc.wait(timeout=3)
                    except Exception:
                        self._server_proc.kill()
            finally:
                self._server_proc = None

        self._thread_id = None
        self._frame_id = None
        self._frames = []

        while True:
            try:
                self._stop_queue.get_nowait()
            except queue.Empty:
                break

        return {"state": "terminated"}

    def _synthesize(self, target: str | None, language: str) -> dict:
        syn_fn = self._synthesizers.get(language)
        if syn_fn is None:
            raise DebugUnavailableError(f"no launch-config synthesizer for {language}")
        if target is None:
            raise DebugUnavailableError("debug_start needs a target or a config")
        return syn_fn(target)

    def _synthesize_python(self, target: str) -> dict:
        program = os.path.realpath(os.path.join(self._root, target)) if not os.path.isabs(target) else target
        return {
            "type": "python",
            "request": "launch",
            "program": program,
            "cwd": self._root,
            "console": "internalConsole",
            "justMyCode": False,
            "stopOnEntry": False,
        }

    def _synthesize_php(self, target: str) -> dict:
        program = os.path.realpath(os.path.join(self._root, target)) if not os.path.isabs(target) else target
        return {
            "type": "php",
            "request": "launch",
            "program": program,
            "cwd": self._root,
            "runtimeExecutable": "php",
            "runtimeArgs": [
                "-dxdebug.mode=debug",
                "-dxdebug.start_with_request=yes",
                "-dxdebug.client_host=127.0.0.1",
                "-dxdebug.client_port=9003",
            ],
            "port": 9003,
            "stopOnEntry": False,
            "externalConsole": False,
        }

    def _synthesize_js(self, target: str) -> dict:
        program = os.path.realpath(os.path.join(self._root, target)) if not os.path.isabs(target) else target
        return {
            "type": "pwa-node",
            "request": "launch",
            "name": "coding-agent-node",
            "program": program,
            "cwd": self._root,
            "console": "internalConsole",
            "stopOnEntry": False,
        }

    def _synthesize_rust(self, target: str) -> dict:
        source = Path(self._root, target).resolve()
        package_dir = next((d for d in source.parents if (d / "Cargo.toml").is_file()), None)
        if package_dir is None:
            raise DebugUnavailableError(f"{target} is not inside a Cargo package")

        metadata = json.loads(_cargo(["metadata", "--no-deps", "--format-version", "1"], package_dir))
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
            libraries = [t for t in targets if not {"bin", "test", "bench", "example", "custom-build"} & set(t["kind"])]
            binaries = [t for t in targets if "bin" in t["kind"]]
            if libraries:
                chosen, build = libraries[0], ["test", "--no-run", "--lib"]
            elif len(binaries) == 1:
                chosen, build = binaries[0], ["test", "--no-run", "--bin", binaries[0]["name"]]
            else:
                raise DebugUnavailableError(
                    f"cannot tell which binary's tests cover {target}; pass the binary's main file instead"
                )
            is_test = True

        program = None
        errors: list[str] = []
        full_debug_info = ["--config", "profile.dev.debug=true", "--config", "profile.test.debug=true"]
        for line in _cargo(build + full_debug_info + ["--message-format=json"], package_dir, check=False).splitlines():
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
            raise DebugUnavailableError(f"cargo {' '.join(build)} failed: {detail}")

        sysroot = subprocess.run(
            ["rustc", "--print", "sysroot"], cwd=package_dir, capture_output=True, text=True, check=True
        ).stdout.strip()
        return {
            "type": "lldb-dap",
            "request": "launch",
            "name": "coding-agent-rust",
            "program": program,
            "cwd": str(package_dir),
            "initCommands": [
                f"command script import {sysroot}/lib/rustlib/etc/lldb_lookup.py",
                f"command source -s 0 {sysroot}/lib/rustlib/etc/lldb_commands",
            ],
            "stopOnEntry": False,
        }

    def _start_tcp_session(self, target, config, language, command) -> dict:
        import socket as _socket
        import subprocess as _subprocess
        import time as _time

        with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as _s:
            _s.bind(("127.0.0.1", 0))
            port = _s.getsockname()[1]
        host = "127.0.0.1"

        init_args = {
            "clientID": "coding-agent",
            "adapterID": language,
            "linesStartAt1": True,
            "columnsStartAt1": True,
            "pathFormat": "path",
            "supportsRunInTerminalRequest": True,
            "supportsStartDebuggingRequest": True,
        }

        try:
            self._server_proc = _subprocess.Popen(
                list(command) + [str(port), host],
                stdout=_subprocess.DEVNULL,
                stderr=_subprocess.DEVNULL,
                cwd=self._root,
            )
        except FileNotFoundError as exc:
            raise DebugUnavailableError(f"debug adapter binary not found: {command[0]}") from exc

        deadline = _time.monotonic() + 15.0
        while _time.monotonic() < deadline:
            try:
                with _socket.create_connection((host, port), timeout=0.5):
                    break
            except OSError:
                if self._server_proc.poll() is not None:
                    raise DebugUnavailableError(
                        f"debug adapter server for {language} exited before listening"
                    )
                _time.sleep(0.2)
        else:
            raise DebugUnavailableError(
                f"debug adapter server for {language} did not start listening"
            )

        parent = DAPClient.connect_tcp(host, port, name=f"debug-{language}-parent")
        self._parent_client = parent
        launch_config = config if config is not None else self._synthesize(target, language)

        def _on_start_debugging(args: dict) -> dict:
            child_cfg = args.get("configuration") or {}
            child_req = args.get("request", "launch")
            child = DAPClient.connect_tcp(host, port, name=f"debug-{language}-child")
            child.on_event("stopped", lambda body: self._stop_queue.put(("stopped", body)))
            child.on_event("terminated", lambda body: self._stop_queue.put(("terminated", body)))
            child.on_event("exited", lambda body: None)
            child.request("initialize", init_args, timeout=15.0)
            cseq = child.send_request_nowait(child_req, child_cfg)
            child.wait_event("initialized", timeout=15.0)
            self._client = child
            self._send_all_breakpoints()
            child.request("configurationDone", {}, timeout=15.0)
            child.get_response(cseq, timeout=20.0)
            return {}

        parent.on_reverse_request("startDebugging", _on_start_debugging)

        caps = parent.request("initialize", init_args, timeout=15.0)
        self._caps = caps
        launch_seq = parent.send_request_nowait("launch", launch_config)
        parent.wait_event("initialized", timeout=15.0)
        parent.request("configurationDone", {}, timeout=15.0)
        parent.get_response(launch_seq, timeout=20.0)

        return self._await_stop(timeout=25.0)

    def _send_all_breakpoints(self) -> None:
        for abspath in list(self._breakpoints):
            self._send_breakpoints_for(abspath)

    def _send_breakpoints_for(self, abspath: str) -> bool | None:
        entries = list(self._breakpoints.get(abspath, []))
        bps: list[dict[str, Any]] = []
        for e in entries:
            bp: dict[str, Any] = {"line": e["line"]}
            if e.get("condition"):
                bp["condition"] = e["condition"]
            bps.append(bp)

        body = self._client.request(
            "setBreakpoints",
            {"source": {"path": abspath}, "breakpoints": bps},
            timeout=15.0,
        )
        verified_list = list(body.get("breakpoints", []))
        if not verified_list:
            return None
        last_entry = verified_list[-1]
        return bool(last_entry.get("verified", False))

    def _await_stop(self, timeout: float) -> dict:
        try:
            name, body = self._stop_queue.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("debug adapter produced no stop/termination event")

        if name == "terminated":
            self._thread_id = None
            self._frame_id = None
            self._frames = []
            return {"state": "terminated", "reason": "terminated"}

        tid = body.get("threadId")
        if tid is not None:
            self._thread_id = tid
        st_body = self._client.request(
            "stackTrace",
            {"threadId": self._thread_id, "startFrame": 0, "levels": 20},
            timeout=15.0,
        )
        self._frames = st_body.get("stackFrames", [])
        self._frame_id = self._frames[0].get("id") if self._frames else None

        loc: dict[str, Any] | None = None
        if self._frames:
            top = self._frames[0]
            src = top.get("source") or {}
            loc = {
                "file": src.get("path"),
                "line": top.get("line"),
            }

        return {
            "state": "stopped",
            "reason": body.get("reason"),
            "location": loc,
            "thread_id": self._thread_id,
            "stack": self.stack(),
        }


def _cargo(args: list[str], cwd: Path, check: bool = True) -> str:
    try:
        result = subprocess.run(["cargo", *args], cwd=cwd, capture_output=True, text=True, timeout=600)
    except FileNotFoundError as exc:
        raise DebugUnavailableError("cargo not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise DebugUnavailableError(f"cargo {' '.join(args)} timed out after 600s") from exc
    if check and result.returncode != 0:
        detail = next((ln for ln in result.stderr.splitlines() if ln.startswith("error")), result.stderr.strip())
        raise DebugUnavailableError(f"cargo {' '.join(args)} failed: {detail}")
    return result.stdout
