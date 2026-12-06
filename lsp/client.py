from __future__ import annotations

import itertools
import json
import os
import pathlib
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from jsonrpc import ReaderThread, write_message


TRACE = os.environ.get("CODING_AGENT_LSP_TRACE") == "1"

_SAVE_WORK_GRACE_SECONDS = 1.0


@dataclass
class _Pending:
    """A pending LSP request awaiting a server response."""

    event: threading.Event = field(default_factory=threading.Event, repr=False)
    response: dict[str, Any] | None = None


class LSPClient:
    def __init__(
        self,
        command: list[str],
        root_path: str,
        name: str | None = None,
        initialization_options: dict[str, Any] | None = None,
        wait_until_quiescent: bool = False,
        settle_seconds: float = 0.0,
    ) -> None:
        self.name = name or command[0]
        self._lock = threading.Lock()
        self._pending: dict[int, _Pending] = {}
        self._notifications: dict[str, Callable[[Any], None]] = {}
        self._next_id: itertools.count[int] = itertools.count(1)
        self._initialization_options = initialization_options
        self._wait_until_quiescent = wait_until_quiescent
        self.server_status: dict[str, Any] | None = None
        self._quiescent = threading.Event()
        self._settle_seconds = settle_seconds
        self._work = threading.Condition()
        self._active_work: set[Any] = set()
        self._work_started = 0
        self._work_started_at_save = 0

        self._proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,  # type: ignore[arg-type]
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=root_path,
        )

        root_uri = pathlib.Path(root_path).as_uri()

        def _on_eof() -> None:
            for pending in self._pending.values():
                pending.event.set()
            self._pending.clear()

        def _on_message(msg: dict[str, Any]) -> None:
            if "id" in msg and ("result" in msg or "error" in msg):
                resp_id = int(msg["id"])
                pending = self._pending.pop(resp_id, None)
                if pending is None:
                    print(f"lsp-trace {self.name}: unknown response id={resp_id}", file=sys.stderr, flush=True)
                    return
                pending.response = msg
                pending.event.set()
                return

            if "id" in msg and "method" in msg:
                method = msg["method"]
                params = msg.get("params")
                result: Any = None

                if method == "workspace/configuration":
                    items = params.get("items", []) if params else []
                    if self._initialization_options is not None:
                        result = [dict(self._initialization_options) for _ in items]  # type: ignore[assignment]
                    else:
                        result = [{} for _ in items]  # type: ignore[assignment]
                elif method in ("client/registerCapability", "client/unregisterCapability"):
                    pass
                elif method == "window/workDoneProgress/create":
                    pass
                else:
                    pass

                reply = {
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "result": result,
                }
                try:
                    write_message(self._proc.stdin, reply, self._lock)
                except (BrokenPipeError, OSError):
                    pass
                return

            if msg["method"] == "experimental/serverStatus":
                self._handle_server_status(msg.get("params"))
                return

            if msg["method"] == "$/progress":
                self._handle_progress(msg.get("params"))
                return

            handler = self._notifications.get(msg["method"])
            if handler is not None:
                params = msg.get("params")
                try:
                    handler(params)
                except Exception as exc:
                    print(
                        f"lsp-trace {self.name}: notification handler error: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

        if TRACE:
            original_callback = _on_message

            def tracing_callback(msg: dict[str, Any]) -> None:  # type: ignore[override]
                print(
                    f"lsp-trace {self.name} <- {json.dumps(msg)}",
                    file=sys.stderr,
                    flush=True,
                )
                original_callback(msg)  # type: ignore[operator]

            reader = ReaderThread(self._proc.stdout, tracing_callback, name=f"lsp-{self.name}", on_eof=_on_eof)
        else:
            reader = ReaderThread(self._proc.stdout, _on_message, name=f"lsp-{self.name}", on_eof=_on_eof)

        self._reader = reader
        self._root_path = root_path
        reader.start()

    def _send(
        self, body: dict[str, Any], *, traced: bool = True
    ) -> None:
        if self._proc.poll() is not None:
            raise RuntimeError("server process is dead")

        if TRACE and traced:
            print(
                f"lsp-trace {self.name} -> {json.dumps(body)}",
                file=sys.stderr,
                flush=True,
            )

        try:
            write_message(self._proc.stdin, body, self._lock)
        except (BrokenPipeError, OSError) as exc:
            print(f"lsp-trace {self.name}: write error: {exc}", file=sys.stderr, flush=True)
            raise RuntimeError("server process is dead") from None

    def request(
        self,
        method: str,
        params: Any,
        timeout: float = 10.0,
    ) -> Any:
        if self._wait_until_quiescent and method not in ("initialize", "shutdown"):
            self._quiescent.wait(timeout=120.0)

        req_id = next(self._next_id)
        pending = _Pending()
        self._pending[req_id] = pending

        body: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        }
        try:
            self._send(body)
        except RuntimeError:
            self._pending.pop(req_id, None)
            raise

        fired = pending.event.wait(timeout=timeout)
        if not fired:
            self._pending.pop(req_id, None)
            raise TimeoutError(f"request timed out after {timeout}s: {method} on {self.name}")

        response = pending.response
        if response is None:
            raise RuntimeError(f"No response received for {method} on {self.name}")

        if "error" in response:
            err = response["error"]
            code = err.get("code")
            message = err.get("message", "")
            raise RuntimeError(
                f"LSP error for {method}: code={code}, message={message}"
            )

        return response.get("result")

    def notify(self, method: str, params: Any) -> None:
        body: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }
        try:
            self._send(body)
        except RuntimeError:
            pass

    @property
    def ready(self) -> bool:
        return not self._wait_until_quiescent or self._quiescent.is_set()

    def on_notification(self, method: str, callback: Callable[[Any], None]) -> None:
        self._notifications[method] = callback

    def _handle_server_status(self, params: Any) -> None:
        status = params if isinstance(params, dict) else {}
        self.server_status = status
        if status.get("quiescent"):
            self._quiescent.set()
        else:
            self._quiescent.clear()

    def _handle_progress(self, params: Any) -> None:
        progress = params if isinstance(params, dict) else {}
        kind = (progress.get("value") or {}).get("kind")
        token = progress.get("token")
        with self._work:
            if kind == "begin":
                self._active_work.add(token)
                self._work_started += 1
            elif kind == "end":
                self._active_work.discard(token)
            self._work.notify_all()

    def save(self, uri: str) -> None:
        with self._work:
            self._work_started_at_save = self._work_started
        self.notify("textDocument/didSave", {"textDocument": {"uri": uri}})

    def wait_for_idle(self) -> None:
        if not self._settle_seconds:
            return
        if self._wait_until_quiescent:
            self._quiescent.wait(timeout=self._settle_seconds)
        with self._work:
            self._work.wait_for(lambda: not self._active_work, timeout=self._settle_seconds)

    def settle_after_save(self) -> None:
        if not self._settle_seconds:
            return
        with self._work:
            self._work.wait_for(
                lambda: self._work_started > self._work_started_at_save,
                timeout=_SAVE_WORK_GRACE_SECONDS,
            )
        self.wait_for_idle()

    def initialize(self) -> dict[str, Any]:
        root_uri = pathlib.Path(self._root_path).as_uri()
        base_name = os.path.basename(root_uri.split("://")[1].rstrip("/"))

        params = {  # type: ignore[assignment]
            "processId": os.getpid(),
            "rootUri": root_uri,
            "workspaceFolders": [{"uri": root_uri, "name": base_name}],
            "capabilities": {
                "textDocument": {
                    "publishDiagnostics": {"tagSupport": {"valueSet": [1, 2]}},
                    "hover": {"contentFormat": ["markdown", "plaintext"]},
                    "synchronization": {"didSave": True},
                },
                "workspace": {
                    "configuration": True,
                    "workspaceFolders": True,
                },
                "window": {"workDoneProgress": True},
                "experimental": {"serverStatusNotification": True},
            },
        }

        if self._initialization_options is not None:
            params["initializationOptions"] = self._initialization_options

        result = self.request("initialize", params, timeout=30.0)  # type: ignore[arg-type]
        if result is None:  # type: ignore[unreachable]
            raise RuntimeError("initialize returned null")

        self.server_capabilities = result  # type: ignore[attr-defined]
        self.notify("initialized", {})  # type: ignore[arg-type]
        return result

    def shutdown(self) -> None:
        try:
            self.request("shutdown", None, timeout=5.0)  # type: ignore[arg-type]
        except Exception:  # noqa: E722
            pass

        try:
            self.notify("exit", {})  # type: ignore[arg-type]
        except Exception:  # noqa: E722
            pass

        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:  # pylint: disable=no-member
                self._proc.kill()

    @property
    def alive(self) -> bool:
        return self._proc.poll() is None


__all__ = ["LSPClient"]
