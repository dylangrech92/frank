from __future__ import annotations

import os
import pathlib
import threading
import urllib.parse
import urllib.request
from typing import Any

from lsp.client import LSPClient


EXTENSION_LANGUAGES: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".rs": "rust",
    ".php": "php",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
}


_FILE_CHANGE_TYPES: dict[str, int] = {"created": 1, "deleted": 3}


def path_to_uri(path: str) -> str:
    return pathlib.Path(path).resolve().as_uri()


def uri_to_path(uri: str) -> str:
    parts = urllib.parse.urlparse(uri)
    path_component = parts.path
    return urllib.request.url2pathname(path_component)


class LSPUnavailableError(Exception):
    """Raised when a requested language server is not available."""

    pass


class LSPManager:
    def __init__(self, config_servers: dict[str, Any], root_path: str) -> None:
        self._config_servers = config_servers
        self._root_path = os.path.realpath(root_path)
        self._clients: dict[str, LSPClient] = {}
        self._failed: dict[str, str] = {}
        self._command_cache: dict[tuple[str, ...], LSPClient] = {}
        self._open_docs: dict[str, int] = {}
        self._purge_callbacks: list[callable] = []
        self.on_client_start: callable | None = None
        self._spawn_lock = threading.RLock()

        from tools import _sandbox  # pylint: disable=import-outside-toplevel
        _sandbox.subscribe_mutations(self.handle_mutation)

    def language_for_path(self, path: str) -> str | None:
        ext = pathlib.Path(path).suffix.lower()
        return EXTENSION_LANGUAGES.get(ext)

    def get_client(self, language: str, *, spawn: bool = True) -> LSPClient:
        with self._spawn_lock:
            return self._get_client(language, spawn=spawn)

    def _get_client(self, language: str, *, spawn: bool = True) -> LSPClient:
        if language in self._clients:
            return self._clients[language]

        if language in self._failed:
            raise LSPUnavailableError(self._failed[language])

        if not spawn:
            raise LSPUnavailableError(f"server not running for {language}")

        config_entry = self._config_servers.get(language)
        if config_entry is None:
            raise LSPUnavailableError(f"no language server configured for {language}")

        command: list[str] = config_entry["command"]
        cmd_key = tuple(command)

        if cmd_key in self._command_cache:
            shared_client = self._command_cache[cmd_key]

            if language not in self._clients:
                self._clients[language] = shared_client
            return shared_client

        try:
            client = LSPClient(
                command,
                self._root_path,
                name=language,
                initialization_options=config_entry.get("initialization_options"),
                wait_until_quiescent=bool(config_entry.get("wait_until_quiescent", False)),
                settle_seconds=float(config_entry.get("settle_seconds", 0)),
            )
            client.initialize()
        except FileNotFoundError as exc:
            reason = f"server not installed: {command[0]} not found"
            self._failed[language] = reason
            cache_failed_languages: list[str] = []
            for k, v in self._config_servers.items():
                if tuple(v["command"]) == cmd_key:
                    cache_failed_languages.append(k)
            for lang in cache_failed_languages:
                if lang not in self._failed:
                    self._failed[lang] = reason
            raise LSPUnavailableError(reason) from exc
        except Exception as exc:
            reason = f"server failed to start: {exc}"
            self._failed[language] = reason
            cache_failed_languages: list[str] = []
            for k, v in self._config_servers.items():
                if tuple(v["command"]) == cmd_key:
                    cache_failed_languages.append(k)
            for lang in cache_failed_languages:
                if lang not in self._failed:
                    self._failed[lang] = reason
            raise LSPUnavailableError(reason) from exc

        self._clients[language] = client
        self._command_cache[cmd_key] = client

        if self.on_client_start is not None:
            self.on_client_start(client)

        return client

    def detect_languages(self) -> set[str]:
        scanned_extensions: set[str] = set()

        for dirpath, dirnames, _filenames in os.walk(self._root_path):
            dirnames[:] = [
                d for d in dirnames
                if d not in (".git", "node_modules", "__pycache__", ".venv", "venv", "target")
            ]

            real_dirpath = os.path.realpath(dirpath)
            kept: list[str] = []
            for d in dirnames[:]:
                candidate = os.path.join(dirpath, d)
                if os.path.islink(candidate):
                    real_child = os.path.realpath(candidate)
                    if not real_child.startswith(os.path.realpath(self._root_path)):
                        continue
                kept.append(d)
            dirnames[:] = kept

            for fname in _filenames:
                ext = pathlib.Path(fname).suffix.lower()
                if ext:
                    scanned_extensions.add(ext)

        return {
            lang
            for ext, lang in EXTENSION_LANGUAGES.items()
            if ext in scanned_extensions
        }

    def prewarm(self) -> list[str]:
        detected = self.detect_languages()
        statuses: list[str] = []

        for lang in sorted(detected):
            try:
                client = self.get_client(lang)
                cmd = ", ".join(self._config_servers[lang]["command"])
                statuses.append(f"language-server {lang}: running ({cmd})")
            except LSPUnavailableError as exc:
                statuses.append(
                    f"language-server {lang}: unavailable — {exc}"
                )

        return statuses

    def shutdown_all(self) -> None:
        with self._spawn_lock:
            distinct_clients = list(set(self._clients.values()))
            self._clients.clear()
        for client in distinct_clients:
            try:
                client.shutdown()
            except Exception:  # noqa: E722
                pass

    def on_purge(self, callback: callable) -> None:
        self._purge_callbacks.append(callback)

    def ensure_document_open(self, path: str) -> None:
        uri = path_to_uri(path)
        with self._spawn_lock:
            if uri not in self._open_docs:
                self._did_open(path)

    def snapshot_clients(self) -> list[tuple[str, LSPClient]]:
        with self._spawn_lock:
            return list(self._clients.items())

    def _client_for_file(self, path: str) -> LSPClient | None:
        language = self.language_for_path(path)
        if language is None:
            return None

        try:
            return self.get_client(language, spawn=False)
        except LSPUnavailableError:
            return None

    def _did_open(self, path: str) -> None:
        try:
            text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return

        uri = path_to_uri(path)
        language = self.language_for_path(path)  # type: ignore[assignment]

        with self._spawn_lock:
            self._open_docs[uri] = 1
            client = self.get_client(language, spawn=False)
            client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": language,
                        "version": 1,
                        "text": text,
                    }
                },
            )

    def _did_change(self, path: str) -> None:
        uri = path_to_uri(path)
        language = self.language_for_path(path)  # type: ignore[assignment]

        with self._spawn_lock:
            if uri not in self._open_docs:
                self._did_open(path)
                return

            self._open_docs[uri] += 1
            n = self._open_docs[uri]

            try:
                text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
            except OSError:
                return

            client = self.get_client(language, spawn=False)
            client.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": uri, "version": n},
                    "contentChanges": [{"text": text}],
                },
            )

    def _did_save(self, path: str) -> None:
        uri = path_to_uri(path)
        language: str = self.language_for_path(path)  # type: ignore[assignment]

        with self._spawn_lock:
            if uri not in self._open_docs:
                return

            client = self.get_client(language, spawn=False)
            client.save(uri)

    def _did_close(self, path: str) -> None:
        uri = path_to_uri(path)
        language = self.language_for_path(path)  # type: ignore[assignment]

        with self._spawn_lock:
            if uri in self._open_docs:
                del self._open_docs[uri]
                client = self.get_client(language, spawn=False)
                client.notify(
                    "textDocument/didClose",
                    {"textDocument": {"uri": uri}},
                )

        for callback in self._purge_callbacks:
            try:
                callback(uri)
            except Exception:  # noqa: E722
                pass

    def _did_change_watched_file(self, kind: str, path: str) -> None:
        params = {"changes": [{"uri": path_to_uri(path), "type": _FILE_CHANGE_TYPES[kind]}]}
        clients = {id(client): client for _, client in self.snapshot_clients()}
        for client in clients.values():
            client.notify("workspace/didChangeWatchedFiles", params)

    def handle_mutation(self, event: dict) -> None:
        kind = event["kind"]
        path = event["path"]

        try:
            if kind in ("created", "deleted"):
                self._did_change_watched_file(kind, path)

            if kind == "created":
                client = self._client_for_file(path)
                if client is not None:
                    self._did_open(path)
                    self._did_save(path)

            elif kind == "changed":
                client = self._client_for_file(path)
                if client is not None:
                    self._did_change(path)
                    self._did_save(path)

            elif kind == "deleted":
                self._did_close(path)
        except Exception as exc:  # noqa: E722
            import sys
            print(f"lsp-mutation-error: {exc}", file=sys.stderr, flush=True)
