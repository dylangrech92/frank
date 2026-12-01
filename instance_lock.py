"""Machine-wide single-instance lock for the coding agent.

The backing LLM server has one request slot, so only one agent run may be live
at a time across every process of this user. The lock is an ``flock`` on a fixed
file: the kernel drops it when the holder exits or is killed, so it can never go
stale. ``flock`` attaches to the open file description, so two acquisitions in
one process conflict too (unlike ``lockf`` record locks).

The MCP server takes the lock before spawning the agent subprocess and hands the
open descriptor down (``pass_fds``), so the lock lives exactly as long as either
side is alive. The child adopts the inherited descriptor named by ``ENV_FD``
(see ``adopt``); a CLI launch has no such variable and takes the lock itself.
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

MESSAGE = "Rate Limit: Only 1 instance of coding-agent can be executed at a time. Try again later"
ENV_FD = "CODING_AGENT_LOCK_FD"


class InstanceBusy(RuntimeError):
    """Another coding-agent run holds the machine-wide lock."""

    def __init__(self) -> None:
        super().__init__(MESSAGE)


def _lock_path() -> Path:
    return Path.home() / ".coding_agent" / "instance.lock"


def acquire() -> int:
    """Take the lock without waiting and return the open descriptor.

    Close the descriptor (``os.close``) to release. Raises ``InstanceBusy``
    immediately when another run holds it.
    """
    path = _lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise InstanceBusy() from None
    except BaseException:
        os.close(fd)
        raise
    return fd


def adopt() -> int | None:
    """Take over the descriptor the MCP parent locked, or return None for a CLI launch.

    The variable is consumed so the agent's own subprocesses never see it, and the
    descriptor must be open on the lock file and lock without waiting — true for
    the description the parent holds, false for a hand-exported variable while
    another run is live. The descriptor is made non-inheritable so long-lived
    children (LSP, DAP, shells) cannot keep the lock after this run exits.
    """
    raw = os.environ.pop(ENV_FD, None)
    if raw is None:
        return None
    try:
        fd = int(raw)
        held, lock = os.fstat(fd), _lock_path().stat()
        if (held.st_dev, held.st_ino) != (lock.st_dev, lock.st_ino):
            raise InstanceBusy()
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (ValueError, OSError):
        raise InstanceBusy() from None
    os.set_inheritable(fd, False)
    return fd
