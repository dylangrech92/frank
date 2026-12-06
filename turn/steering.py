from __future__ import annotations


_BLOCKED_STREAK_CAP = 3

_BLOCKED_ROUND_STEER = (
    "The last tool call was blocked because it has already run {n} times this "
    "turn with identical arguments. If you were re-issuing it because the earlier "
    "result is no longer visible, that result was removed from context to save "
    "space — do not repeat the call. Use what you already know, take a different "
    "action, or give your final answer now."
)
