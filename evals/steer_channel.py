from __future__ import annotations

import sys
import tempfile
from pathlib import Path


def main() -> int:
    from compaction import _render_messages_for_summary
    from llm import to_wire_messages
    from session import STEER_PREFIX, Session

    failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix="steer-eval-") as tmp:
        root = Path(tmp)
        session = Session(root, "test-model", "You are a test agent.")
        session.append_user("Fix the parser bug in parser.py.")
        session.append_steer(
            "You produced no answer this turn."
        )
        session_id = session.session_id
        session.close()

        resumed = Session.resume(root, "test-model", "You are a test agent.", session_id)
        try:
            msgs = resumed._messages
            user_msg = next((m for m in msgs if m.get("content", "").startswith("Fix the")), None)
            steer_msg = next((m for m in msgs if m.get("steer")), None)

            if steer_msg is None:
                failures.append("no message carries the steer flag after round-trip")
            else:
                if steer_msg.get("role") != "user":
                    failures.append(f"steer role is {steer_msg.get('role')!r}, expected 'user'")
                if not str(steer_msg.get("content", "")).startswith(STEER_PREFIX):
                    failures.append(
                        f"steer content lacks the STEER_PREFIX marker: "
                        f"{steer_msg.get('content')!r}"
                    )
                if steer_msg.get("steer") is not True:
                    failures.append("steer flag did not survive the transcript round-trip")

            if user_msg is None:
                failures.append("plain user message missing after round-trip")
            else:
                if "steer" in user_msg:
                    failures.append("plain user message wrongly carries a steer flag")
                if user_msg.get("content", "").startswith(STEER_PREFIX):
                    failures.append("plain user message wrongly carries the STEER_PREFIX marker")

            wire = to_wire_messages(resumed.assemble_context())
            if any("steer" in m for m in wire):
                failures.append("wire payload still carries a steer key")
            wire_steer = next(
                (m for m in wire if str(m.get("content", "")).startswith(STEER_PREFIX)), None
            )
            if wire_steer is None:
                failures.append("wire payload lost the STEER_PREFIX-marked steer content")

            rendered = _render_messages_for_summary(resumed._messages)
            if "harness: " + STEER_PREFIX + "You produced no answer" not in rendered:
                failures.append(
                    "summarizer serialization did not label the steer as 'harness'"
                )
            if "user: Fix the parser bug" not in rendered:
                failures.append(
                    "summarizer serialization did not label the plain message as 'user'"
                )
        finally:
            resumed.close()

    for f in failures:
        print(f"FAIL: {f}")
    if not failures:
        print("steer_channel inline checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
