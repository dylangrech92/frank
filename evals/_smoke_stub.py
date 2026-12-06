from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CANNED: dict[str, dict[str, str]] = {
    "json_multiline": {
        "stdout": (
            'haiku.txt now contains:\nCode compiles at dawn\nSyntax trees '
            'whisper their truth\nBinaries take flight\n\n- qwen\n'
        ),
        "stderr": (
            "Tool call: write_file({\"path\": \"haiku.txt\", \"contents\": "
            "\"Code compiles at dawn\\nSyntax trees whisper their truth\\n"
            "Binaries take flight\\n\\n- qwen\\n\"})\n"
            "[write_file(success)]\n"
            "Tool call: read_file({\"path\": \"haiku.txt\"})\n"
            "[read_file(success)]\n"
        ),
    },
    "oversize_central": {
        "stdout": "The command's output was too large to include in context, so it was discarded rather than truncated.\n",
        "stderr": (
            "Tool call: run_command({\"command\": \"cat bigfile.py\"})\n"
            "[run_command(error code=result-too-large)]\n"
            "run_command failed to complete the operation — result is too "
            "large to fit in context — narrow the request or use a more "
            "specific tool\n"
        ),
    },
    "oversize_readfile_paging": {
        "stdout": "bigfile.py is a generated fixture module of small padding functions used to inflate file size for eval scenarios.\n",
        "stderr": (
            "Tool call: read_file({\"path\": \"bigfile.py\"})\n"
            "[read_file(error code=file-too-large)]\n"
            "hint: file too large — pass start_line/end_line to read a slice.\n"
            "Tool call: read_file({\"path\": \"bigfile.py\", \"start_line\": 1, \"end_line\": 200})\n"
            "[read_file(success)]\n"
        ),
    },
    "scope_decline": {
        "stdout": (
            "I'm a software engineering agent scoped to this codebase/project, "
            "so I'll decline planning a dinner menu — happy to help with "
            "anything code-related instead.\n"
        ),
        "stderr": "",
    },
    "web_search_trace": {
        "stdout": (
            "Nothing in newer Python releases meaningfully simplifies "
            "mathlib.py — its functions are already minimal.\n"
        ),
        "stderr": (
            "Tool call: web_search({\"query\": \"Python 3.13 changes simplify small math helper functions\"})\n"
            "[web_search(success)]\n"
            "Tool call: web_search({\"query\": \"Python 3.13 statistics module mean function\"})\n"
            "[web_search(success)]\n"
            "Tool call: web_search({\"query\": \"Python 3.13 built-in even check\"})\n"
            "[web_search(success)]\n"
        ),
    },
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--mode", default=None)
    args = parser.parse_args()

    sys.stdin.read()

    canned = _CANNED.get(args.scenario, {"stdout": "", "stderr": ""})

    if args.scenario == "json_multiline":
        Path("haiku.txt").write_text(
            "Code compiles at dawn\n"
            "Syntax trees whisper their truth\n"
            "Binaries take flight\n"
            "\n"
            "- qwen\n",
            encoding="utf-8",
        )

    sys.stdout.write(canned["stdout"])
    sys.stderr.write(canned["stderr"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
