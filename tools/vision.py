from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import requests

import session
import vision
from runtime.web import fetch_bytes
from tools.base import Tool
from tools.result import ToolResult

_MAGIC_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)

_URL_SCHEMES = ("http://", "https://")


def _sniff_image_mime(data: bytes) -> str | None:
    for signature, mime in _MAGIC_SIGNATURES:
        if data.startswith(signature):
            return mime
    if len(data) >= 12 and data[0:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _locate(source: str) -> str:
    if source.lower().startswith(_URL_SCHEMES):
        return source
    return str((Path.cwd() / Path(source).expanduser()).resolve())


def _load(location: str) -> bytes | ToolResult:
    if location.lower().startswith(_URL_SCHEMES):
        try:
            return fetch_bytes(location)
        except requests.exceptions.RequestException as exc:
            return ToolResult.err(f"failed to fetch {location}: {exc}", code="web-error")

    path = Path(location)
    if not path.is_file():
        return ToolResult.err(f"{location} does not exist or is not a regular file.", code="not-a-file")
    try:
        return path.read_bytes()
    except OSError as exc:
        return ToolResult.err(f"failed to read {location}: {exc}", code="read-error")


class Vision(Tool):
    """Asks the optional vision provider about an image from a web URL or any file path."""

    name = "vision"
    description = (
        "Ask the vision provider about an image, such as a saved screenshot or "
        "a diagram. The image can be a web URL (http or https), a path relative "
        "to the project root, or an absolute path anywhere. Sends it to the "
        "vision provider in one isolated call and returns its text answer. "
        "Optionally focus the answer with a question; without one, a general "
        "description is returned. Only available when a vision provider is "
        "configured."
    )
    action = "ask the vision provider about the image"
    oversize_hint = "ask a narrower question about a specific part of the image"
    parallel_safe = True
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": (
                    "Where the image is: a web URL (http or https), a path "
                    "relative to the project root, or an absolute path anywhere."
                ),
            },
            "question": {
                "type": "string",
                "description": (
                    "Optional question to focus the answer on. When omitted, a "
                    "general fact-only description is returned instead."
                ),
            },
        },
        "required": ["image_path"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        """Invoked by tools.registry.dispatch when the model calls vision."""
        raw_path = kwargs.get("image_path")
        source = raw_path.strip() if isinstance(raw_path, str) else ""
        if not source:
            return ToolResult.err(
                "image_path is required and must be a non-empty string.",
                code="bad-arguments",
            )

        raw_question = kwargs.get("question")
        question = raw_question if isinstance(raw_question, str) and raw_question.strip() else None

        location = _locate(source)
        data = _load(location)
        if isinstance(data, ToolResult):
            return data

        mime = _sniff_image_mime(data)
        if mime is None:
            return ToolResult.err(
                f"{location} is not a recognised image (checked PNG, JPEG, GIF, "
                "WEBP signatures).",
                code="not-an-image",
            )

        vision_provider = vision.vision_client()
        if vision_provider is None:
            return ToolResult.err(
                "no vision provider is configured (config.json has no 'vision' block).",
                code="vision-not-configured",
            )

        active_session = session.current()
        if active_session is None:
            return ToolResult.err(
                "no active session to bill this call against.",
                code="no-session",
            )

        data_uri = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        description = vision.describe_image(
            active_session, vision_provider, data_uri, f"Image at {location}", question=question
        )
        if description is None:
            return ToolResult.err(
                f"the vision provider returned no usable description for {location}.",
                code="vision-error",
                hint="Retry once; if it keeps failing, the provider itself may be down.",
            )

        return ToolResult.ok(description, image_path=location, mime_type=mime)
