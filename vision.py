from __future__ import annotations

import sys

import ui
from llm import LLMClient
from session import Session

DESCRIBE_PROMPT = (
    "You are describing an image for a coding agent that cannot see images. "
    "Report only what is actually visible, as fact. Never speculate about "
    "intent, about what is off-screen, or about what the image is supposed "
    "to look like. Cover, in this order: every piece of visible text "
    "(verbatim wherever it is legible); the layout structure (regions, "
    "navigation, forms, tables, buttons and the order they appear in); "
    "colours and styling anomalies (overlapping or clipped elements, "
    "unreadable contrast, broken alignment, unstyled content); any error "
    "message, warning, dialog, modal or overlay, quoted exactly; and "
    "anything still loading, empty, or rendered broken (spinners, "
    "skeletons, missing-image placeholders). If the image is blank or shows "
    "only an error, say exactly that and nothing more."
)


def vision_client() -> LLMClient | None:
    import os

    from config import load as config_load

    try:
        cfg = config_load(os.environ.get("CODING_AGENT_CONFIG", "config.json"))
    except (OSError, ValueError):
        return None
    if cfg.vision is None:
        return None
    return LLMClient(cfg.vision)


def describe_image(
    session: Session,
    client: LLMClient,
    data_uri: str,
    label: str,
    question: str | None = None,
) -> str | None:
    ask = f"{label}. {question}" if question else f"{label}. Describe this image."
    request = [
        {"role": "system", "content": DESCRIBE_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": ask},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
    ]
    try:
        response = client.chat(request, None)
    except Exception as exc:
        print(
            ui.telemetry(f"vision: describe call failed ({type(exc).__name__}: {exc})"),
            file=sys.stderr,
        )
        return None

    session.record_llm_call(response.prompt_tokens, response.completion_tokens, 0)

    description = (response.text or "").strip()
    if not description:
        print(
            ui.telemetry("vision: describe call returned an empty description"),
            file=sys.stderr,
        )
        return None
    return description
