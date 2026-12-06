def _neutralize(text: str) -> str:
    return text.replace("</result>", "<\\/result>").replace("<result", "<\\result")


def render_records(results: list[dict[str, object]]) -> str:
    if not results:
        return "No results found."

    blocks: list[str] = []
    for index, r in enumerate(results, start=1):
        title = _neutralize(str(r.get("title") or ""))
        url = str(r.get("url") or "")
        summary = _neutralize(str(r.get("summary") or ""))
        block = (
            f'<result index="{index}">\n'
            f"title: {title}\n"
            f"url: {url}\n"
            f"summary: {summary}\n"
            f"</result>"
        )
        blocks.append(block)

    return "\n".join(blocks)
