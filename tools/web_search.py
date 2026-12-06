from __future__ import annotations

import logging
import time
from typing import Any, cast

from runtime.search.fetcher import RateLimitException, fetch_ddg_fallback, fetch_providers
from runtime.search.render import render_records
from runtime.search.router import WEAK_SCORE, load_providers, route_query
from runtime.search.transformers import cap_result_fields
from tools.base import Tool
from tools.result import ToolResult

logger = logging.getLogger(__name__)

_DDG = "ddg"

_PER_PROVIDER = 10

_MAX_RESULTS = 20


def _search_routed(query: str) -> tuple[list[dict[str, object]], list[str], dict[str, object]]:
    try:
        ranked = route_query(query)
        if ranked:
            providers = load_providers()
            provider_dicts = [providers[cast("str", p["name"])] for p in ranked if p["name"] in providers]
            results = fetch_providers(provider_dicts, query, _PER_PROVIDER)
            used = [cast("str", p["name"]) for p in provider_dicts]
            meta: dict[str, object] = {"routing_method": "auto"}

            top_score = cast("float", ranked[0]["score"])
            if top_score < WEAK_SCORE:
                ddg_results = fetch_ddg_fallback(query, _PER_PROVIDER)
                if ddg_results:
                    results = results + ddg_results
                    used.append(_DDG)
                    meta["ddg_supplement"] = True
                    logger.info(
                        "[SEARCH] DDG supplement fired for weak routing score %.4f on query=%r",
                        top_score, query,
                    )

            return results, used, meta
    except RateLimitException:
        raise
    except Exception as e:
        logger.warning("[SEARCH] router error, falling back to DDG: %s", e)

    return fetch_ddg_fallback(query, _PER_PROVIDER), [_DDG], {"routing_method": "fallback"}


class WebSearch(Tool):
    """Multi-provider web search; see the module docstring for the pipeline."""

    name = "web_search"
    description = (
        "Search Wikipedia, GitHub, Stack Overflow, Hacker News, arXiv, Reddit, news and the "
        "wider web; the query is routed to the best sources automatically. Returns titles, "
        "URLs and summaries."
    )
    parallel_safe = True
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Plain natural language search query.",
            },
        },
        "required": ["query"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        raw_query = kwargs.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            return ToolResult.err(
                "query is required and must be a non-empty string.",
                code="bad-arguments",
            )
        query = raw_query.strip()

        t0 = time.time()
        try:
            results, used, meta = _search_routed(query)

            fell_back = False
            if not results and _DDG not in used:
                ddg = fetch_ddg_fallback(query, _PER_PROVIDER)
                if ddg:
                    results, fell_back = ddg, True
                    used.append(_DDG)
        except RateLimitException:
            return ToolResult.err(
                "Web search is rate-limited; please retry shortly.",
                code="rate-limited",
                hint="try again in a moment",
            )

        logger.info(
            "[SEARCH] query=%r providers=%s fetched=%d latency_ms=%d",
            query, used, len(results), int((time.time() - t0) * 1000),
        )

        items: list[dict[str, object]] = [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "summary": r.get("snippet", "") or "",
            }
            for r in results
        ][:_MAX_RESULTS]
        items = cap_result_fields(items)

        extra: dict[str, object] = {"providers": ",".join(used)}
        if fell_back or meta.get("ddg_supplement"):
            extra["fallback"] = _DDG
        if not items:
            return ToolResult.ok(f"No results found for '{query}'.", count=0, **extra)
        return ToolResult.ok(render_records(items), count=len(items), **extra)
