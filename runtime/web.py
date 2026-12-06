from __future__ import annotations

import requests


_HEADERS: dict[str, str] = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _get(url: str, timeout: float) -> requests.Response:
    with requests.Session() as session:
        session.headers.update(_HEADERS)
        response = session.get(
            url,
            timeout=timeout,
            allow_redirects=True,
            verify=True,
        )
    response.raise_for_status()
    return response


def fetch_page(url: str, timeout: float = 15.0) -> tuple[str, str]:
    response = _get(url, timeout)

    content_type = ""
    if "content-type" in response.headers:
        content_type = response.headers["content-type"].lower().split(";")[0].strip()

    return (response.text, content_type)


def fetch_bytes(url: str, timeout: float = 15.0) -> bytes:
    return _get(url, timeout).content
