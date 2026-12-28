from __future__ import annotations

import ipaddress
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import urlparse

from ddgs import DDGS


logger = logging.getLogger(__name__)

MAX_SEARCH_SOURCES = 5
MAX_PAGE_CONTENT = 3000
MAX_SNIPPET_LENGTH = 1000
TEXT_BACKENDS = ("auto", "bing", "google")
IMAGE_BACKENDS = ("auto", "bing")
_QUERY_FILLER_WORDS = {
    "a", "an", "and", "are", "can", "could", "do", "does", "for", "give",
    "how", "in", "is", "it", "me", "of", "on", "please", "tell", "the",
    "to", "what", "where", "which", "who", "you",
}

_VISUAL_QUERY = re.compile(
    r"\b(?:image|images|photo|photos|picture|pictures|look like|"
    r"location|where is|where's|address|campus|landmark|map|"
    r"tourism|tourist|travel)\b",
    re.IGNORECASE,
)
_SECRET_ASSIGNMENT = re.compile(
    r"\b(?:api[_ -]?key|secret|password|passwd|token|authorization|bearer)"
    r"\s*[:=]\s*\S+",
    re.IGNORECASE,
)
_CODE_LIKE = re.compile(
    r"\b(?:def|class|function|const|let|var|import|from|return|select|insert|"
    r"update|delete|create)\b|(?:^|\s)[A-Za-z_]\w*\s*=\s*[^=]",
    re.IGNORECASE,
)


def is_safe_web_query(query: str) -> bool:
    if len(query) > 600 or "\n" in query:
        return False
    if "`" in query or "-----BEGIN " in query:
        return False
    if _SECRET_ASSIGNMENT.search(query):
        return False
    if _CODE_LIKE.search(query):
        return False
    if re.search(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})\b", query):
        return False
    return True


class WebSearchUnavailable(RuntimeError):
    pass


def _https_url(value: Any) -> str | None:
    if not isinstance(value, str):
        return None

    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        return None

    hostname = parsed.hostname.lower().rstrip(".")
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return None
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        return None
    return value


def _domain(url: str) -> str:
    hostname = urlparse(url).hostname or ""
    return hostname.lower().removeprefix("www.")


def _query_variants(query: str) -> list[str]:
    words = re.findall(r"[\w'-]+", query)
    simplified = " ".join(
        word for word in words if word.casefold() not in _QUERY_FILLER_WORDS
    )
    if simplified and simplified.casefold() != query.casefold():
        return [query, simplified]
    return [query]


def browser_search_sources(
    message: Any,
) -> list[dict[str, str]]:
    additional_kwargs = getattr(message, "additional_kwargs", {})
    if not isinstance(additional_kwargs, dict):
        return []
    executed_tools = additional_kwargs.get("executed_tools")
    if not isinstance(executed_tools, list):
        return []

    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for tool in executed_tools:
        if not isinstance(tool, dict):
            continue
        search_results = tool.get("search_results")
        if not isinstance(search_results, dict):
            continue
        results = search_results.get("results")
        if not isinstance(results, list):
            continue

        for result in results:
            if not isinstance(result, dict):
                continue
            url = _https_url(result.get("url"))
            if not url or url in seen_urls:
                continue
            domain = _domain(url)
            if not domain:
                continue
            seen_urls.add(url)
            sources.append(
                {
                    "title": str(result.get("title") or domain)[:300],
                    "url": url,
                    "domain": domain,
                    "snippet": str(result.get("content") or "")[:MAX_SNIPPET_LENGTH],
                }
            )

    return sources


def _extract_page(url: str) -> str:
    domain = _domain(url)
    try:
        result = DDGS(timeout=12).extract(url, fmt="text_plain")
    except Exception:
        logger.warning("Could not extract web search content from %s.", domain, exc_info=True)
        return ""

    content = result.get("content", "")
    if not isinstance(content, str):
        return ""
    return re.sub(r"\s+", " ", content).strip()[:MAX_PAGE_CONTENT]


def search_web(query: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    query = query.strip()
    if not query:
        raise ValueError("A search query is required.")

    search = DDGS(timeout=10)
    results: list[dict[str, Any]] = []
    search_error: Exception | None = None
    for search_query in _query_variants(query):
        for backend in TEXT_BACKENDS:
            try:
                results = search.text(
                    search_query,
                    region="in-en",
                    max_results=10,
                    backend=backend,
                )
            except Exception as exc:
                search_error = exc
                logger.warning("Web text search failed with backend %s.", backend, exc_info=True)
                continue
            if results:
                break
        if results:
            break
    if not results and search_error is not None:
        raise WebSearchUnavailable("Live web search is temporarily unavailable.") from search_error

    sources: list[dict[str, str]] = []
    seen_domains: set[str] = set()
    for result in results:
        url = _https_url(result.get("href"))
        if not url:
            continue
        domain = _domain(url)
        if not domain or domain in seen_domains:
            continue
        seen_domains.add(domain)
        sources.append(
            {
                "title": str(result.get("title") or domain)[:300],
                "url": url,
                "domain": domain,
                "snippet": str(result.get("body") or "")[:MAX_SNIPPET_LENGTH],
                "content": "",
            }
        )
        if len(sources) == MAX_SEARCH_SOURCES:
            break

    if sources:
        with ThreadPoolExecutor(max_workers=min(5, len(sources))) as executor:
            pending = {
                executor.submit(_extract_page, source["url"]): source
                for source in sources
            }
            for future in as_completed(pending):
                pending[future]["content"] = future.result()

    images: list[dict[str, str]] = []
    if _VISUAL_QUERY.search(query):
        try:
            image_results: list[dict[str, Any]] = []
            image_error: Exception | None = None
            for backend in IMAGE_BACKENDS:
                try:
                    image_results = search.images(
                        query,
                        region="in-en",
                        max_results=4,
                        safesearch="moderate",
                        backend=backend,
                    )
                except Exception as exc:
                    image_error = exc
                    logger.warning("Web image search failed with backend %s.", backend, exc_info=True)
                    continue
                if image_results:
                    break
            if not image_results and image_error is not None:
                logger.warning("No web images were available for the question.")
        except Exception:
            logger.exception("Could not retrieve web images for the question.")
        else:
            for result in image_results:
                image_url = _https_url(result.get("thumbnail") or result.get("image"))
                page_url = _https_url(result.get("url"))
                if not image_url or not page_url:
                    continue
                images.append(
                    {
                        "title": str(result.get("title") or "Related image")[:200],
                        "image_url": image_url,
                        "page_url": page_url,
                    }
                )
                if len(images) == 3:
                    break

    return sources, images
