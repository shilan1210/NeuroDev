from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.web_search import (
    WebSearchUnavailable,
    browser_search_sources,
    is_safe_web_query,
    search_web,
)


def test_browser_search_sources_preserves_result_order_and_filters_urls():
    message = SimpleNamespace(additional_kwargs={
        "executed_tools": [{
            "type": "browser_search",
            "output": (
                "\u30108\u2020First source\u3011"
                "\u30109\u2020Insecure source\u3011"
                "\u301010\u2020Third source\u3011"
            ),
            "search_results": {
                "results": [
                    {"title": "First source", "url": "https://first.example/page"},
                    {"title": "Insecure source", "url": "http://insecure.example/page"},
                    {"title": "Third source", "url": "https://third.example/page"},
                ],
            },
        }],
    })

    sources = browser_search_sources(message)

    assert [source["url"] for source in sources] == [
        "https://first.example/page",
        "https://third.example/page",
    ]


def test_search_web_returns_distinct_sources_extracted_pages_and_images():
    search = MagicMock()
    search.text.return_value = [
        {
            "title": "Official campus",
            "href": "https://uem.edu.in/contact",
            "body": "Official address and campus details.",
        },
        {
            "title": "Duplicate domain",
            "href": "https://www.uem.edu.in/another-page",
            "body": "Duplicate source.",
        },
        {
            "title": "Another source",
            "href": "https://example.org/campus",
            "body": "Independent address listing.",
        },
    ]
    search.extract.side_effect = lambda url, fmt: {"content": f"Extracted from {url}"}
    search.images.return_value = [
        {
            "title": "Campus building",
            "thumbnail": "https://images.example.org/campus.jpg",
            "url": "https://example.org/campus-photo",
        }
    ]

    with patch("app.web_search.DDGS", return_value=search):
        sources, images = search_web("where is UEM Kolkata campus?")

    assert [source["domain"] for source in sources] == ["uem.edu.in", "example.org"]
    assert sources[0]["content"] == "Extracted from https://uem.edu.in/contact"
    assert len(images) == 1
    assert images[0]["title"] == "Campus building"
    search.images.assert_called_once()


def test_search_web_skips_non_https_and_private_search_urls():
    search = MagicMock()
    search.text.return_value = [
        {"title": "Private", "href": "https://127.0.0.1/private", "body": "internal"},
        {"title": "Insecure", "href": "http://example.org/page", "body": "insecure"},
    ]

    with patch("app.web_search.DDGS", return_value=search):
        sources, images = search_web("explain recursion")

    assert sources == []
    assert images == []
    search.images.assert_not_called()


def test_search_web_falls_back_to_another_backend():
    search = MagicMock()
    search.text.side_effect = [
        RuntimeError("automatic backend unavailable"),
        [{
            "title": "Official campus",
            "href": "https://uem.edu.in/contact",
            "body": "Official address.",
        }],
    ]
    search.extract.return_value = {"content": "Official campus address."}

    with patch("app.web_search.DDGS", return_value=search):
        sources, _ = search_web("UEM campus address")

    assert len(sources) == 1
    assert [call.kwargs["backend"] for call in search.text.call_args_list] == ["auto", "bing"]


def test_search_web_retries_a_simplified_question():
    search = MagicMock()
    search.text.side_effect = [
        [],
        [],
        [],
        [{
            "title": "Official campus",
            "href": "https://uem.edu.in/contact",
            "body": "Official address.",
        }],
    ]
    search.extract.return_value = {"content": "Official campus address."}

    with patch("app.web_search.DDGS", return_value=search):
        sources, _ = search_web("Where is UEM Kolkata campus?")

    assert len(sources) == 1
    assert search.text.call_args.args[0] == "UEM Kolkata campus"


def test_search_web_surfaces_search_provider_failures():
    search = MagicMock()
    search.text.side_effect = RuntimeError("provider unavailable")

    with patch("app.web_search.DDGS", return_value=search):
        with pytest.raises(WebSearchUnavailable, match="Live web search"):
            search_web("current weather")


def test_web_search_does_not_send_code_or_credentials_to_provider():
    assert is_safe_web_query("Where is UEM Kolkata?")
    assert not is_safe_web_query("Fix this: ```python\nAPI_KEY = 'secret'\n```")
    assert not is_safe_web_query("def private_function(): return value")
    assert not is_safe_web_query("my password=private-value")
