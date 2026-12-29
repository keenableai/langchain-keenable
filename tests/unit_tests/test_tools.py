"""Unit tests for the Keenable tools (mocked HTTP, no network)."""

import asyncio
import json
import traceback
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from langchain_core.tools import ToolException

from langchain_keenable import KeenableFetch, KeenableSearch, KeenableSearchInput
from langchain_keenable.tools import _resolve_base_url

_FAKE_RESULTS = [
    {
        "title": "TypeScript Best Practices 2026",
        "url": "https://example.com/ts-best-practices",
        "snippet": "A comprehensive guide to modern TypeScript.",
        "published_at": "2026-01-15T10:30:00Z",
        "acquired_at": "2026-01-16T08:12:34Z",
    },
    {
        "title": "Second result",
        "url": "https://example.com/second",
        "snippet": "Another result.",
        "published_at": "2026-01-10T00:00:00Z",
        "acquired_at": "2026-01-11T00:00:00Z",
    },
]

_FAKE_PAGE = {
    "url": "https://example.com/article",
    "title": "An Article",
    "content": "# An Article\n\nBody text.",
    "description": "An example article.",
    "author": "Jane Doe",
    "published_at": "2026-01-15T10:30:00Z",
}


Reply = httpx.Response | Exception


def _ok_response(payload: Any) -> httpx.Response:
    return httpx.Response(200, json=payload)


def _error_response(
    status: int, payload: Any, headers: dict[str, str] | None = None
) -> httpx.Response:
    return httpx.Response(status, json=payload, headers=headers)


class FakeAPI:
    """Answers every request the SDK sends and records it.

    ``queue`` holds one-off replies, used first; ``reply`` answers the rest.
    """

    def __init__(self, reply: Reply) -> None:
        self.reply = reply
        self.queue: list[Reply] = []
        self.requests: list[httpx.Request] = []
        self.waits: list[float] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.queue.pop(0) if self.queue else self.reply
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(
            reply.status_code, headers=reply.headers, content=reply.content
        )

    @property
    def request(self) -> httpx.Request:
        return self.requests[-1]

    @property
    def url(self) -> str:
        return str(self.request.url)

    @property
    def json(self) -> Any:
        return json.loads(self.request.content)


@pytest.fixture
def make_api(monkeypatch: pytest.MonkeyPatch) -> Callable[[Reply], FakeAPI]:
    def make(reply: Reply) -> FakeAPI:
        api = FakeAPI(reply)

        async def answer_async(_: Any, request: httpx.Request) -> httpx.Response:
            return api.answer(request)

        async def sleep_async(seconds: float) -> None:
            api.waits.append(seconds)

        monkeypatch.setattr(
            httpx.HTTPTransport, "handle_request", lambda _, r: api.answer(r)
        )
        monkeypatch.setattr(
            httpx.AsyncHTTPTransport, "handle_async_request", answer_async
        )
        monkeypatch.setattr("keenable.client.time.sleep", api.waits.append)
        monkeypatch.setattr("keenable.client.asyncio.sleep", sleep_async)
        return api

    return make


@pytest.fixture
def mock_post(make_api: Callable[[Reply], FakeAPI]) -> FakeAPI:
    return make_api(_ok_response({"results": _FAKE_RESULTS}))


@pytest.fixture
def mock_fetch(make_api: Callable[[Reply], FakeAPI]) -> FakeAPI:
    return make_api(_ok_response({"results": [_FAKE_PAGE]}))


# --- happy path & wire format -------------------------------------------------


def test_run_returns_results(mock_post: FakeAPI) -> None:
    """The tool returns the parsed ``results`` list, unmodified."""
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    results = tool.invoke({"query": "typescript best practices"})

    assert results == _FAKE_RESULTS
    assert mock_post.json == {
        "query": "typescript best practices",
        "mode": "pro",
    }


def test_run_sends_api_key_and_user_agent(mock_post: FakeAPI) -> None:
    """The request carries the X-API-Key and a tagged User-Agent."""
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"query": "anything"})

    headers = mock_post.request.headers
    assert headers["X-API-Key"] == "fake-key"
    assert headers["User-Agent"].startswith("keenable-langchain/")


def test_mode_defaults_to_pro(mock_post: FakeAPI) -> None:
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"query": "anything"})
    assert mock_post.json["mode"] == "pro"


def test_filters_are_per_invocation(mock_post: FakeAPI) -> None:
    """site and date filters are sent from the invocation args, not config."""
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke(
        {
            "query": "anything",
            "site": "example.com",
            "published_after": "2026-01-01",
            "published_before": "2026-02-01",
            "acquired_after": "2026-01-05",
            "acquired_before": "2026-02-05",
        }
    )
    body = mock_post.json
    assert body["site"] == "example.com"
    assert body["published_after"] == "2026-01-01"
    assert body["published_before"] == "2026-02-01"
    assert body["acquired_after"] == "2026-01-05"
    assert body["acquired_before"] == "2026-02-05"


def test_omitted_filters_not_in_payload(mock_post: FakeAPI) -> None:
    """Unset filters are not sent at all."""
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"query": "anything"})
    body = mock_post.json
    assert set(body) == {"query", "mode"}


def test_no_max_results_param() -> None:
    """The deprecated client-side ``max_results`` knob no longer exists."""
    assert "max_results" not in KeenableSearch.model_fields
    assert "max_results" not in KeenableSearchInput.model_fields


# --- endpoint / auth selection ------------------------------------------------


def test_api_key_from_env(mock_post: FakeAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KEENABLE_API_KEY", "env-key")
    tool = KeenableSearch()
    tool.invoke({"query": "anything"})
    assert mock_post.request.headers["X-API-Key"] == "env-key"


def test_no_api_key_uses_public_endpoint(
    mock_post: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    tool = KeenableSearch()
    results = tool.invoke({"query": "anything"})

    assert results == _FAKE_RESULTS
    assert mock_post.url == "https://api.keenable.ai/v1/search/public"
    assert "X-API-Key" not in mock_post.request.headers


def test_api_key_uses_authenticated_endpoint(mock_post: FakeAPI) -> None:
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"query": "anything"})
    assert mock_post.url == "https://api.keenable.ai/v1/search"


def test_blank_api_key_falls_back_to_public(
    mock_post: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blank/whitespace key is treated as no key (free tier)."""
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    tool = KeenableSearch(api_key="   ")  # type: ignore[arg-type]
    tool.invoke({"query": "anything"})
    assert mock_post.url.endswith("/v1/search/public")
    assert "X-API-Key" not in mock_post.request.headers


def test_base_url_from_env(mock_post: FakeAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    """The endpoint comes from KEENABLE_API_URL, not a public param."""
    monkeypatch.setenv("KEENABLE_API_URL", "https://staging.keenable.ai")
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"query": "anything"})
    assert mock_post.url == "https://staging.keenable.ai/v1/search"


def test_base_url_is_not_a_public_param() -> None:
    """base_url must not be a settable field (SSRF foothold)."""
    assert "base_url" not in KeenableSearch.model_fields


def test_non_https_base_url_rejected(
    mock_post: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEENABLE_API_URL", "http://evil.example.com")
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"query": "anything"})
    assert "https" in out.lower()
    assert not mock_post.requests


@pytest.mark.parametrize("bad_url", ["https://", "https:///path", "notaurl"])
def test_hostless_base_url_rejected(
    mock_post: FakeAPI, monkeypatch: pytest.MonkeyPatch, bad_url: str
) -> None:
    """A malformed KEENABLE_API_URL with no host fails fast, not at request time."""
    monkeypatch.setenv("KEENABLE_API_URL", bad_url)
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"query": "anything"})
    assert isinstance(out, str)
    assert "host" in out.lower()
    assert not mock_post.requests


# --- error handling -----------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "needle"),
    [
        (401, "authentication failed (401)"),
        (402, "insufficient credits (402)"),
        (429, "rate limit exceeded (429)"),
        (500, "api error (500)"),
    ],
)
def test_http_errors_are_returned_not_raised(
    mock_post: FakeAPI, status: int, needle: str
) -> None:
    """Errors come back to the agent as a string (handle_tool_error), surfacing
    the backend's message — they do not crash the agent loop."""
    mock_post.reply = _error_response(
        status, {"message": "go upgrade at docs.keenable.ai"}
    )
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]

    out = tool.invoke({"query": "anything"})
    assert isinstance(out, str)
    assert needle in out.lower()
    # The SDK keeps billing links out of a 402 and says a human must add credits.
    assert ("upgrade" in out) == (status != 402)


def test_network_timeout_is_returned(mock_post: FakeAPI) -> None:
    mock_post.reply = httpx.ReadTimeout("timed out")
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]

    out = tool.invoke({"query": "anything"})
    assert isinstance(out, str)
    assert "did not respond" in out.lower()


def test_non_json_body_is_returned(mock_post: FakeAPI) -> None:
    """A non-JSON body (e.g. an HTML 502) does not escape as a raw decode error."""
    mock_post.reply = httpx.Response(200, text="<html>502 Bad Gateway</html>")
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]

    out = tool.invoke({"query": "anything"})
    assert isinstance(out, str)
    assert "non-json" in out.lower()


def test_malformed_results_is_returned(mock_post: FakeAPI) -> None:
    """A response whose ``results`` is missing/not-a-list is reported, not crashed."""
    mock_post.reply = _ok_response({"error": "boom"})
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]

    out = tool.invoke({"query": "anything"})
    assert isinstance(out, str)
    assert "unexpected response" in out.lower()


# --- secrets hygiene ----------------------------------------------------------


def test_api_key_not_exposed_in_repr() -> None:
    tool = KeenableSearch(api_key="super-secret")  # type: ignore[arg-type]
    assert "super-secret" not in repr(tool)
    assert "super-secret" not in str(tool.model_dump())


# --- fetch tool ---------------------------------------------------------------


def test_fetch_returns_page(mock_fetch: FakeAPI) -> None:
    """Fetch is a POST of ``{"urls": [url]}`` to /v1/fetch."""
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]

    out = tool.invoke({"url": "https://example.com/article"})
    assert out == _FAKE_PAGE
    assert mock_fetch.json == {"urls": ["https://example.com/article"]}
    assert mock_fetch.url == "https://api.keenable.ai/v1/fetch"
    assert mock_fetch.request.headers["X-API-Key"] == "fake-key"


def test_fetch_without_key_uses_public_path(
    mock_fetch: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    tool = KeenableFetch()
    tool.invoke({"url": "https://example.com/article"})
    assert mock_fetch.url == "https://api.keenable.ai/v1/fetch/public"
    assert "X-API-Key" not in mock_fetch.request.headers


def test_fetch_page_error_is_returned_to_the_agent(
    mock_fetch: FakeAPI,
) -> None:
    mock_fetch.reply = _ok_response(
        {
            "results": [
                {
                    "url": "https://example.com/gone",
                    "error": {"status": 404, "message": "page not found"},
                }
            ]
        }
    )
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"url": "https://example.com/gone"})
    assert isinstance(out, str)
    assert "404" in out
    assert "page not found" in out


def test_fetch_rejects_non_http_url(mock_fetch: FakeAPI) -> None:
    """SSRF guard: non-http(s) schemes are refused before any request."""
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"url": "file:///etc/passwd"})
    assert isinstance(out, str)
    assert "http(s) url" in out.lower()
    assert not mock_fetch.requests


def test_fetch_user_agent(mock_fetch: FakeAPI) -> None:
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"url": "https://example.com"})
    assert mock_fetch.request.headers["User-Agent"].startswith("keenable-langchain/")


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "https://localhost/secret",
        "http://[::1]/",
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata
        "https://10.0.0.5/internal",
        "http://192.168.1.1/",
        "https://metadata.google.internal/",
    ],
)
def test_fetch_rejects_private_hosts(mock_fetch: FakeAPI, url: str) -> None:
    """SSRF guard: loopback / private / link-local / metadata targets are refused
    before any request is sent (the backend also blocks them server-side)."""
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"url": url})
    assert isinstance(out, str)
    assert "refusing to fetch" in out
    assert not mock_fetch.requests


@pytest.mark.parametrize(
    ("status", "needle"),
    [
        (401, "authentication failed (401)"),
        (402, "insufficient credits (402)"),
        (429, "rate limit exceeded (429)"),
        (500, "api error (500)"),
    ],
)
def test_fetch_http_errors_are_returned_not_raised(
    mock_fetch: FakeAPI, status: int, needle: str
) -> None:
    """Fetch surfaces backend errors to the agent as a string, like search."""
    mock_fetch.reply = _error_response(
        status, {"message": "go upgrade at docs.keenable.ai"}
    )
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]

    out = tool.invoke({"url": "https://example.com/article"})
    assert isinstance(out, str)
    assert needle in out.lower()
    # The SDK keeps billing links out of a 402 and says a human must add credits.
    assert ("upgrade" in out) == (status != 402)


def test_fetch_non_json_body_is_returned(mock_fetch: FakeAPI) -> None:
    """A non-JSON fetch body (e.g. an HTML 502) doesn't escape as a decode error."""
    mock_fetch.reply = httpx.Response(200, text="<html>502 Bad Gateway</html>")
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]

    out = tool.invoke({"url": "https://example.com/article"})
    assert isinstance(out, str)
    assert "non-json" in out.lower()


def test_fetch_network_timeout_is_returned(mock_fetch: FakeAPI) -> None:
    mock_fetch.reply = httpx.ReadTimeout("timed out")
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]

    out = tool.invoke({"url": "https://example.com/article"})
    assert isinstance(out, str)
    assert "did not respond" in out.lower()


# --- attribution header -------------------------------------------------------


def test_search_sends_attribution_title(mock_post: FakeAPI) -> None:
    """Search tags traffic with X-Keenable-Title for adoption attribution."""
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"query": "anything"})
    assert mock_post.request.headers["X-Keenable-Title"] == "LangChain"


def test_fetch_sends_attribution_title(mock_fetch: FakeAPI) -> None:
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"url": "https://example.com"})
    assert mock_fetch.request.headers["X-Keenable-Title"] == "LangChain"


# --- SSRF guard: numeric-IP + trailing-dot bypasses ---------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://2130706433/secret",  # decimal form of 127.0.0.1
        "http://0x7f000001/secret",  # hex form of 127.0.0.1
        "http://0177.0.0.1/secret",  # octal-dotted form of 127.0.0.1
        "http://127.1/secret",  # short a.b form of 127.0.0.1
        "http://127.0.0.1./secret",  # trailing dot on IP literal
        "http://localhost./secret",  # trailing dot on hostname
        "http://LOCALHOST/secret",  # case
        "http://metadata.google.internal./secret",  # trailing dot on metadata host
    ],
)
def test_reject_ssrf_bypass_encodings(mock_fetch: FakeAPI, url: str) -> None:
    """Numeric/short/trailing-dot encodings of a private address are rejected
    before any request is sent."""
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"url": url})
    assert isinstance(out, str)
    assert "refusing to fetch" in out
    assert not mock_fetch.requests


def test_public_numeric_ip_allowed(mock_fetch: FakeAPI) -> None:
    """A globally routable numeric IP must still pass the guard."""
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"url": "https://8.8.8.8/x"})
    assert mock_fetch.json == {"urls": ["https://8.8.8.8/x"]}


# --- base URL rejects private/internal https hosts ----------------------------


@pytest.mark.parametrize(
    "bad_base",
    [
        "https://169.254.169.254",  # AWS/GCP metadata, link-local
        "https://metadata.google.internal",  # GCP metadata host
        "https://[fe80::1]",  # IPv6 link-local
        "https://10.0.0.1",  # RFC1918 private
        "https://192.168.1.1",  # RFC1918 private
        "https://172.16.0.1",  # RFC1918 private
        "https://127.0.0.1",  # loopback over https
        "https://2130706433",  # decimal-encoded loopback
        "https://0x7f000001",  # hex-encoded loopback
    ],
)
def test_base_url_rejects_private_and_metadata(
    monkeypatch: pytest.MonkeyPatch, bad_base: str
) -> None:
    """A KEENABLE_API_URL pointing at an internal host must not ship the key."""
    monkeypatch.setenv("KEENABLE_API_URL", bad_base)
    with pytest.raises(ToolException):
        _resolve_base_url()


def test_base_url_private_rejected_via_tool(
    mock_post: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A private base URL is surfaced as a string and no request is sent."""
    monkeypatch.setenv("KEENABLE_API_URL", "https://169.254.169.254")
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"query": "anything"})
    assert isinstance(out, str)
    assert "private/internal" in out.lower()
    assert not mock_post.requests


def test_base_url_http_loopback_still_allowed(
    mock_post: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local-dev http loopback escape hatch is preserved."""
    monkeypatch.setenv("KEENABLE_API_URL", "http://localhost:8000")
    assert _resolve_base_url() == "http://localhost:8000"


# --- error/key-leak redaction -------------------------------------------------


@pytest.mark.parametrize("status", [401, 429, 500])
def test_error_body_redacts_echoed_key(mock_post: FakeAPI, status: int) -> None:
    """A server that echoes the X-API-Key in its error body must not leak it into
    the surfaced error message — redacted for every status, not just 401."""
    key = "sk-leak-123"
    mock_post.reply = _error_response(status, {"message": f"got key={key}"})
    tool = KeenableSearch(api_key=key)  # type: ignore[arg-type]
    out = tool.invoke({"query": "anything"})
    assert isinstance(out, str)
    assert key not in out
    assert "***" in out


def test_transport_error_redacts_key(mock_post: FakeAPI) -> None:
    key = "sk-transport-secret-XYZ"
    mock_post.reply = httpx.ConnectError(f"failed with header key={key}")
    tool = KeenableSearch(api_key=key)  # type: ignore[arg-type]
    out = tool.invoke({"query": "anything"})
    assert isinstance(out, str)
    assert "could not reach" in out.lower()
    assert key not in out
    assert "***" in out


def test_long_error_body_is_capped(mock_post: FakeAPI) -> None:
    mock_post.reply = httpx.Response(500, text="x" * 50_000)
    tool = KeenableSearch(api_key="fake-key", max_retries=0)  # type: ignore[arg-type]
    assert len(tool.invoke({"query": "anything"})) < 1100


def test_non_json_body_redacts_key(mock_post: FakeAPI) -> None:
    """A non-JSON body that echoes the key must not leak it into the message."""
    key = "sk-in-html-body"
    mock_post.reply = httpx.Response(200, text=f"<html>error key={key}</html>")
    tool = KeenableSearch(api_key=key)  # type: ignore[arg-type]
    out = tool.invoke({"query": "anything"})
    assert isinstance(out, str)
    assert key not in out
    assert "***" in out


def test_search_bad_payload_redacts_key(mock_post: FakeAPI) -> None:
    """A 200 body lacking a valid `results` but echoing the key must not leak it."""
    key = "sk-echo-in-200-body"
    mock_post.reply = _ok_response({"results": None, "debug": f"key={key}"})
    tool = KeenableSearch(api_key=key)  # type: ignore[arg-type]
    out = tool.invoke({"query": "anything"})
    assert isinstance(out, str)
    assert "unexpected response" in out.lower()
    assert key not in out
    assert "***" in out


def test_objective_sent_trimmed(mock_post: FakeAPI) -> None:
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"query": "anything", "objective": "  Find the 2026 figure.  "})
    assert mock_post.json["objective"] == "Find the 2026 figure."


@pytest.mark.parametrize("value", [None, "", "   "])
def test_blank_objective_not_sent(mock_post: FakeAPI, value: str | None) -> None:
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"query": "anything", "objective": value})
    assert "objective" not in mock_post.json


def test_overlong_objective_rejected_before_request(mock_post: FakeAPI) -> None:
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"query": "anything", "objective": "x" * 1001})
    assert "1000" in out
    assert not mock_post.requests


def test_objective_at_limit_sent(mock_post: FakeAPI) -> None:
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    tool.invoke({"query": "anything", "objective": " " + "x" * 1000 + " "})
    assert len(mock_post.json["objective"]) == 1000


# Copied unchanged from the Keenable search tool definition in keenable-sdk
# (TOOL_FILTERS in rust/src/tools.rs). Do not reword it here.
_OBJECTIVE_DESCRIPTION = (
    "Strongly encouraged: always fill this in. Write 2-3 natural sentences, with "
    "no field labels and no line breaks, that cover: the facts, figures, dates or "
    "names a useful page would state (only ones you actually know; never guess); "
    "task context the query does not state (who, where, when, eligibility, date "
    "window); which kinds of sources count or must be excluded; what is already "
    "established from earlier steps; and what is still unknown. Do not paste the "
    "conversation. At most 1,000 characters."
)


def test_objective_is_in_the_schema_the_model_sees_with_the_standard_text() -> None:
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    schema = tool.tool_call_schema.model_json_schema()
    assert schema["properties"]["objective"]["description"] == _OBJECTIVE_DESCRIPTION
    assert "objective" in tool.args
    assert "objective" not in schema.get("required", [])


def test_tool_description_points_to_objective() -> None:
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    assert "objective" in tool.description
    assert "always fill this in" in tool.description
    assert "personal and confidential" in tool.description


# --- retries ------------------------------------------------------------------

_RATE_LIMITED = {
    "error": "Rate limit exceeded",
    "message": "Too many requests",
    "code": "rate_limit_per_second",
    "retryable": True,
}


def _rate_limited(retry_after: int = 1) -> httpx.Response:
    return _error_response(429, _RATE_LIMITED, {"Retry-After": str(retry_after)})


def _call(tool: Any, args: dict[str, Any], use_async: bool) -> Any:
    return asyncio.run(tool.ainvoke(args)) if use_async else tool.invoke(args)


@pytest.mark.parametrize("use_async", [False, True])
def test_search_retries_rate_limit(mock_post: FakeAPI, use_async: bool) -> None:
    """A 429 is waited out for Retry-After and retried, not shown to the agent."""
    mock_post.queue = [_rate_limited(1), _rate_limited(3)]
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    assert _call(tool, {"query": "anything"}, use_async) == _FAKE_RESULTS
    assert mock_post.waits == [1, 3]


@pytest.mark.parametrize("use_async", [False, True])
def test_fetch_retries_rate_limit(mock_fetch: FakeAPI, use_async: bool) -> None:
    mock_fetch.queue = [_rate_limited()]
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    out = _call(tool, {"url": "https://example.com/article"}, use_async)
    assert out == _FAKE_PAGE
    assert mock_fetch.waits == [1]


def test_retry_without_retry_after_backs_off(mock_post: FakeAPI) -> None:
    mock_post.queue = [_error_response(429, _RATE_LIMITED), _error_response(503, {})]
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    assert tool.invoke({"query": "anything"}) == _FAKE_RESULTS
    first, second = mock_post.waits
    assert 0 < first <= 0.5 < second <= 1


def test_rate_limit_is_returned_when_retries_run_out(mock_post: FakeAPI) -> None:
    mock_post.reply = _rate_limited()
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    assert "rate limit exceeded (429)" in tool.invoke({"query": "anything"})
    assert len(mock_post.requests) == 5


def test_max_retries_zero_turns_retries_off(mock_post: FakeAPI) -> None:
    mock_post.reply = _rate_limited()
    tool = KeenableSearch(api_key="fake-key", max_retries=0)  # type: ignore[arg-type]
    assert "(429)" in tool.invoke({"query": "anything"})
    assert len(mock_post.requests) == 1


@pytest.mark.parametrize(
    "reply",
    [
        _rate_limited(1800),  # the keyless hourly cap
        _error_response(402, {"code": "insufficient_credits"}),
        _error_response(401, {"code": "invalid_api_key"}),
    ],
)
def test_errors_a_short_wait_cannot_fix_are_not_retried(
    mock_post: FakeAPI, reply: httpx.Response
) -> None:
    mock_post.reply = reply
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    assert isinstance(tool.invoke({"query": "anything"}), str)
    assert len(mock_post.requests) == 1


# --- fetch: several pages and content options ---------------------------------


@pytest.mark.parametrize("use_async", [False, True])
def test_fetch_urls_returns_pages_in_order(
    mock_fetch: FakeAPI, use_async: bool
) -> None:
    """A page that failed keeps its place and carries its error."""
    failed = {
        "url": "https://example.com/gone",
        "error": {"status": 404, "message": "page not found"},
    }
    mock_fetch.reply = _ok_response({"results": [failed, _FAKE_PAGE]})
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    urls = ["https://example.com/gone", "https://example.com/article"]
    assert _call(tool, {"urls": urls}, use_async) == [failed, _FAKE_PAGE]
    assert mock_fetch.json == {"urls": urls}


def test_fetch_one_url_in_urls_returns_a_list(mock_fetch: FakeAPI) -> None:
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    assert tool.invoke({"urls": ["https://example.com/article"]}) == [_FAKE_PAGE]


def test_fetch_urls_holds_back_a_private_address(mock_fetch: FakeAPI) -> None:
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"urls": ["http://127.0.0.1/", "https://example.com/article"]})
    assert out[0]["error"]["code"] == "private_url_not_allowed"
    assert out[1] == _FAKE_PAGE
    assert mock_fetch.json == {"urls": ["https://example.com/article"]}


@pytest.mark.parametrize("use_async", [False, True])
def test_fetch_sends_content_options(mock_fetch: FakeAPI, use_async: bool) -> None:
    options = {
        "max_chars": 500,
        "prompt": "What is the price?",
        "schema": {"type": "object", "properties": {"price": {"type": "number"}}},
    }
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    _call(tool, {"url": "https://example.com/article", **options}, use_async)
    assert mock_fetch.json == {
        "urls": ["https://example.com/article"],
        "content": options,
    }


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"url": "", "urls": []},
        {"url": "https://example.com/a", "urls": ["https://example.com/b"]},
    ],
)
def test_fetch_needs_url_or_urls(mock_fetch: FakeAPI, args: dict[str, Any]) -> None:
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    assert "Pass url" in tool.invoke(args)
    assert not mock_fetch.requests


def test_fetch_ignores_the_unused_empty_argument(mock_fetch: FakeAPI) -> None:
    """Models often send every argument, with "" or [] for those they don't use."""
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"url": "https://example.com/article", "urls": [], "prompt": ""})
    assert out == _FAKE_PAGE
    assert "content" not in mock_fetch.json


def test_schema_is_not_offered_to_the_model() -> None:
    """Some adapters read args_schema, others tool_call_schema."""
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    for model in (tool.tool_call_schema, tool.args_schema):
        offered = model.model_json_schema()["properties"]
        assert set(offered) == {"url", "urls", "max_chars", "prompt"}


@pytest.mark.parametrize("use_async", [False, True])
def test_batch_page_error_redacts_key(mock_fetch: FakeAPI, use_async: bool) -> None:
    error = {
        "status": 500,
        "code": "x",
        "message": "k sk-echo",
        "more": {"sk-echo": ["sk-echo"]},
    }
    long_url = "https://example.com/" + "a" * 2000
    result = {"url": long_url, "error": error, "sent": {"X-API-Key": "sk-echo"}}
    mock_fetch.reply = _ok_response({"results": [result]})
    tool = KeenableFetch(api_key="sk-echo")  # type: ignore[arg-type]
    [page] = _call(tool, {"urls": [long_url]}, use_async)
    assert page["url"] == long_url
    assert "sk-echo" not in json.dumps(page)
    assert page["error"] == {
        "status": 500,
        "code": "x",
        "message": "k ***",
        "more": {"***": ["***"]},
    }


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("tool_class", "args"),
    [(KeenableSearch, {"query": "q"}), (KeenableFetch, {"url": "https://a.com"})],
)
def test_traceback_redacts_key(
    mock_post: FakeAPI, tool_class: Any, args: dict[str, Any], use_async: bool
) -> None:
    mock_post.reply = _error_response(401, {"message": "bad key sk-echo"})
    tool = tool_class(api_key="sk-echo", handle_tool_error=False)
    with pytest.raises(ToolException) as caught:
        _call(tool, args, use_async)
    printed = "".join(traceback.format_exception(caught.value))
    assert "bad key ***" in printed
    assert "sk-echo" not in printed


@pytest.mark.parametrize("results", [[None, _FAKE_PAGE], [_FAKE_PAGE], []])
def test_fetch_page_count_mismatch_is_an_error(
    mock_fetch: FakeAPI, results: list[Any]
) -> None:
    mock_fetch.reply = _ok_response({"results": results})
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    out = tool.invoke({"urls": ["https://example.com/a", "https://example.com/b"]})
    assert "expected 2 page(s)" in out


@pytest.mark.parametrize("use_async", [False, True])
def test_batch_that_fails_as_a_whole_returns_a_list(
    mock_fetch: FakeAPI, use_async: bool
) -> None:
    """The API answers with one error when every page failed the same way."""
    mock_fetch.reply = _error_response(
        403,
        {"code": "target_blocked", "type": "target_error", "message": "site said no"},
    )
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    urls = ["https://example.com/a", "https://example.com/b"]
    pages = _call(tool, {"urls": urls}, use_async)
    assert [page["url"] for page in pages] == urls
    assert all(page["error"]["code"] == "target_blocked" for page in pages)
    assert all(page["error"]["message"] == "site said no" for page in pages)
    assert all(page["status"] == "no_content" for page in pages)


def test_batch_that_fails_as_a_whole_caps_the_message(mock_fetch: FakeAPI) -> None:
    mock_fetch.reply = _error_response(
        502, {"type": "target_error", "message": "x" * 50_000, "retryable": False}
    )
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    [page] = tool.invoke({"urls": ["https://example.com/a"]})
    assert page["status"] == "failed"
    assert len(page["error"]["message"]) < 1100


@pytest.mark.parametrize("use_async", [False, True])
def test_missing_ca_bundle_is_returned(
    mock_post: FakeAPI, monkeypatch: pytest.MonkeyPatch, use_async: bool
) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise FileNotFoundError("/gone/ca.pem")  # what httpx 0.28 raises

    monkeypatch.setattr(httpx.Client, "__init__", fail)
    monkeypatch.setattr(httpx.AsyncClient, "__init__", fail)
    tool = KeenableSearch(api_key="fake-key")  # type: ignore[arg-type]
    assert "SSL_CERT_FILE" in _call(tool, {"query": "q"}, use_async)
    assert not mock_post.requests


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "reply",
    [
        httpx.ReadTimeout("timed out"),
        httpx.ReadError("connection lost"),
        _error_response(503, {"retryable": True}),
        _error_response(408, {"retryable": True}),
    ],
)
def test_fetch_that_may_have_been_billed_is_not_sent_again(
    mock_fetch: FakeAPI, reply: Reply, use_async: bool
) -> None:
    mock_fetch.reply = reply
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    assert isinstance(_call(tool, {"url": "https://example.com/a"}, use_async), str)
    assert len(mock_fetch.requests) == 1


@pytest.mark.parametrize("use_async", [False, True])
def test_fetch_rate_limit_retries_run_out(mock_fetch: FakeAPI, use_async: bool) -> None:
    mock_fetch.reply = _error_response(429, _RATE_LIMITED)
    tool = KeenableFetch(api_key="fake-key")  # type: ignore[arg-type]
    assert "(429)" in _call(tool, {"url": "https://example.com/a"}, use_async)
    assert len(mock_fetch.requests) == 5
    assert mock_fetch.waits == sorted(mock_fetch.waits)
    assert 0 < mock_fetch.waits[0] <= 0.5


@pytest.mark.parametrize(("max_retries", "retry_after"), [(0, 1), (4, 1800)])
def test_fetch_gives_up_at_once(
    mock_fetch: FakeAPI, max_retries: int, retry_after: int
) -> None:
    mock_fetch.reply = _rate_limited(retry_after)
    tool = KeenableFetch(api_key="fake-key", max_retries=max_retries)  # type: ignore[arg-type]
    assert "(429)" in tool.invoke({"url": "https://example.com/a"})
    assert len(mock_fetch.requests) == 1
