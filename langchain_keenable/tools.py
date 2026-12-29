"""Tools for the Keenable API: web search and page fetch."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import random
import socket
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import metadata
from typing import Annotated, Any, Literal, TypeVar
from urllib.parse import urlsplit

from keenable import (
    AsyncKeenable,
    FetchError,
    FetchResponse,
    Keenable,
    KeenableAPIError,
    KeenableError,
    SearchResponse,
)
from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool, InjectedToolArg, ToolException
from langchain_core.utils import secret_from_env
from pydantic import BaseModel, Field, SecretStr
from pydantic.json_schema import SkipJsonSchema

try:
    _VERSION = metadata.version("langchain-keenable")
except metadata.PackageNotFoundError:  # pragma: no cover
    _VERSION = "unknown"

# Tagged User-Agent so Keenable can attribute traffic from this integration.
_USER_AGENT = f"keenable-langchain/{_VERSION}"

# Attribution header that the Keenable backend segments traffic by (the
# load-bearing signal for adoption dashboards; the User-Agent above is a
# secondary tag). Value is the platform display name.
_ATTRIBUTION_TITLE = "LangChain"

# Endpoint is read from the environment, never exposed as a public/LLM-settable
# param (an arbitrary base_url is an SSRF foothold).
_DEFAULT_BASE_URL = "https://api.keenable.ai"
_BASE_URL_ENV = "KEENABLE_API_URL"

# More than the SDK's 2: agents call tools in parallel, and at 10 requests per
# second each retry lets about 10 more waiting calls through.
_DEFAULT_MAX_RETRIES = 4

# A longer Retry-After is not waited out, as in the SDK.
_MAX_RETRY_AFTER = 60


def _candidate_ips(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Every IP address ``host`` could denote, without doing DNS.

    Covers dotted/colon literals *and* the numeric IPv4 encodings that resolvers
    accept but :func:`ipaddress.ip_address` rejects as strings — decimal
    (``2130706433``), hex (``0x7f000001``), octal (``0177.0.0.1``) and short
    ``a.b``/``a.b.c`` forms — all of which ``socket.inet_aton`` canonicalizes to
    a real IPv4 so the private-range check sees the true address.
    """
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    try:
        candidates.append(ipaddress.ip_address(host))
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(host)
    except OSError:
        pass
    else:
        candidates.append(ipaddress.ip_address(socket.inet_ntoa(packed)))
    return candidates


def _redact(text: str, api_key: str | None) -> str:
    """Strip the API key from any text bound for an exception message or log.

    Server error bodies and transport-exception strings are attacker- or
    misconfiguration-influenced; a server that echoed the ``X-API-Key`` request
    header back in its response would otherwise leak the key into our
    ``ToolException`` text (and from there into the agent's ToolMessage / logs).
    """
    return text.replace(api_key, "***") if api_key else text


def _resolve_base_url() -> str:
    """Resolve the API base URL from ``KEENABLE_API_URL`` and enforce HTTPS."""
    base = (os.environ.get(_BASE_URL_ENV) or _DEFAULT_BASE_URL).rstrip("/")
    parsed = urlsplit(base)
    host = (parsed.hostname or "").rstrip(".")
    # A usable absolute URL needs a host; bail out clearly on e.g. "https://"
    # instead of letting a malformed base produce a broken request URL later.
    if not host:
        msg = f"{_BASE_URL_ENV} must be an https:// URL with a host, got {base!r}"
        raise ToolException(msg)
    # Local-dev escape hatch: permit plain http only to an explicit loopback host.
    if parsed.scheme == "http" and host in {"localhost", "127.0.0.1", "::1"}:
        return base
    if parsed.scheme != "https":
        msg = f"{_BASE_URL_ENV} must be an https:// URL with a host, got {base!r}"
        raise ToolException(msg)
    # Over https, refuse a base URL pointing at a private/internal destination —
    # a misconfigured KEENABLE_API_URL must never ship API keys to an internal
    # host. The SDK checks fetch targets itself, but not this.
    if host == "metadata.google.internal" or any(
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        for ip in _candidate_ips(host)
    ):
        msg = (
            f"{_BASE_URL_ENV} must not point at a private/internal address, "
            f"got {base!r}"
        )
        raise ToolException(msg)
    return base


# An error body can be a whole HTML page; the agent needs only the start of it.
_MAX_ERROR_CHARS = 1000


def _clean(value: Any, api_key: str | None, *, cap: bool = True) -> Any:
    """``value`` with the key redacted from every string in it, field names
    included, and with ``cap`` each string value cut to the length limit."""
    if isinstance(value, str):
        text = _redact(value, api_key)
        if cap and len(text) > _MAX_ERROR_CHARS:
            text = text[:_MAX_ERROR_CHARS] + "..."
        return text
    if isinstance(value, list):
        return [_clean(item, api_key, cap=cap) for item in value]
    if isinstance(value, dict):
        return {
            _redact(name, api_key): _clean(item, api_key, cap=cap)
            for name, item in value.items()
        }
    return value


_Client = TypeVar("_Client", Keenable, AsyncKeenable)


class _KeenableBaseTool(BaseTool):
    """Shared transport for the Keenable tools.

    Requests go through the Keenable SDK (``pip install keenable``), which picks
    the keyed or keyless endpoint and retries failed requests. This class adds
    the key and base URL settings, the LangChain attribution headers, and errors
    the agent can read.
    """

    api_key: SecretStr | None = Field(
        default_factory=secret_from_env("KEENABLE_API_KEY", default=None),
        exclude=True,
        repr=False,
    )
    """Keenable API key. Falls back to the ``KEENABLE_API_KEY`` env var. When
    absent (or blank) the keyless public endpoint is used."""

    timeout: int = 30
    """Timeout in seconds for each attempt. A retry gets the full timeout again."""

    max_retries: int = Field(default=_DEFAULT_MAX_RETRIES, ge=0)
    """How many times to retry a rate limit (429), a 408, a 5xx, a timeout or a
    connection error; ``0`` turns retries off. The wait is the API's
    ``Retry-After``, else exponential backoff. A ``Retry-After`` over 60 seconds,
    such as the keyless hourly cap, is not waited out: the agent gets the error."""

    handle_tool_error: bool = True
    """Return API/transport errors to the agent as a ToolMessage instead of
    raising, so a rate limit or auth error doesn't crash the agent loop."""

    def _effective_key(self) -> str | None:
        """The non-blank API key, or ``None`` to use the free tier."""
        if self.api_key is None:
            return None
        key = self.api_key.get_secret_value().strip()
        return key or None

    def _client_options(self) -> dict[str, Any]:
        return {
            # "" and not None: None would make the SDK read KEENABLE_API_KEY
            # again, and a blank api_key here means the keyless endpoint.
            "api_key": self._effective_key() or "",
            "base_url": _resolve_base_url(),
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "default_headers": {"User-Agent": _USER_AGENT},
            "client_source": _ATTRIBUTION_TITLE,
        }

    def _error(self, message: object) -> ToolException:
        """A ``ToolException`` safe to show the agent."""
        return ToolException(_clean(str(message), self._effective_key()))

    @contextmanager
    def _sdk_errors(self) -> Iterator[None]:
        """Raise SDK errors as redacted ``ToolException``s.

        ``from None``: the SDK's error can hold a key the server echoed, and a
        chained cause would print it in the traceback.
        """
        try:
            yield
        except KeenableError as e:
            raise self._error(e) from None

    def _new_client(self, client_class: type[_Client]) -> _Client:
        """Build a client. It loads the CA bundle, so keep it off the event loop."""
        options = self._client_options()
        try:
            return client_class(**options)
        except (OSError, ValueError, ImportError) as e:
            # The text can hold proxy credentials, so only the type is shown.
            msg = (
                f"Could not set up the connection to Keenable ({type(e).__name__}). "
                "Check SSL_CERT_FILE, SSL_CERT_DIR and the proxy environment variables."
            )
            raise ToolException(msg) from None


_MAX_OBJECTIVE_CHARS = 1000

# The description of the ``objective`` argument, copied unchanged from the
# Keenable search tool definition in keenable-sdk (``TOOL_FILTERS`` in
# rust/src/tools.rs), which the MCP server and the other integrations also use.
# This is the text the model reads: do not reword it here.
_OBJECTIVE_DESCRIPTION = (
    "Strongly encouraged: always fill this in. Write 2-3 natural sentences, with "
    "no field labels and no line breaks, that cover: the facts, figures, dates or "
    "names a useful page would state (only ones you actually know; never guess); "
    "task context the query does not state (who, where, when, eligibility, date "
    "window); which kinds of sources count or must be excluded; what is already "
    "established from earlier steps; and what is still unknown. Do not paste the "
    "conversation. At most 1,000 characters."
)


class KeenableSearchInput(BaseModel):
    """Input for the Keenable search tool. All filters are per-invocation so an
    agent can vary them per query."""

    query: str = Field(description="search query to look up")
    site: str | None = Field(
        default=None,
        description="restrict results to a single domain, e.g. 'techcrunch.com'",
    )
    published_after: str | None = Field(
        default=None,
        description="only pages published on or after this date (YYYY-MM-DD)",
    )
    published_before: str | None = Field(
        default=None,
        description="only pages published on or before this date (YYYY-MM-DD)",
    )
    acquired_after: str | None = Field(
        default=None,
        description="only pages indexed on or after this date (YYYY-MM-DD)",
    )
    acquired_before: str | None = Field(
        default=None,
        description="only pages indexed on or before this date (YYYY-MM-DD)",
    )
    mode: Literal["pro"] | None = Field(
        default=None,
        description="search mode: 'pro' (default, deeper retrieval)",
    )
    objective: str | None = Field(
        default=None,
        description=_OBJECTIVE_DESCRIPTION,
    )


class KeenableSearch(_KeenableBaseTool):
    """Tool that queries the Keenable Search API and returns JSON results.

    Keenable is a web search API built for AI agents. The API key can be passed
    as the ``api_key`` argument or via the ``KEENABLE_API_KEY`` environment
    variable. When no key is configured, the tool falls back to the keyless
    public search endpoint (``/v1/search/public``).

    Setup:
        Install ``langchain-keenable``. Optionally set the environment variable
        ``KEENABLE_API_KEY`` (create a key at https://keenable.ai/console) to use
        the authenticated endpoint.

        .. code-block:: bash

            pip install -U langchain-keenable
            export KEENABLE_API_KEY="your-api-key"  # optional

    Instantiate:

        .. code-block:: python

            from langchain_keenable import KeenableSearch

            tool = KeenableSearch()

    Invoke directly with args:

        .. code-block:: python

            tool.invoke({"query": "typescript best practices", "site": "github.com"})

        .. code-block:: python

            [
                {
                    "title": "TypeScript Best Practices 2026",
                    "url": "https://example.com/ts-best-practices",
                    "snippet": "A comprehensive guide ...",
                    "published_at": "2026-01-15T10:30:00Z",
                    "acquired_at": "2026-01-16T08:12:34Z",
                },
            ]
    """

    name: str = "keenable_search"
    description: str = (
        "A web search engine built for AI agents, powered by Keenable. "
        "Useful for when you need to answer questions about current events or "
        "look up information on the web. Input should be a search query, "
        "optionally filtered by site or publication/index date, and with an "
        "objective that states what the search is for "
        "(strongly encouraged: always fill this in). The objective is sent to "
        "Keenable, so keep personal and confidential details out of it. "
        "Output is a JSON list of the search results."
    )
    args_schema: type[BaseModel] = KeenableSearchInput

    mode: Literal["pro"] = "pro"
    """Default search mode. ``"pro"`` (default) does deeper retrieval with higher result quality."""

    def _arguments(
        self,
        query: str,
        site: str | None,
        published_after: str | None,
        published_before: str | None,
        acquired_after: str | None,
        acquired_before: str | None,
        mode: str | None,
        objective: str | None = None,
    ) -> dict[str, Any]:
        """The SDK ``search()`` arguments for one call."""
        payload: dict[str, Any] = {"query": query, "mode": mode or self.mode}
        for field, value in (
            ("site", site),
            ("published_after", published_after),
            ("published_before", published_before),
            ("acquired_after", acquired_after),
            ("acquired_before", acquired_before),
        ):
            if value:
                payload[field] = value
        # Ranking uses query and objective together; retrieval reads only the
        # query. Blank values are not sent.
        if objective and objective.strip():
            objective = objective.strip()
            if len(objective) > _MAX_OBJECTIVE_CHARS:
                msg = (
                    f"objective is {len(objective)} characters; the limit is "
                    f"{_MAX_OBJECTIVE_CHARS}. Shorten it to two or three sentences."
                )
                raise ToolException(msg)
            payload["objective"] = objective

        return payload

    def _results(self, response: SearchResponse) -> list[dict[str, Any]]:
        """The API's result objects, as sent."""
        results: Any = response.raw.get("results")
        if not isinstance(results, list):
            raise self._error(
                f"Unexpected response from the Keenable search API: {response.raw!r}"
            )
        # The API returns a fixed-size result set; it is returned as-is (there is
        # no max_results parameter to honor).
        return results

    def _run(
        self,
        query: str,
        site: str | None = None,
        published_after: str | None = None,
        published_before: str | None = None,
        acquired_after: str | None = None,
        acquired_before: str | None = None,
        mode: str | None = None,
        objective: str | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> list[dict[str, Any]]:
        """Query the Keenable search API."""
        arguments = self._arguments(
            query,
            site,
            published_after,
            published_before,
            acquired_after,
            acquired_before,
            mode,
            objective,
        )
        with self._sdk_errors(), self._new_client(Keenable) as client:
            response = client.search(**arguments)
        return self._results(response)

    async def _arun(
        self,
        query: str,
        site: str | None = None,
        published_after: str | None = None,
        published_before: str | None = None,
        acquired_after: str | None = None,
        acquired_before: str | None = None,
        mode: str | None = None,
        objective: str | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> list[dict[str, Any]]:
        """Async query. Waiting to retry does not hold a thread."""
        arguments = self._arguments(
            query,
            site,
            published_after,
            published_before,
            acquired_after,
            acquired_before,
            mode,
            objective,
        )
        with self._sdk_errors():
            async with await asyncio.to_thread(
                self._new_client, AsyncKeenable
            ) as client:
                response = await client.search(**arguments)
        return self._results(response)


with warnings.catch_warnings():
    # ``schema`` is the API's name for the option. Pydantic warns that it hides
    # the deprecated ``BaseModel.schema()``, which nothing here calls.
    warnings.filterwarnings("ignore", message='Field name "schema"')

    class KeenableFetchInput(BaseModel):
        """Input for the Keenable fetch tool: ``url`` or ``urls``, not both."""

        url: str | None = Field(
            default=None,
            description="The URL of the page to read. For several pages, use urls.",
        )
        urls: list[str] | None = Field(
            default=None,
            description=(
                "The URLs of the pages to read in one call: up to 20 with an API "
                "key, 10 without. "
                "Use instead of url."
            ),
        )
        max_chars: int | None = Field(
            default=None,
            description="The most characters of content to return for each page.",
        )
        prompt: str | None = Field(
            default=None,
            description=(
                "An instruction applied to every page; each page's content is then "
                "only the answer to it. Use it to get one detail from long pages. It "
                "is sent to Keenable, so keep personal and confidential details "
                "out of it."
            ),
        )
        # Injected: your code can pass it to invoke(), but the model is not
        # offered it, as in the Keenable SDK's own fetch tool. SkipJsonSchema is
        # for adapters that read this class's JSON schema directly.
        schema: Annotated[SkipJsonSchema[dict[str, Any] | None], InjectedToolArg] = (
            Field(  # type: ignore[assignment]
                default=None,
                description=(
                    "A JSON Schema; each page's answer is in the page's 'structured'."
                ),
            )
        )


# Error codes for which the API gives a page the status "no_content", not "failed".
_NO_CONTENT_CODES = frozenset(
    {
        "page_not_found",
        "target_blocked",
        "target_paywalled",
        "target_wrong_page",
        "content_not_extracted",
        "target_http_error",
        "not_stored",
    }
)


class KeenableFetch(_KeenableBaseTool):
    """Tool that fetches web pages via Keenable and returns their content as markdown.

    Wraps the Keenable ``POST /v1/fetch`` endpoint. Given ``url`` it returns one
    page, ``{url, title, content, ...}`` (extra fields such as ``description``,
    ``author`` and ``published_at`` appear when the page exposes them). Given
    ``urls`` it returns a list of pages in the same order, where a page that could
    not be read has an ``error`` object instead of content. Like search, it uses the
    keyless ``/v1/fetch/public`` endpoint when no key is configured. Pairs with
    :class:`KeenableSearch` — an agent discovers URLs via search, then reads the full
    page content with this tool.

    Instantiate:

        .. code-block:: python

            from langchain_keenable import KeenableFetch

            tool = KeenableFetch()
            tool.invoke({"url": "https://example.com/article"})

    Several pages, with only the answer to a question from each:

        .. code-block:: python

            tool.invoke(
                {
                    "urls": ["https://example.com/a", "https://example.com/b"],
                    "prompt": "What does the Pro plan cost per seat?",
                    "max_chars": 2000,
                }
            )

    Structured output, for your own code (the model is not offered ``schema``):

        .. code-block:: python

            page = tool.invoke(
                {
                    "url": "https://example.com/pricing",
                    "schema": {
                        "type": "object",
                        "properties": {"price": {"type": "number"}},
                    },
                }
            )
            if isinstance(page, str):  # the call failed; this is why
                print(page)
            elif "structured" in page:
                print(page["structured"])
            else:
                print(page.get("answer_error"))
    """

    name: str = "keenable_fetch"
    description: str = (
        "Fetch web pages via Keenable and return their main content as markdown, "
        "along with the title, description, author, and publication date. "
        "Pass url for one page, or urls for several in one call "
        "(up to 20 with an API key, 10 without). "
        "Add a prompt to get back only the part you need from long pages. "
        "Use this to read pages found via search."
    )
    args_schema: type[BaseModel] = KeenableFetchInput

    max_retries: int = Field(default=_DEFAULT_MAX_RETRIES, ge=0)
    """How many times to retry a rate limit (429); ``0`` turns retries off. The wait
    is as for search. Nothing else is retried: after a timeout, a lost connection or
    a 5xx the pages may have been read and billed, and sending them again would bill
    them again."""

    def _client_options(self) -> dict[str, Any]:
        # The SDK would also retry timeouts and 5xx; _retry_wait decides here.
        return {**super()._client_options(), "max_retries": 0}

    def _retry_wait(self, error: KeenableAPIError, retry: int) -> float | None:
        """Seconds to wait before retry number ``retry`` (from 0), or None to give up.

        Only an HTTP 429 is retried: the API refused the call before reading a page.
        """
        if (
            retry >= self.max_retries
            or error.status_code != 429
            or error.type == "target_error"
            or error.retryable is False
        ):
            return None
        wait = error.retry_after_seconds
        if wait is None:
            return min(0.5 * 2 ** min(retry, 4), 8.0) * random.uniform(0.75, 1)
        return wait if wait <= _MAX_RETRY_AFTER else None

    def _targets(self, url: str | None, urls: list[str] | None) -> str | list[str]:
        """The page or pages to fetch. Models fill unused arguments with "" or []."""
        if url and urls:
            raise ToolException("Pass url for one page or urls for several, not both.")
        targets = urls or url
        if not targets:
            raise ToolException("Pass url (one page) or urls (several pages).")
        return targets

    def _pages(
        self, targets: str | list[str], response: FetchResponse
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """The API's page objects, as sent: one for ``url``, a list for ``urls``."""
        # The SDK drops an entry that is not an object, which would move the pages
        # after it to the wrong URL.
        expected = len(targets) if isinstance(targets, list) else 1
        if len(response.results) != expected:
            raise ToolException(
                "Unexpected response from the Keenable API: expected "
                f"{expected} page(s) in results, got {len(response.results)}"
            )
        if isinstance(targets, list):
            key = self._effective_key()
            return [
                page.raw
                if page.error is None
                else {
                    **_clean(page.raw, key, cap=False),
                    "error": _clean(page.raw["error"], key),
                }
                for page in response.results
            ]
        page = response.results[0]
        if page.error is not None:
            raise self._error(_page_error_message(targets, page.error))
        return page.raw

    def _failed_call(
        self, urls: str | list[str], error: KeenableAPIError
    ) -> list[dict[str, Any]]:
        """Raise ``error``, or return one failed page per URL. When every page fails
        the same way, the API answers the whole call with that one error."""
        if isinstance(urls, str) or error.type != "target_error":
            raise error
        fields = {
            "status": error.status_code,
            "error": error.error,
            "message": error.body or error.error or "the page could not be read",
            "type": error.type,
            "code": error.code,
            "fix": error.fix,
            "retryable": error.retryable,
        }
        entry = _clean(
            {name: value for name, value in fields.items() if value is not None},
            self._effective_key(),
        )
        status = "no_content" if error.code in _NO_CONTENT_CODES else "failed"
        return [{"url": url, "status": status, "error": dict(entry)} for url in urls]

    def _run(
        self,
        url: str | None = None,
        urls: list[str] | None = None,
        max_chars: int | None = None,
        prompt: str | None = None,
        schema: dict[str, Any] | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Fetch pages and return their extracted content."""
        targets = self._targets(url, urls)
        options: dict[str, Any] = {
            "max_chars": max_chars,
            "prompt": prompt,
            "schema": schema,
        }
        with self._sdk_errors(), self._new_client(Keenable) as client:
            retry = 0
            while True:
                try:
                    return self._pages(targets, client.fetch(targets, **options))
                except KeenableAPIError as e:
                    wait = self._retry_wait(e, retry)
                    if wait is None:
                        return self._failed_call(targets, e)
                    time.sleep(wait)
                    retry += 1

    async def _arun(
        self,
        url: str | None = None,
        urls: list[str] | None = None,
        max_chars: int | None = None,
        prompt: str | None = None,
        schema: dict[str, Any] | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Async fetch. Waiting to retry does not hold a thread."""
        targets = self._targets(url, urls)
        options: dict[str, Any] = {
            "max_chars": max_chars,
            "prompt": prompt,
            "schema": schema,
        }
        with self._sdk_errors():
            async with await asyncio.to_thread(
                self._new_client, AsyncKeenable
            ) as client:
                retry = 0
                while True:
                    try:
                        response = await client.fetch(targets, **options)
                        return self._pages(targets, response)
                    except KeenableAPIError as e:
                        wait = self._retry_wait(e, retry)
                        if wait is None:
                            return self._failed_call(targets, e)
                        await asyncio.sleep(wait)
                        retry += 1


def _page_error_message(url: str, error: FetchError) -> str:
    """Why one page could not be read, with the API's next step when it sent one."""
    reason = error.message or error.error or "no reason given"
    details = f"status: {error.status}"
    if error.code:
        details += f", code: {error.code}"
    message = f"Could not read {url}: {reason} ({details})"
    return f"{message} Fix: {error.fix}" if error.fix else message
