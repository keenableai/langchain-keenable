# langchain-keenable

This package contains the LangChain integration with [Keenable](https://keenable.ai), a web search
and page-fetch API built for AI agents.

Guide with an agent example and MCP setup: [docs.keenable.ai/integrations/langchain](https://docs.keenable.ai/integrations/langchain).

## Installation

```bash
pip install -U langchain-keenable
```

Optionally set a `KEENABLE_API_KEY` environment variable to use the authenticated endpoints. Without a
key, both search and fetch transparently fall back to their keyless public endpoints.

```bash
export KEENABLE_API_KEY="your-api-key"  # optional; create one at https://app.keenable.ai/console/api-keys
```

The API endpoint defaults to `https://api.keenable.ai` and can be overridden (e.g. for staging) with the
`KEENABLE_API_URL` environment variable. It must be an `https://` URL.

## Tools

### `KeenableSearch`

Queries the Keenable search API and returns a list of result dictionaries. All filters are
**per-invocation**, so an agent can vary them per query:

```python
from langchain_keenable import KeenableSearch

# Works with no key (keyless public endpoint) or with KEENABLE_API_KEY set.
tool = KeenableSearch()

results = tool.invoke({
    "query": "typescript best practices",
    "site": "github.com",          # optional: restrict to a domain
    "published_after": "2026-01-01",  # optional: YYYY-MM-DD date filters
    # "published_before" / "acquired_after" / "acquired_before" also supported
})
for result in results:
    print(result["title"], result["url"])
```

`objective`: Strongly encouraged: always fill this in. Write 2-3 natural sentences, with no field labels and no line breaks, that cover: the facts, figures, dates or names a useful page would state (only ones you actually know; never guess); task context the query does not state (who, where, when, eligibility, date window); which kinds of sources count or must be excluded; what is already established from earlier steps; and what is still unknown. Do not paste the conversation. At most 1,000 characters.
Keenable ranks results by `query` and `objective` together; retrieval reads only `query`, so put the words that matter in `query`.
Blank values are not sent.

```python
tool.invoke({
    "query": "Q3 2026 revenue",
    "objective": "I need Acme Corp's reported Q3 2026 revenue in USD from its own investor relations page, not press speculation.",
})
```

`mode` defaults to `"pro"` (deeper retrieval). It can be set as a class default and overridden per call.

### `KeenableFetch`

Fetches a page via Keenable and returns its main content as markdown — pair it with `KeenableSearch` so
an agent can read the pages it discovers:

```python
from langchain_keenable import KeenableFetch

tool = KeenableFetch()
page = tool.invoke({"url": "https://example.com/article"})
print(page["title"], page["content"])
```

Pass `urls` instead of `url` to read up to 20 pages in one call (10 without a key). You get a list in the same
order; a page that could not be read has an `error` object instead of content:

```python
pages = tool.invoke({
    "urls": ["https://example.com/a", "https://example.com/b"],
    "prompt": "What does the Pro plan cost per seat?",
    "max_chars": 2000,
})
if isinstance(pages, str):  # the whole call failed, e.g. a bad API key; this is why
    raise SystemExit(pages)
for page in pages:
    print(page["url"], page["error"]["message"] if "error" in page else page["content"])
```

| Option | What it does |
|---|---|
| `max_chars` | The most characters of content to return for each page |
| `prompt` | An instruction applied to every page; each page's `content` is then only the answer to it. It is sent to Keenable, so keep personal and confidential details out of it. Not available to zero-data-retention organizations |
| `schema` | A JSON Schema; each page's answer is in `page["structured"]`, or `page["answer_error"]` says why there is none. For your own code: the model is not offered it |

## Retries

Both tools retry a rate limit (429) up to 4 times. The wait is the API's `Retry-After`, or exponential backoff when
it sends none. A `Retry-After` over 60 seconds, such as the keyless hourly cap, is not waited out: the agent gets
the error.

`KeenableSearch` also retries 408, 5xx, timeouts and connection errors. `KeenableFetch` does not: the pages may
already have been read and billed, and sending them again would bill them again. `timeout` (30 seconds by default)
applies to each attempt.

```python
tool = KeenableSearch(max_retries=8)  # for many parallel calls; 0 turns retries off
```

## Error handling

Both tools set `handle_tool_error = True`: rate limits (429) that outlast the retries, auth (401) and credit (402) errors, network
timeouts and malformed responses are surfaced to the agent as an error **string** (carrying the backend's
message) rather than raising and crashing the agent loop.

## Async

Both tools are natively async: `await tool.ainvoke({...})`, also while waiting to retry, does not hold a thread.

The tools can be bound to any LangChain chat model that supports tool calling and used within an agent.
