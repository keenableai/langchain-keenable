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

## Error handling

Both tools set `handle_tool_error = True`: rate limits (429), auth (401) and credit (402) errors, network
timeouts and malformed responses are surfaced to the agent as an error **string** (carrying the backend's
message) rather than raising and crashing the agent loop.

## Async

Both tools implement `_arun`, so `await tool.ainvoke({...})` works (the request runs in a worker thread).

The tools can be bound to any LangChain chat model that supports tool calling and used within an agent.
