# OpenAI-compatible gateway (`/v1/*`)

`src/routers/openai_proxy.py`. Lets any EVE-authenticated caller use an OpenAI SDK against
`https://eve-chat.chat/api/v1` instead of the app's own conversation endpoints. Traffic
here is priced per call and charged against the caller's plan budget, the same budget as chat.

## Auth

`Authorization: Bearer` with either an `eve_` API key (see [API keys](api-keys.md)) or a
provider access token. That credential is never relayed upstream: the proxy replaces it
with its own configured upstream key before forwarding.

## Allowed paths

Only these three, and only `POST`:

- `/v1/chat/completions`
- `/v1/completions`
- `/v1/embeddings`

`GET /v1/models` is answered locally (not proxied) with the providers that are actually
configured; it lists `eve/<model>` and, where `EVE_JSC_API_KEY`/`EVE_JSC_BASE_URL` are set,
`jsc/<model>` too. Any other path or method under `/v1/*` answers `404` before any upstream
call is made; the match is exact, so a path that is not in canonical form is refused too.

## Model routing

Model names may carry a LiteLLM-style `<provider>/<model-id>` prefix:

- `eve/...` or `runpod/...` or a bare model id -> the RunPod upstream (default).
- `jsc/...` -> the Jülich upstream.

Only the recognised provider segment is stripped; the rest of the model id is forwarded
unchanged, e.g. `eve/eve-esa/EVE-Instruct` -> `eve-esa/EVE-Instruct` upstream.

Models in production (`GET /v1/models` lists them):

| Model | Upstream | Note |
| --- | --- | --- |
| `jsc/alias-eve` | JSC Blablador | the model the web app uses by default |
| `eve/eve-esa/EVE-Instruct` | RunPod serverless | a cold start can take 1 to 3 minutes |

## Budget charging

Every call to the three billable paths is charged against the caller's plan budget
(`src.services.token_rate_limiter`), the same budget the chat UI uses. The budget is money
(nano-USD), priced from the model's OpenRouter prices; see [Usage budget](../usage-budget.md).

1. Before any upstream call, an estimate is reserved against the cap with one atomic
   increment: the tiktoken count of the request times the model's input price. Concurrent
   requests cannot all read the same stale spend and all get admitted past the cap.
2. The reservation is settled once the response is in (in a `finally`): the real cost
   replaces the estimate. A stream that is aborted mid-way is charged for what it already
   produced; a request that never got a response is refunded in full.
3. The real cost comes from the upstream `usage` block: uncached prompt tokens at the input
   price, cached prompt tokens at the cache-read price, completion tokens at the output
   price. Streaming: usage is parsed out of the SSE chunks; `stream_options` is forced to
   include usage. A response status of 400 or above is not charged, only tracked.

The cost is stored as `billed_nano_usd` on the `openai_usage` row and as `cost_nano_usd` on
the `llm_usage` row. That row is not charged a second time.

## Plan budgets

The limit is `limits.model_spend_usd` on the user's row in the `plans` collection, per
period. The period is `period_months` from the first charged request, then rolls.
`GET /users/me/token-usage` returns only the share used (`used_ratio`,
`remaining_ratio`) and the period; users never see money.

## 429: budget exceeded

Checked before the upstream call (a 429 cannot follow `http.response.start`), so it never
costs an upstream request. The body names the plan and the reset, never an amount:

```json
{
  "detail": "Usage limit reached for plan 'free'. Resets at 2026-11-14T09:30:12+00:00.",
  "error": {
    "message": "Usage limit reached for plan 'free'. Resets at 2026-11-14T09:30:12+00:00.",
    "type": "insufficient_quota",
    "code": "token_budget_exceeded",
    "param": null
  }
}
```

Headers: `Retry-After` (seconds to the period reset) and `x-should-retry: false`, so an
OpenAI SDK's own retry logic backs off instead of hammering the gateway.

## 429: endpoint rate limited

When a model endpoint answers 429, the chat and the gateway keep it out for a window (the
longer of its `Retry-After` and 60 s doubled for every 429 in a row, at most 3600 s). A
`jsc/` request for the same model the chat calls shares that window: inside it, or while
another request is the one probe after it, the gateway answers 429 without calling
upstream:

```json
{
  "detail": {"code": "endpoint_rate_limited", "message": "The model endpoint is rate limited, retry after 60s"},
  "error": {
    "message": "The model endpoint is rate limited, retry after 60s",
    "type": "rate_limit_error",
    "code": "endpoint_rate_limited",
    "param": null
  }
}
```

Headers: `Retry-After` (1 to 3600 seconds) and `x-should-retry: true`. The per-user request
limit answers the same envelope with `code` `rate_limited` (`generation-errors.md`). Other
`jsc/` models are separate Blablador buckets and do not share the window; `jsc/alias-eve`
shares it only where the chat itself calls `alias-eve` (`EVE_JSC_MODEL_NAME`).

## OpenAI SDK example

```python
from openai import OpenAI

client = OpenAI(
    api_key="eve_...",  # an eve_ API key, or a provider access token
    base_url="https://eve-chat.chat/api/v1",
)

resp = client.chat.completions.create(
    model="jsc/alias-eve",
    messages=[{"role": "user", "content": "hi"}],
)
print(resp.choices[0].message.content)

# Streaming
stream = client.chat.completions.create(
    model="jsc/alias-eve",
    messages=[{"role": "user", "content": "hi"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")

# RunPod provider (may cold start)
resp = client.chat.completions.create(
    model="eve/eve-esa/EVE-Instruct",
    messages=[{"role": "user", "content": "hi"}],
)
```

## Full API reference

For exhaustive schema details, use [Swagger API](https://eve-esa.github.io/eve-guide/backend-swagger/).
