# API keys

Self-service `eve_` API keys for programmatic access, without copying a session token.
Routes live in `routers.user`, logic in `src.services.api_keys`.

## Concepts

- A key is a 32-byte random token, prefixed `eve_`, stored only as a SHA-256 hash. The raw
  token is returned exactly once, on create, and never again.
- Any valid credential (browser session or another `eve_` key) can create, list and revoke
  keys. There is no scope model yet: a key can do everything the session it stands in for
  can do.
- **Cap**: at most `API_KEY_MAX_ACTIVE_PER_USER` (default 10) active keys per user. Create
  past the cap answers 409.
- **Throttle**: at most `API_KEY_CREATE_MAX_PER_HOUR` (default 30) creations per user per
  rolling hour. Past that, 429.
- **Provenance**: a key created by another key records `created_by_key_id` and
  `created_via: "api_key"`. A key created from a browser session records
  `created_via: "oidc"` and no parent. Keys created before this feature shipped have both
  fields `null`.
- **Expiry clamp**: a key created by a parent key can never outlive its parent. If the
  requested expiry (or the default) is later than the parent's, it is silently clamped down.
- **Cascade revoke**: revoking a key also revokes every key it created, and their children,
  recursively. Revoke is idempotent: revoking an already-revoked key still answers 204.
- **Existence oracle closed**: revoking a key that does not exist and revoking another
  user's key both answer 404. There is no 403 that would tell a caller the key exists.

## Create

`POST /users/api-keys`

Body is optional; every field in it is optional. An empty body, or no body at all, takes
the defaults: a generated name and `API_KEY_DEFAULT_EXPIRES_IN_DAYS` (default 90).

```json
{
  "name": "CI pipeline",
  "expires_in_days": 30
}
```

- `name` (optional): stripped, max 100 chars, control and bidi-override characters
  rejected. Omitted: `Key created YYYY-MM-DD HH:MM UTC`.
- `expires_in_days` (optional): integer 1..3650. Omitted: the default (90 days).
  Explicit `null`: never expires.
- `expires_at` (optional): an absolute UTC timestamp instead of a day count, for clients
  that already compute one. Mutually exclusive with `expires_in_days`; sending both is 422.

Response is 201 with the key metadata plus the raw `token` (shown once), and
`Cache-Control: no-store` / `Pragma: no-cache` headers so nothing caches the body.

## List

`GET /users/api-keys[?include_revoked=true]`

Newest first, capped at 200 rows. Revoked keys are hidden unless `include_revoked=true` is
passed. Response header `X-API-Key-Limit` carries the active-key cap. Each item:

```json
{
  "id": "...",
  "name": "CI pipeline",
  "token_suffix": "a1b2c3",
  "status": "active",
  "created_at": "2026-09-18T10:00:00Z",
  "expires_at": "2026-12-17T10:00:00Z",
  "revoked_at": null,
  "last_used_at": "2026-09-18T11:30:00Z",
  "created_via": "oidc",
  "created_by_key_id": null,
  "created_by": null,
  "is_current": false
}
```

`is_current` is true for the row matching the key the request is authenticated with (always
false for a session-authenticated call). `token_suffix` and the raw token are never the
same thing: the suffix is the last 6 hex characters, kept only for display as `eve_…a1b2c3`.

## Usage

`GET /users/api-keys/usage`

Requests and tokens of each key in the current budget period, the same period as
`GET /users/me/token-usage`. An account without a budget period gets the last 30 days and
a null `period_end`. A key without calls in the period is left out.

`?days=7` or `?days=30` asks for the last 7 or 30 days instead: `days` is echoed back and
`period_end` is null. Any other value answers 422. `?start=…&end=…` (ISO datetimes, both,
end exclusive, at most 366 days) asks for a custom range, echoed in `period_start` and
`range_end`.

Filters: `key_id` (one key) and `model` (calls that used this model; toolkit calls use no
model, so they drop out). `tz` (an IANA time zone, default `UTC`) sets the days of `by_day`.
The answer also holds:

- `by_day`: requests and tokens per day, oldest first, empty days left out.
- `by_model`: per model, the number of model calls and the provider's input and output
  tokens, from `llm_usage`. One chat request can call a model several times, so these
  tokens are not the tokens charged to the budget.
- `models`: every model the keys used in the range, whatever the model filter, for a picker.

`GET /users/api-keys/usage/log`

The calls one by one, newest first, with the same range and filters plus `kind` (`models`,
`chat`, `retrieve`, `toolkits`, `upload`) and `outcome` (`success` or `error`). Each item:
`id`, `timestamp`, `api_key_id`, `kind`, `detail` (the model of a `/v1` call, the models of
a chat or search, `server/tool` of a toolkit call), `tokens`, `status_code`, `outcome`,
`latency_ms`. Calls recorded before results and durations were have nulls there. Paged by
`limit` (1 to 100, default 50): pass `next_before` as `before` for the next page.

`GET /users/api-keys/usage/log.csv`

The same calls as a CSV file, at most the newest 10,000. The `X-Truncated: true` header says
more matched. A cell that starts with `=`, `+`, `-` or `@` gets a leading `'`.

```json
{
  "period_start": "2026-12-01T09:30:12Z",
  "period_end": "2027-01-01T09:30:12Z",
  "days": null,
  "range_end": null,
  "keys": [
    {
      "id": "...",
      "requests": 12,
      "tokens": 5400,
      "by_kind": {
        "models": {"requests": 10, "tokens": 5200},
        "retrieve": {"requests": 2, "tokens": 200}
      }
    }
  ]
}
```

| Kind | Calls |
| --- | --- |
| `models` | `/v1/*` |
| `chat` | Conversation messages and generation |
| `retrieve` | `POST /retrieve` |
| `toolkits` | Tool calls on `/mcp/*`; they spend no tokens |
| `upload` | File uploads; they spend no tokens |

`tokens` is what was charged to the budget. A chat turn made with a key can also add
`retrieve` and `toolkits` calls, because its tools call EVE with the same key. A call that
failed still counts as a request; one refused by the request rate limit does not. `chat`, `retrieve` and `upload` are counted from
the release that added this route; `models` and `toolkits` calls were recorded before it.

## Revoke

`DELETE /users/api-keys/{id}`

204 on success, cascading to every key created by this one. 404 for a missing id, a
malformed id, or a key belonging to another user, all with the same body.

## Errors

| Status | Code | When |
| --- | --- | --- |
| 401 | (plain detail) | Missing, malformed or revoked bearer credential; a key used after its parent was revoked. |
| 403 | `PENDING_APPROVAL_DETAIL` shape | Caller's account is pending approval. |
| 404 | (plain detail) | Revoke on a missing, malformed or foreign key id. |
| 409 | `api_key_limit_reached` | Caller already has `API_KEY_MAX_ACTIVE_PER_USER` active keys. Body carries `limit`. |
| 422 | (Pydantic validation) | Bad name, bad `expires_in_days`, both expiry fields set, `expires_at` in the past or beyond the max lifetime. |
| 429 | `api_key_create_rate_limited` | More than `API_KEY_CREATE_MAX_PER_HOUR` creations in the last rolling hour. `Retry-After: 3600`. |

## Rotation

There is no in-place rotation endpoint. Rotate by creating a new key, updating the client
to use it, then revoking the old one. A key created for this purpose can use the same
`name` as the one it replaces; names are not unique.

## curl walkthrough

```bash
BASE=https://eve-chat.chat/api

# 1. First key: from the web app (sidebar > API keys), or with a session access token.
curl -s -X POST "$BASE/users/api-keys" \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name": "terminal key"}'
# -> 201, save the "token" field as $EVE_API_KEY; it is shown only this once.

# 2. Key-only create, no session needed from here on.
# No body at all: generated name, 90-day expiry.
curl -s -X POST "$BASE/users/api-keys" \
  -H "Authorization: Bearer $EVE_API_KEY"

# Never expires, clamped to the calling key's own expiry if it has one.
curl -s -X POST "$BASE/users/api-keys" \
  -H "Authorization: Bearer $EVE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"expires_in_days": null}'

# 3. List, including revoked.
curl -s "$BASE/users/api-keys?include_revoked=true" \
  -H "Authorization: Bearer $EVE_API_KEY"

# 4. Use the key.
curl -s "$BASE/users/me" -H "Authorization: Bearer $EVE_API_KEY"
curl -s "$BASE/v1/models" -H "Authorization: Bearer $EVE_API_KEY"
curl -s "$BASE/users/me/token-usage" -H "Authorization: Bearer $EVE_API_KEY"

curl -s -X POST "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $EVE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "jsc/alias-eve", "messages": [{"role": "user", "content": "hi"}]}'

curl -sN -X POST "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $EVE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "jsc/alias-eve", "messages": [{"role": "user", "content": "hi"}], "stream": true}'

# 5. Revoke. Children of this key stop working too (401), the key itself then answers 404.
curl -s -o /dev/null -w '%{http_code}\n' -X DELETE "$BASE/users/api-keys/<id>" \
  -H "Authorization: Bearer $EVE_API_KEY"
```

See [OpenAI-compatible gateway](openai-gateway.md) for `/v1/*` details: allowed paths,
budget charging, and the 429 shape when the shared token budget is exhausted.

## Full API reference

For exhaustive schema details, use [Swagger API](https://eve-esa.github.io/eve-guide/backend-swagger/).
