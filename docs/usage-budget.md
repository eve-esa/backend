# Usage budget

Each user has a plan. A plan caps how much money the user's model calls may cost per period. Users see only the share of their plan they have used, as a percentage; they never see an amount.

## Plans

Plans are rows in the `plans` MongoDB collection, one row per plan:

| Field | Meaning |
| --- | --- |
| `plan_id` | What `users.rate_limit_group` points at, for example `free` |
| `display_name` | Name for people |
| `period_months` | Length of one budget period |
| `limits.model_spend_usd` | Model spend per period, in USD |
| `limits.storage_gb` | Object storage, in GiB (see [Storage quota](storage-quota.md)) |
| `is_default` | The plan new users get, and the plan of a user whose plan id matches no row. Set it on one row only |

A limit that is missing, `null` or `<= 0` is no cap. `limits` accepts other keys, so a new limit can be added to the rows before code reads it.

`storage_gb` is not in `plans.yaml`: the seed takes it from `<PLAN>_STORAGE_GB` once, if that is set, so an environment that had no storage cap keeps none. A user on `unlimited` has no limit even if the `unlimited` row is missing.

On startup, an empty `plans` collection is seeded from `plans.yaml`. After that, the rows are the source of truth: edit them in MongoDB. Every worker reloads them every `PLANS_REFRESH_SECONDS` (default 60), so an edit applies without a deploy or a restart. Editing `plans.yaml` does not change existing rows.

A user's plan id is resolved in this order:
1. The aliases in `config.yaml` `token_rate_limit.aliases`.
2. The legacy names: `eve_free`, `eve_standard`, `eve_advanced` and `eve_enterprise` resolve to `free`, `pro`, `pro_plus` and `ultra`.
3. The row with that `plan_id`.
4. Otherwise the `is_default` row, else `free`.

A new account stores the `plan_id` of the `is_default` row (else `free`) when it is created. Moving `is_default` to another row changes the plan of accounts created after that, within `PLANS_REFRESH_SECONDS`. Existing users keep the plan they have.

## Prices

Each row of `catalog_platform_models` has an `openrouter_id`. The seed takes it from `openrouter_ids` in `provider_models.yaml`. Existing rows get it once, where it is missing.

| `llm_type` | OpenRouter model |
| --- | --- |
| `main` (EVE-Instruct) | `mistralai/mistral-small-3.2-24b-instruct` |
| `eve_jsc` (EVE-Instruct served by JSC) | priced as `main`: it has no catalog row, and where JSC is the transparent default (staging, prod) every EVE-Instruct pick is an `eve_jsc` call |
| `jsc_large` | `mistralai/mistral-large-2512` |
| `fallback` | the model `FALLBACK_MODEL_NAME` names, through `fallback_openrouter_ids`: `mistral-small-latest` → `mistralai/mistral-small-2603`, `mistral-medium-latest` → `mistralai/mistral-medium-3-5` |

`FALLBACK_MODEL_NAME` differs per environment, so startup sets the `fallback` row's `openrouter_id` from it on every start. A name missing from the map logs `provider_catalog.fallback_unpriced` and leaves the row as it is.

On startup, and then every `MODEL_PRICES_REFRESH_SECONDS` (default 21600), each worker reads `GET https://openrouter.ai/api/v1/models`. The call is public and needs no key. For each row, it writes `price_input`, `price_cached_input` and `price_output` (USD per token, as decimal strings) and `prices_fetched_at`.

If OpenRouter is down, or no longer lists a model, the row keeps its last prices and the worker logs `model_price.refresh_failed` or `model_price.missing`. A model that has never had a price costs 0, and the worker logs `model_price.missing` once.

Gateway models on `eve/` and `runpod/` are priced as `main`. A user's own model (`custom`) is free: the user pays its provider.

## Cost of one call

```
cached   = usage.prompt_tokens_details.cached_tokens   (0 when absent)
uncached = usage.prompt_tokens - cached
cost     = uncached × price_input
         + cached   × (price_cached_input, else price_input)
         + usage.completion_tokens × price_output
```

The cost is computed with `Decimal` and stored as an integer in nano-USD (10^-9 USD), so the counters add up exactly. One Mistral Small 3.2 input token costs 75 nano-USD.

## Periods

A period lasts `period_months` of the user's plan. Periods count from a fixed anchor: `rate_limit_period_start` for a user who had a token-budget period, else the account's creation time, in whole seconds. Every request computes the same current period, so a new period needs no write: its document is created by its first charge.

Changing a plan's `period_months` moves every boundary of its users at once: spend already counted in the old current period is not in the new one, so those users start that new period at 0. Change it only when the plans' periods are meant to restart.

## Charging

Every model call writes one `llm_usage` row (see `src/services/llm_usage.py`), with `cost_nano_usd`. When the row has a user and a cost above 0, one `$inc` adds the cost to the user's document in `usage_periods` for the period that contains the call:

| Field | Meaning |
| --- | --- |
| `user_id` | The user, as on `llm_usage` rows |
| `period_start` | Start of the period, unique with `user_id` |
| `period_end` | End of the period, exclusive |
| `spend_nano_usd` | Model spend in the period |

A new period is a new document, so nothing is ever reset and past periods stay as history. Lifetime spend is the sum of the user's documents. The user document is never written.

That single point charges every agent step, subagent, summarization, classic answer, hallucination check and document overview. Spend per user and model in any range is a group over `llm_usage` by `user_id` and `endpoint` (or `response.model`), summing `cost_nano_usd`.

The `/v1` gateway charges through reserve and settle instead (see [OpenAI-compatible gateway](api/openai-gateway.md)). The settle lands in the period the reservation was taken in. Its `llm_usage` row carries the cost but is not charged again.

`rate_limit_tokens_used` and `rate_limit_period_end` are no longer written. They stay on old user documents.

## Migration

`python -m src.commands.backfill_usage_spend` runs dry by default; `--apply` writes. Run it after the backend has started once with this release, so the catalog rows have prices and the plans are loaded.

Every row this release writes carries `cost_nano_usd`, so a row without it was written before and never charged. For each such row the command:

1. prices it at today's prices (OpenRouter keeps no history) and sets `cost_nano_usd` with `cost_estimated: true`, only if the row still has no cost;
2. when that update won, adds the cost to the user's `usage_periods` document for the period the call was made in.

So a row is charged once however many runs overlap or repeat, and a period is only added to, never overwritten, so live charges during the run are kept. A crash between the two steps leaves that one call uncharged. Rows an old worker writes during a rolling deploy are picked up by a later run. Spend before `llm_usage` existed (backend #452) is unknown and stays out.

## The cap

`FEATURE_TOKEN_RATE_LIMIT` turns refusals on. Spend is counted whether it is on or off.

Before a turn, and before a gateway call, the user's spend in the current period is compared with the plan's `limits.model_spend_usd`, read live: an edit to the plan applies at once. When it is reached, the request gets a 429 with code `token_budget_exceeded`, `Retry-After` set to the reset, and this message:

```
Usage limit reached for plan 'free'. Resets at 2026-11-14T09:30:12+00:00.
```

A turn that starts under the cap runs to the end, so the period spend can end slightly above the cap. The check is a read: turns sent in parallel are all admitted while the spend is under the cap, so the overshoot is at most one turn's cost per parallel turn. The per-minute chat rate limit bounds that. A per-turn reservation, as the gateway takes, would close the gap if real usage shows it matters.

`GET /users/me/token-usage` returns `unlimited`, `rate_limit_group`, `used_ratio`, `remaining_ratio`, `period_start` and `period_end`. `used_tokens`, `max_tokens` and `remaining_tokens` are deprecated and always `null`.
