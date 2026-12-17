# Generation failure contract

How a chat generation failure reaches a client, on both channels. Introduced
2026-08-11 with the endpoint error handling fixes.

## The two channels

1. **Live (SSE)**: streaming endpoints emit a terminal event and close:

   ```json
   {"type": "error", "code": "timeout", "message": "..."}
   ```

2. **Durable (Mongo, read via `GET /conversations/{id}`)**: the message
   document carries `metadata.error` with the same projection:

   ```json
   {"code": "timeout", "type": "NodeTimeoutError", "message": "..."}
   ```

Both `message` fields are the same string (`str(exc)` truncated to 500 chars).
It is developer-facing diagnostics: user-visible copy derives from `code`
only, never from `message` or `type`.

When the failure has a known limit, both channels also carry `limit_s`, the
limit in seconds: the turn deadline for `turn_deadline`, and `AGENTIC_TIMEOUT`
when an agentic turn got no answer token in time or one model call ran past it
(`timeout`). Clients may use it to name the limit ("30 minutes"). It is absent
when unknown.

```json
{"type": "error", "code": "turn_deadline", "message": "...", "limit_s": 1800}
```

A failure after text was streamed may arrive on the `final` event (its `error`
field, `code` and `limit_s` only) instead of an `error` event, and the stored
message keeps the partial `output` next to `metadata.error`. Clients must show
the failure beside the partial answer, not only when the output is empty.

## Codes

| code | Meaning | Suggested copy angle |
|---|---|---|
| `timeout` | No first token within that model's budget. If nothing was sent, the next endpoint and then the fallback model were already tried; this code remains when those also produced nothing. Text already streamed is kept, and no second answer is appended. | "warming up, retry in a moment" |
| `turn_deadline` | The whole turn ran past its deadline (`AGENTIC_TURN_DEADLINE` for agentic turns, `CLASSIC_GENERATION_TIMEOUT` for classic ones) and was cut. Text already streamed is kept as a partial answer, and the message is not `stopped`. Not a cold start: the model was answering, the turn just took too long. | "took longer than the limit, partial answer, retry or narrow the question" |
| `empty_answer` | Generation completed but produced nothing. On agentic turns: no visible text (whitespace, or a `[TOOL_CALLS]` text call that was never run, counts as none) and no artifact. The stream ends with the `error` frame, the row stores `output: ""`, the backend logs one WARNING `generation.empty_answer` with the ids and marks the root span as an error (`eve.error.code`). The sync `/generate-agentic` and an agentic retry answer HTTP 500 with `detail: {"code": "empty_answer", "message"}` after storing the row | "empty answer, retry" |
| `upstream_error` | Anything else from the model endpoint or pipeline | generic failure, retry |

The set is extensible and additive; codes are never renamed. Clients MUST
treat unknown codes as `upstream_error`.

## Refused before generation

Some requests are refused with an HTTP status before any generation starts.
Nothing is persisted and no SSE stream opens. The object codes sit in `detail.code`.

| status | `detail.code` | Meaning | Retry |
|---|---|---|---|
| 429 | `rate_limited` | The user spent the request rate of this route class (`FEATURE_REQUEST_RATE_LIMIT` in enforce mode); one bucket per user, shared by the session and every API key | after `Retry-After`, 1 to 60 s |
| 429 | `endpoint_rate_limited` | `/v1` only: a `jsc/` request for the model the chat calls while that endpoint's 429 window is open, or while another request is its probe; nothing is sent upstream | after `Retry-After`, 1 to 3600 s |
| 429 | `overloaded` | This worker is at `MAX_INFLIGHT_GENERATIONS_PER_WORKER` | after `Retry-After: 10` |
| 429 | none, `detail` is a string | The monthly token budget is spent. Not for an agentic turn with `custom_model_id`: the user pays that model with their own key | at the window reset, `Retry-After` when known |
| 503 | `limiter_unavailable` | The rate limit store is down and `REQUEST_RATE_LIMIT_FAIL_CLOSED` is on (enforce mode only) | in a few seconds |

On `/v1` the `rate_limited` and `endpoint_rate_limited` 429s also carry the
OpenAI envelope (`error.type` `rate_limit_error`, `error.code` the same as
`detail.code`) and `x-should-retry: true`, so the OpenAI SDK waits for
`Retry-After` and retries.
Route classes: `chat` (the nine generation and hallucination routes, `/generate`
and `/generate-llm` included), `retrieve`, `proxy` (`/v1`), `mcp` (`tools/call`
only), `upload` (documents and artifacts), `errlog` (`POST /log-error`).

The check runs before the request body is validated, so a request that ends in
422 still spends a token. On the two upload routes the limiter runs after
FastAPI has read and spooled the whole multipart body: it protects the
embeddings, Qdrant and S3 work behind an upload, not task memory, disk or
bandwidth. Byte caps belong to the edge.

## `metadata.endpoint`

A streaming turn walks an ordered chain of model endpoints
(`EVE_ENDPOINT_ORDER`) and skips the ones whose circuit a recent failure has
opened; non-streaming turns take the head of the chain only (no in-request
walk, and their failures do not feed the circuit). `metadata.endpoint` records
what happened, additively; no error code is involved when a turn that fell
through to the next endpoint succeeded. A mid-stream failure persists the
payload with `answered: null` and the failed attempt listed:

```json
{"requested": "eve_jsc",
 "chain": ["eve_jsc", "main", "fallback"],
 "answered": "main",
 "attempts": [{"llm_type": "eve_jsc", "outcome": "timeout"}],
 "circuit_open": ["eve_jsc"],
 "substituted": true}
```

- `requested` is the canonical llm_type the request asked for (legacy `runpod`
  and `mistral` read as `main` and `fallback`), or `null` when it asked for
  none.
- `chain` is the resolved candidate order: unconfigured endpoints are already
  dropped, open circuits already sunk to the back, and an endpoint inside a
  429 window already dropped (see below).
- `answered` is the endpoint that produced the output, and
  `generated_model_name` is its model.
- `attempts[].outcome` reuses the codes above.
- `circuit_open` lists candidates that were still cooling down when the turn
  started; an endpoint a 429 window took out of `chain` is listed too.
- `substituted` is true only when the request named an endpoint and a different
  one answered; a request that named none is never a substitution.

An explicit request is never promoted to another endpoint: asking for
`eve_jsc` can only be answered by `eve_jsc` or the fallback model.

A 429 opens a rate limit window on that endpoint, on every worker when
`REDIS_URL` is set and per process otherwise. The n-th 429 in a row keeps the
endpoint out for the longer of its `Retry-After` (delay-seconds or an HTTP
date; 60 s when missing, unreadable or a date already past) and 60 s times
2^(n-1), at most 3600 s: Blablador doubles its block for every request it
receives during it, so a fixed 60 s probe could land inside a block already
doubled. The count goes back to zero when the endpoint answers a probe. New
turns skip an endpoint inside its window even when they name it, so the
fallback answers with `substituted: true`. For the JSC endpoints, which
enforce the window on every call, the request that got the 429 is not
retried: the turn moves to the fallback model at once, and a running agentic
turn makes no further call to that endpoint. After the window exactly one
request in the fleet probes the endpoint while every other call still
refuses, and only that endpoint's own output (text or a tool call; an error
text inside a `200` does not count) closes the window; an answer the fallback
gave in its place never does. A later 429 can only lengthen a window. Timeouts and 5xx keep the fixed
`EVE_ENDPOINT_COOLDOWN_S` circuit and never touch a window. The `/v1` gateway
shares the window for `jsc/` requests to the model the chat calls: inside it
answers 429 `endpoint_rate_limited` with `Retry-After` and sends nothing
upstream, and an upstream 429 opens it.

The wait is for the first token only. Later tokens are not under it. The budget is `MAIN_MODEL_TIMEOUT` (120s) for `main`, `EVE_JSC_TIMEOUT` (default 13s) for `eve_jsc`, `JSC_LARGE_TIMEOUT` (60s) for `jsc_large`, and `MODEL_TIMEOUT` (13s) for every other model.

A `main` request that sends nothing for 120s is recorded as `timeout`, then the next endpoint is tried, then the fallback model streams the reply. The client gets that reply, and `answered` names the model that produced it. The client sees `code: timeout` only when the fallback also produced nothing, or when tokens were already on the stream and the rest of the turn died.

Cancellation is NOT an error code: a user stop is carried by the SSE
`stopped` event and the `Message.stopped` field.

## Lifecycle

- The assistant message shell is created before generation with `output: ""`
  and, on agentic endpoints, `metadata.pipeline: "agentic"` (absent means
  classic or pre-contract).
- Every failure path persists `metadata.error` (replace, never merge).
- A successful retry (`POST .../messages/{id}/retry`) sets the new output,
  resets `stopped` to false and removes `metadata.error`. A failed retry
  overwrites `metadata.error` and returns HTTP 500 with
  `detail: {"code", "message"}`. An agentic retry that ends with no text and
  no artifact stores `metadata.error` `empty_answer` with the empty output and
  returns the same HTTP 500, code `empty_answer`.
- A failed hallucination check writes `metadata.hallucination_error`
  (namespaced so it cannot mask or be cleared as a generation failure).

## Compatibility

- Documents written before this contract may carry `metadata.error` as a
  plain string: render it as a generic failure.
- Failed agentic messages from before the `pipeline` stamp have no trace and
  no stamp, and a retry routes them down the classic pipeline; accepted.
- Producers: `build_error_payload` / `build_empty_answer_payload` in
  `src/services/generate_answer.py` are the only sanctioned constructors.
