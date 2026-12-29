# User API

User routes manage the authenticated user's profile, usage metadata, and self-service API
keys.

## API call order

1. Sign in at the identity provider for an access token, or hold an `eve_` API key.
2. Send either one as `Authorization: Bearer <token>`.
3. Call user routes (`/users/me`, `/users/me/token-usage`, `/users` patch, `/users/api-keys`).

Shared request setup is documented once in [API index](https://eve-esa.github.io/eve-guide/backend/docs/).

## Get current user profile

`GET /users/me`

::: routers.user.me
    options:
      show_root_heading: false
      show_source: false

### Usage

```python
resp = requests.get(
    f"{BASE_URL}/users/me",
    headers=headers,
    timeout=30,
)
resp.raise_for_status()
print(resp.json())
```

### Explanation

Returns the authenticated user's profile document.

### Notes

- Requires `Authorization: Bearer <access_token>`.

## Get token usage

`GET /users/me/token-usage`

::: routers.user.get_my_token_usage
    options:
      show_root_heading: false
      show_source: false

### Usage

```python
resp = requests.get(
    f"{BASE_URL}/users/me/token-usage",
    headers=headers,
    timeout=30,
)
resp.raise_for_status()
print(resp.json())
```

### Explanation

Returns the share of the current user's plan budget used this period.

### Notes

- Only ratios and the period: `unlimited`, `rate_limit_group`, `used_ratio`, `remaining_ratio`, `period_start`, `period_end`. No money and no token counts.
- `used_tokens`, `max_tokens` and `remaining_tokens` are deprecated and always `null`.
- Useful for client-side quota indicators.

## Update current user

`PATCH /users`

::: routers.user.update_user
    options:
      show_root_heading: false
      show_source: false

### Usage

```python
resp = requests.patch(
    f"{BASE_URL}/users",
    json={
        "first_name": "Astro",
        "last_name": "User",
        "country": "Italy",
        "institution": "European Space Agency",
    },
    headers=headers,
    timeout=30,
)
resp.raise_for_status()
print(resp.json())
```

### Explanation

Updates mutable profile fields for the authenticated user.

### Notes

- Route updates only the current authenticated user.
- `first_name` and `last_name` are required.
- `country` (max 100 characters) and `institution` (max 200) are optional free text, stripped
  before the length check. Left out of the body, the stored value is kept; an empty string or
  `null` clears it. `GET /users/me` returns both, `null` when unset.

## API keys

Create, list and revoke self-service `eve_` API keys. Full concepts, error table and a
curl walkthrough live in [API keys](api-keys.md); this page only links the endpoints.

- `POST /users/api-keys`: create a key. Body optional, every field optional.
- `GET /users/api-keys[?include_revoked=true]`: list this user's keys.
- `GET /users/api-keys/usage`: requests and tokens of the user's keys per key and type, per day and per model, for the budget period, the last 7 or 30 days or two dates, filtered by key and model.
- `GET /users/api-keys/usage/log`: the calls made with the user's keys, one by one, filtered and paged.
- `GET /users/api-keys/usage/log.csv`: the same calls as a CSV file.
- `DELETE /users/api-keys/{id}`: revoke a key, cascading to its children.

## Full API reference

For exhaustive schema details, use [Swagger API](https://eve-esa.github.io/eve-guide/backend-swagger/).
