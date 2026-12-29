"""Plan ids as stored on a user.

A plan is a row of the ``plans`` collection (``src/services/plans.py``), so
the set of plans is data, not code: a new row is a new plan. The user's
``rate_limit_group`` holds the row's ``plan_id``. This module only normalises
that string; resolving it to a row, and to the default row when no row
matches, is ``plans.plan_for``.
"""

from typing import Any, Mapping

DEFAULT_PLAN_ID = "free"
UNLIMITED_PLAN_ID = "unlimited"

# Older rows and configs still use these. Read them as the plan on the right.
# Do not write them back: the next full document replace stores the new id.
_LEGACY_PLAN_IDS: dict[str, str] = {
    "default": "free",
    "eve_free": "free",
    "eve_standard": "pro",
    "eve_advanced": "pro_plus",
    "eve_enterprise": "ultra",
    "pro+": "pro_plus",
}


def normalize_plan_id(value: object) -> str:
    """Lower-case plan id with legacy names mapped. Empty becomes ``free``.

    An id with no ``plans`` row is kept as it is: the lookup falls back to the
    default row, and the id starts working as soon as someone adds that row.
    """
    s = str(value or "").strip().lower()
    if not s:
        return DEFAULT_PLAN_ID
    return _LEGACY_PLAN_IDS.get(s, s)


def apply_yaml_aliases(raw: str, yaml_aliases: Mapping[str, Any] | None) -> str:
    """Resolve config `token_rate_limit.aliases` (exact or case-insensitive key) → string for normalize."""
    if not yaml_aliases:
        return raw
    stripped = raw.strip()
    if stripped in yaml_aliases:
        return str(yaml_aliases[stripped])
    lower = stripped.lower()
    for key, target in yaml_aliases.items():
        if str(key).lower() == lower:
            return str(target)
    return raw
