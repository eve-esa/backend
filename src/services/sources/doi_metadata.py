"""Citation metadata of one DOI, read from doi.org, for "Copy BibTeX".

Retrieval records rarely carry a full citation: the EVE open access payload has
no authors, ESA pages leave them empty, and Scholar Gateway results come
without authors and often without a date. The DOI record has them. doi.org
answers content negotiation for every registration agency in one format,
CSL-JSON: Crossref DOIs (papers) redirect to ``api.crossref.org``, DataCite
DOIs (datasets, Zenodo) to ``data.crosscite.org``.

Every lookup asks doi.org: nothing is cached, so the answer is always what the
DOI record says now. Only the DOI leaves EVE; nothing about the user does.
Redirects are followed by hand and only to the hosts above, over HTTPS.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urljoin, urlsplit

import httpx

logger = logging.getLogger(__name__)

DOI_ORG = "https://doi.org/"
CSL_JSON = "application/vnd.citationstyles.csl+json"
ALLOWED_HOSTS = frozenset({"doi.org", "api.crossref.org", "data.crosscite.org"})
TIMEOUT_S = 5.0
MAX_REDIRECTS = 3
# A CSL-JSON record is a few kilobytes; a paper with hundreds of authors stays
# far below this.
MAX_BODY_BYTES = 1_000_000
MAX_AUTHORS = 100

# "10." + registrant + "/" + suffix, the suffix without whitespace (DOI handbook 2.2).
_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
_PREFIXES = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:")

# Item types to the entry kind the frontend writes. DataCite answers CSL type
# names; Crossref keeps its own (``journal-article``, ``proceedings-article``, ...).
_KINDS = {
    "article-journal": "article",
    "journal-article": "article",
    "article": "article",
    "review": "article",
    "paper-conference": "inproceedings",
    "proceedings-article": "inproceedings",
    "book": "book",
    "monograph": "book",
    "edited-book": "book",
    "reference-book": "book",
    "chapter": "incollection",
    "book-chapter": "incollection",
    "book-section": "incollection",
    "reference-entry": "incollection",
    "dataset": "dataset",
    "report": "report",
    "thesis": "thesis",
    "dissertation": "thesis",
}


class DoiNotFound(Exception):
    """doi.org does not know the DOI."""


class DoiLookupFailed(Exception):
    """doi.org or the agency it sent us to did not answer usable metadata."""


@dataclass
class Person:
    family: Optional[str] = None
    given: Optional[str] = None
    literal: Optional[str] = None


@dataclass
class DoiMetadata:
    doi: str
    kind: str
    title: Optional[str] = None
    authors: List[Person] = field(default_factory=list)
    year: Optional[int] = None
    month: Optional[int] = None
    container: Optional[str] = None
    volume: Optional[str] = None
    issue: Optional[str] = None
    pages: Optional[str] = None
    publisher: Optional[str] = None
    url: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_doi(value: str) -> Optional[str]:
    """The bare DOI in ``value`` (a resolver URL and ``doi:`` are read off), or None."""
    if not isinstance(value, str):
        return None
    doi = value.strip()
    lowered = doi.lower()
    for prefix in _PREFIXES:
        if lowered.startswith(prefix):
            doi = doi[len(prefix):].strip()
            break
    return doi if _DOI.match(doi) else None


def _text(value: Any) -> Optional[str]:
    """A CSL string field: a string, or the first string of a list."""
    if isinstance(value, list):
        value = next((v for v in value if isinstance(v, str) and v.strip()), None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    return value or None


def _people(value: Any) -> List[Person]:
    people: List[Person] = []
    if not isinstance(value, list):
        return people
    for entry in value[:MAX_AUTHORS]:
        if not isinstance(entry, dict):
            continue
        person = Person(
            family=_text(entry.get("family")),
            given=_text(entry.get("given")),
            literal=_text(entry.get("literal")) or _text(entry.get("name")),
        )
        if person.family or person.literal:
            people.append(person)
    return people


def _date_parts(record: Dict[str, Any]) -> tuple[Optional[int], Optional[int]]:
    """Year and month of the first CSL date that has a year: issued, then the print and online dates."""
    for key in ("issued", "published-print", "published-online", "created"):
        value = record.get(key)
        parts = value.get("date-parts") if isinstance(value, dict) else None
        first = parts[0] if isinstance(parts, list) and parts and isinstance(parts[0], list) else []
        try:
            year = int(first[0]) if first and first[0] is not None else None
        except (TypeError, ValueError):
            year = None
        if year:
            try:
                month = int(first[1]) if len(first) > 1 and first[1] is not None else None
            except (TypeError, ValueError):
                month = None
            return year, month if month and 1 <= month <= 12 else None
    return None, None


def metadata_from_csl(doi: str, record: Dict[str, Any]) -> DoiMetadata:
    """The fields a citation needs, from one CSL-JSON record."""
    year, month = _date_parts(record)
    url = _text(record.get("URL"))
    return DoiMetadata(
        doi=doi,
        kind=_KINDS.get(_text(record.get("type")) or "", "misc"),
        title=_text(record.get("title")),
        authors=_people(record.get("author")) or _people(record.get("editor")),
        year=year,
        month=month,
        container=_text(record.get("container-title")),
        volume=_text(record.get("volume")),
        issue=_text(record.get("issue")),
        pages=_text(record.get("page")) or _text(record.get("article-number")),
        publisher=_text(record.get("publisher")),
        url=url if url and url.lower().startswith(("https://", "http://")) else None,
    )


def _allowed(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "https" and (parts.hostname or "").lower() in ALLOWED_HOSTS


async def fetch_doi_metadata(doi: str, client: Optional[httpx.AsyncClient] = None) -> DoiMetadata:
    """Ask doi.org for ``doi`` (already normalized) and map the CSL-JSON answer.

    Raises ``DoiNotFound`` for a DOI doi.org does not know and ``DoiLookupFailed``
    for anything else that leaves us without a record.
    """
    url = DOI_ORG + quote(doi, safe="/")
    owned = client is None
    http = client or httpx.AsyncClient(timeout=TIMEOUT_S, follow_redirects=False)
    try:
        for _ in range(MAX_REDIRECTS + 1):
            async with http.stream("GET", url, headers={"Accept": CSL_JSON}) as response:
                status = response.status_code
                if status in (301, 302, 303, 307, 308):
                    location = response.headers.get("location")
                    if not location:
                        raise DoiLookupFailed(f"redirect without a location ({status})")
                    url = urljoin(url, location)
                    if not _allowed(url):
                        raise DoiLookupFailed(f"redirect to a host not allowed: {urlsplit(url).hostname}")
                    continue
                if status == 404:
                    raise DoiNotFound(doi)
                if status != 200:
                    raise DoiLookupFailed(f"HTTP {status} from {urlsplit(url).hostname}")
                content_type = response.headers.get("content-type", "")
                if "json" not in content_type:
                    # doi.org answers its HTML landing page when no agency serves CSL-JSON.
                    raise DoiLookupFailed(f"no CSL-JSON from {urlsplit(url).hostname} ({content_type or 'no type'})")
                body = b""
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_BODY_BYTES:
                        raise DoiLookupFailed("record too large")
                try:
                    record = json.loads(body)
                except ValueError as exc:
                    raise DoiLookupFailed("record is not JSON") from exc
                if not isinstance(record, dict):
                    raise DoiLookupFailed("record is not a JSON object")
                return metadata_from_csl(doi, record)
        raise DoiLookupFailed("too many redirects")
    except httpx.TimeoutException as exc:
        raise DoiLookupFailed(f"timed out after {TIMEOUT_S:g} s") from exc
    except httpx.HTTPError as exc:
        raise DoiLookupFailed(type(exc).__name__) from exc
    finally:
        if owned:
            await http.aclose()
