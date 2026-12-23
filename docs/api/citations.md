# Citation metadata

"Copy BibTeX" in the source card needs authors, year, journal, volume and issue. The
retrieval records rarely carry them: the EVE open access payload has no author field, ESA
pages leave theirs empty, and Scholar Gateway (Wiley) results come without authors and often
without a date. Almost every paper has a DOI, and the DOI record has the full citation, so
the frontend asks this route for it. Route in `routers.citation`, logic in
`src.services.sources.doi_metadata`.

## Look up a DOI

`GET /citations/metadata?doi=10.1029/2025JD044051`, authenticated.

`doi` is the bare DOI, a `https://doi.org/…` link or `doi:…`. The backend asks
`https://doi.org/<doi>` for CSL-JSON (DOI content negotiation,
https://citation.doi.org/docs.html). doi.org sends Crossref DOIs (papers) to
`api.crossref.org` and DataCite DOIs (datasets, Zenodo) to `data.crosscite.org`; redirects
are followed by hand, over HTTPS, to those three hosts only.

- Every call asks doi.org. Nothing is cached, in Redis or in memory: the answer is what the
  DOI record says now.
- Only the DOI leaves EVE. No user id, token or cookie is sent, and the user's browser never
  calls doi.org, so Crossref sees neither the user's address nor which paper they uploaded.
- 5 seconds for the whole lookup.

```json
{
  "doi": "10.1029/2025JD044051",
  "kind": "article",
  "title": "Four‐Year Assessment of Methane Point Source Emissions in the Middle East and North Africa Using Multiple Hyperspectral Satellite Observations",
  "authors": [
    {"family": "Huang", "given": "Qidan", "literal": null},
    {"family": "Li", "given": "Fei", "literal": null}
  ],
  "year": 2026,
  "month": 5,
  "container": "Journal of Geophysical Research: Atmospheres",
  "volume": "131",
  "issue": "9",
  "pages": "e2025JD044051",
  "publisher": "American Geophysical Union (AGU)",
  "url": "https://doi.org/10.1029/2025jd044051"
}
```

- `kind`: `article`, `inproceedings`, `book`, `incollection`, `dataset`, `report`,
  `thesis` or `misc`, from the record's type (Crossref and CSL type names both map).
- `authors`: a person has `family` and `given`; an organisation (common on DataCite) has
  `literal`. Editors stand in when a record has no authors. At most 100.
- `container`: the journal, proceedings or book. `pages`: the page range, else the article
  number.
- Any field the record lacks is `null`.

| Status | `detail.code` | When |
|---|---|---|
| 200 | | The record was read |
| 401 | | Not signed in |
| 404 | `doi_not_found` | doi.org does not know the DOI |
| 422 | `invalid_doi` | Not `10.<registrant>/<suffix>`; doi.org is not asked |
| 502 | `doi_lookup_failed` | doi.org or the agency timed out, failed, redirected elsewhere or sent no CSL-JSON; logged as `citation.doi_lookup_failed` with the DOI and the reason |

On 404 and 502 the frontend builds the entry from the source alone.
