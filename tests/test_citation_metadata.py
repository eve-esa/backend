"""DOI citation metadata for Copy BibTeX: the doi.org lookup, its mapping and the route."""

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from src.middlewares.auth import get_current_user
from src.routers import citation as citation_router_module
from src.routers.citation import router
from src.services.sources import doi_metadata
from src.services.sources.doi_metadata import (
    DoiLookupFailed,
    DoiNotFound,
    fetch_doi_metadata,
    metadata_from_csl,
    normalize_doi,
)

DOI = "10.1029/2025JD044051"
CROSSREF = "https://api.crossref.org/v1/works/10.1029%2F2025JD044051/transform"

# Abridged from what doi.org answered for this DOI on 22 Dec 2026.
CSL_ARTICLE = {
    "type": "journal-article",
    "title": "Four‐Year Assessment of Methane Point Source Emissions in the Middle East and North Africa",
    "author": [
        {"family": "Huang", "given": "Qidan", "sequence": "first"},
        {"family": "Li", "given": "Fei"},
        {"family": "Zhang", "given": "Yongguang"},
    ],
    "issued": {"date-parts": [[2026, 5, 8]]},
    "container-title": "Journal of Geophysical Research: Atmospheres",
    "volume": "131",
    "issue": "9",
    "publisher": "American Geophysical Union (AGU)",
    "DOI": "10.1029/2025jd044051",
    "URL": "https://doi.org/10.1029/2025jd044051",
}


def _transport(routes):
    """A mock transport: ``routes`` maps a URL to (status, headers, body); every request is recorded."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        status, headers, body = routes[str(request.url)]
        content = json.dumps(body).encode() if isinstance(body, (dict, list)) else (body or b"")
        return httpx.Response(status, headers=headers, content=content)

    return httpx.MockTransport(handler), seen


async def _fetch(routes, doi=DOI):
    transport, seen = _transport(routes)
    async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
        return await fetch_doi_metadata(doi, client=client), seen


class TestNormalizeDoi:
    @pytest.mark.parametrize(
        "value",
        [
            DOI,
            f"  {DOI} ",
            f"https://doi.org/{DOI}",
            f"http://dx.doi.org/{DOI}",
            f"doi:{DOI}",
            f"DOI: {DOI}",
        ],
    )
    def test_reads_the_bare_doi(self, value):
        assert normalize_doi(value) == DOI

    @pytest.mark.parametrize(
        "value",
        ["", "10.1029", "11.1029/x", "10.12/x", "10.1029/has space", "https://example.org/10.1029/x", None],
    )
    def test_refuses_anything_else(self, value):
        assert normalize_doi(value) is None


class TestMetadataFromCsl:
    @pytest.mark.parametrize(
        ("csl_type", "kind"),
        [
            ("article-journal", "article"),
            ("journal-article", "article"),
            ("proceedings-article", "inproceedings"),
            ("paper-conference", "inproceedings"),
            ("book-chapter", "incollection"),
            ("monograph", "book"),
            ("dissertation", "thesis"),
            ("dataset", "dataset"),
            ("posted-content", "misc"),
        ],
    )
    def test_crossref_and_csl_type_names(self, csl_type, kind):
        assert metadata_from_csl(DOI, {"type": csl_type}).kind == kind

    def test_maps_a_journal_article(self):
        meta = metadata_from_csl(DOI, CSL_ARTICLE)
        assert meta.kind == "article"
        assert meta.title.startswith("Four‐Year Assessment")
        assert [(a.family, a.given) for a in meta.authors] == [
            ("Huang", "Qidan"),
            ("Li", "Fei"),
            ("Zhang", "Yongguang"),
        ]
        assert (meta.year, meta.month) == (2026, 5)
        assert meta.container == "Journal of Geophysical Research: Atmospheres"
        assert (meta.volume, meta.issue) == ("131", "9")
        assert meta.publisher == "American Geophysical Union (AGU)"
        assert meta.url == "https://doi.org/10.1029/2025jd044051"

    def test_maps_a_datacite_dataset(self):
        # DataCite answers organisations as literal names, and a list title.
        meta = metadata_from_csl(
            "10.5067/MODIS/MOD11A1.061",
            {
                "type": "dataset",
                "title": ["MODIS/Terra Land Surface Temperature Daily L3 Global 1km"],
                "author": [{"literal": "NASA LP DAAC"}],
                "issued": {"date-parts": [[2021]]},
                "publisher": "NASA EOSDIS Land Processes DAAC",
            },
        )
        assert meta.kind == "dataset"
        assert meta.title == "MODIS/Terra Land Surface Temperature Daily L3 Global 1km"
        assert [a.literal for a in meta.authors] == ["NASA LP DAAC"]
        assert (meta.year, meta.month) == (2021, None)

    def test_falls_back_to_print_date_editors_and_article_number(self):
        meta = metadata_from_csl(
            DOI,
            {
                "type": "book",
                "editor": [{"family": "Smith", "given": "Ann"}],
                "published-print": {"date-parts": [[2019, 13]]},
                "article-number": "e2025JD044051",
            },
        )
        assert meta.kind == "book"
        assert [a.family for a in meta.authors] == ["Smith"]
        # A month outside 1..12 is dropped, the year is kept.
        assert (meta.year, meta.month) == (2019, None)
        assert meta.pages == "e2025JD044051"

    def test_unknown_type_and_junk_fields_give_a_bare_misc(self):
        meta = metadata_from_csl(
            DOI,
            {
                "type": "graphic",
                "title": "   ",
                "author": ["not a person", {"given": "No family"}],
                "issued": {"date-parts": [["x"]]},
                "URL": "javascript:alert(1)",
            },
        )
        assert meta.kind == "misc"
        assert meta.title is None
        assert meta.authors == []
        assert meta.year is None
        assert meta.url is None


class TestFetch:
    async def test_follows_doi_org_to_crossref_and_maps_the_record(self):
        meta, seen = await _fetch(
            {
                f"https://doi.org/{DOI}": (302, {"location": CROSSREF}, b""),
                CROSSREF: (200, {"content-type": "application/vnd.citationstyles.csl+json"}, CSL_ARTICLE),
            }
        )
        assert meta.authors[0].family == "Huang"
        assert [str(r.url) for r in seen] == [f"https://doi.org/{DOI}", CROSSREF]
        # Asks for CSL-JSON on every hop, and sends nothing about the user.
        for request in seen:
            assert request.headers["accept"] == "application/vnd.citationstyles.csl+json"
            assert "authorization" not in request.headers
            assert "cookie" not in request.headers

    async def test_follows_to_datacite(self):
        datacite = "https://data.crosscite.org/10.5281%2Fzenodo.7524964"
        meta, _ = await _fetch(
            {
                "https://doi.org/10.5281/zenodo.7524964": (302, {"location": datacite}, b""),
                datacite: (200, {"content-type": "application/vnd.citationstyles.csl+json; charset=utf-8"}, {"type": "dataset", "title": "Zenodo record"}),
            },
            doi="10.5281/zenodo.7524964",
        )
        assert meta.title == "Zenodo record"

    async def test_asks_doi_org_on_every_call(self):
        routes = {
            f"https://doi.org/{DOI}": (302, {"location": CROSSREF}, b""),
            CROSSREF: (200, {"content-type": "application/json"}, CSL_ARTICLE),
        }
        transport, seen = _transport(routes)
        async with httpx.AsyncClient(transport=transport) as client:
            await fetch_doi_metadata(DOI, client=client)
            await fetch_doi_metadata(DOI, client=client)
        assert len(seen) == 4

    async def test_unknown_doi_is_not_found(self):
        with pytest.raises(DoiNotFound):
            await _fetch({f"https://doi.org/{DOI}": (404, {"content-type": "text/html"}, b"<html>")})

    async def test_refuses_a_redirect_to_another_host(self):
        with pytest.raises(DoiLookupFailed, match="not allowed: evil.example"):
            await _fetch({f"https://doi.org/{DOI}": (302, {"location": "https://evil.example/x"}, b"")})

    async def test_refuses_a_plain_http_redirect(self):
        with pytest.raises(DoiLookupFailed, match="not allowed"):
            await _fetch({f"https://doi.org/{DOI}": (302, {"location": "http://api.crossref.org/x"}, b"")})

    async def test_stops_after_three_redirects(self):
        loop = "https://api.crossref.org/loop"
        with pytest.raises(DoiLookupFailed, match="too many redirects"):
            await _fetch(
                {
                    f"https://doi.org/{DOI}": (302, {"location": loop}, b""),
                    loop: (302, {"location": loop}, b""),
                }
            )

    async def test_html_landing_page_is_a_failure(self):
        with pytest.raises(DoiLookupFailed, match="no CSL-JSON"):
            await _fetch({f"https://doi.org/{DOI}": (200, {"content-type": "text/html"}, b"<html>")})

    @pytest.mark.parametrize("body", [b"not json", b"[1, 2]"])
    async def test_a_body_that_is_not_a_record_is_a_failure(self, body):
        with pytest.raises(DoiLookupFailed):
            await _fetch({f"https://doi.org/{DOI}": (200, {"content-type": "application/json"}, body)})

    async def test_an_oversized_body_is_a_failure(self, monkeypatch):
        monkeypatch.setattr(doi_metadata, "MAX_BODY_BYTES", 10)
        with pytest.raises(DoiLookupFailed, match="too large"):
            await _fetch({f"https://doi.org/{DOI}": (200, {"content-type": "application/json"}, CSL_ARTICLE)})

    async def test_upstream_error_status_is_a_failure(self):
        with pytest.raises(DoiLookupFailed, match="HTTP 503"):
            await _fetch({f"https://doi.org/{DOI}": (503, {}, b"")})

    async def test_timeout_is_a_failure(self):
        def handler(request):
            raise httpx.ReadTimeout("slow", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(DoiLookupFailed, match="timed out"):
                await fetch_doi_metadata(DOI, client=client)


@pytest.fixture
def app():
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id="u1")
    return app


async def _get(app, doi):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.get("/citations/metadata", params={"doi": doi})


class TestRoute:
    async def test_returns_the_metadata(self, app, monkeypatch):
        asked = []

        async def fake_fetch(doi):
            asked.append(doi)
            return metadata_from_csl(doi, CSL_ARTICLE)

        monkeypatch.setattr(citation_router_module, "fetch_doi_metadata", fake_fetch)
        response = await _get(app, f"https://doi.org/{DOI}")
        assert response.status_code == 200
        body = response.json()
        assert asked == [DOI]
        assert body["kind"] == "article"
        assert body["authors"][0] == {"family": "Huang", "given": "Qidan", "literal": None}
        assert (body["year"], body["month"], body["volume"], body["issue"]) == (2026, 5, "131", "9")

    async def test_invalid_doi_is_422_without_a_lookup(self, app, monkeypatch):
        async def fake_fetch(doi):
            raise AssertionError("no lookup for an invalid DOI")

        monkeypatch.setattr(citation_router_module, "fetch_doi_metadata", fake_fetch)
        response = await _get(app, "not-a-doi")
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "invalid_doi"

    async def test_unknown_doi_is_404(self, app, monkeypatch):
        async def fake_fetch(doi):
            raise DoiNotFound(doi)

        monkeypatch.setattr(citation_router_module, "fetch_doi_metadata", fake_fetch)
        response = await _get(app, DOI)
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "doi_not_found"

    async def test_lookup_failure_is_502_and_logged(self, app, monkeypatch, caplog):
        async def fake_fetch(doi):
            raise DoiLookupFailed("timed out after 5 s")

        monkeypatch.setattr(citation_router_module, "fetch_doi_metadata", fake_fetch)
        with caplog.at_level("WARNING"):
            response = await _get(app, DOI)
        assert response.status_code == 502
        assert response.json()["detail"]["code"] == "doi_lookup_failed"
        assert "citation.doi_lookup_failed" in caplog.text

    async def test_needs_a_signed_in_user(self, monkeypatch):
        app = FastAPI()
        app.include_router(router)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/citations/metadata", params={"doi": DOI})
        assert response.status_code in (401, 403)
