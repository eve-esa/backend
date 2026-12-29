import logging

from fastapi import APIRouter, Depends, HTTPException, Query

from src.database.models.user import User
from src.middlewares.auth import get_current_user
from src.schemas.citation import CitationMetadata
from src.services.sources.doi_metadata import (
    DoiLookupFailed,
    DoiNotFound,
    fetch_doi_metadata,
    normalize_doi,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/citations/metadata", response_model=CitationMetadata)
async def get_citation_metadata(
    doi: str = Query(..., max_length=300, description="A DOI, bare or as a doi.org link"),
    _user: User = Depends(get_current_user),
) -> CitationMetadata:
    """The citation metadata of one DOI, asked of doi.org on every call.

    For "Copy BibTeX": retrieval records rarely carry authors, and the DOI
    record has them. 404 when doi.org does not know the DOI, 502 when it or
    the agency behind it does not answer usable metadata; the frontend then
    builds the entry from the source alone.
    """
    bare = normalize_doi(doi)
    if bare is None:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_doi", "message": "Not a DOI: expected 10.<registrant>/<suffix>"},
        )
    try:
        metadata = await fetch_doi_metadata(bare)
    except DoiNotFound:
        raise HTTPException(
            status_code=404,
            detail={"code": "doi_not_found", "message": "doi.org does not know this DOI"},
        )
    except DoiLookupFailed as exc:
        logger.warning("citation.doi_lookup_failed doi=%s reason=%s", bare, exc)
        raise HTTPException(
            status_code=502,
            detail={"code": "doi_lookup_failed", "message": "doi.org did not answer the citation data"},
        )
    return CitationMetadata(**metadata.to_dict())
