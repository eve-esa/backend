from typing import List, Optional

from pydantic import BaseModel, Field


class CitationPerson(BaseModel):
    """An author: a person (family and given names) or an organisation (literal)."""

    family: Optional[str] = None
    given: Optional[str] = None
    literal: Optional[str] = None


class CitationMetadata(BaseModel):
    """What the DOI record says about one work, as doi.org answered it."""

    doi: str
    kind: str = Field(
        ...,
        description="article, inproceedings, book, incollection, dataset, report, thesis or misc",
    )
    title: Optional[str] = None
    authors: List[CitationPerson] = Field(default_factory=list)
    year: Optional[int] = None
    month: Optional[int] = None
    container: Optional[str] = Field(
        default=None, description="Journal, proceedings or book the work appeared in"
    )
    volume: Optional[str] = None
    issue: Optional[str] = None
    pages: Optional[str] = Field(default=None, description="Page range or article number")
    publisher: Optional[str] = None
    url: Optional[str] = None
