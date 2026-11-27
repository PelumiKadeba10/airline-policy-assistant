"""Pydantic request/response models."""
from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    # Whitespace is stripped *before* length checks, so "   a   " is rejected.
    question: str = Field(..., min_length=3, max_length=500)


class Source(BaseModel):
    page: int
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source] = []
