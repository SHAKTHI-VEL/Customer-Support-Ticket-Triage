"""Request/response contracts, validated by pydantic."""
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, field_validator

MAX_BATCH = 64
MAX_TEXT_CHARS = 1000

Text = Annotated[str, StringConstraints(min_length=1, max_length=MAX_TEXT_CHARS)]


class PredictRequest(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=MAX_BATCH)

    @field_validator("texts")
    @classmethod
    def reject_blank(cls, texts: list[str]) -> list[str]:
        # A string of only whitespace carries no signal; fail loudly instead of returning a random intent.
        if any(not t.strip() for t in texts):
            raise ValueError("texts must not be blank")
        return texts


class Prediction(BaseModel):
    text: str
    intent: str
    confidence: float
    needs_human_review: bool


class PredictResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]
