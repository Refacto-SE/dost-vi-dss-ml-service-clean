"""
Accuracy Module - DTOs
"""

from pydantic import BaseModel, Field


class AccuracyResponse(BaseModel):
    """Accuracy response model."""

    accuracy: float = Field(
        ...,
        description="Best weighted F1 score from final decision model metrics",
    )
