"""
Accuracy Module - DTOs
"""

from pydantic import BaseModel, Field


class AccuracyResponse(BaseModel):
    """Accuracy response model."""

    accuracy: float = Field(
        ...,
        description="Average best weighted F1 score across all base models",
    )
