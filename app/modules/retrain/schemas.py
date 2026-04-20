"""
Retrain endpoint request/response schemas.

Payload contract
----------------
Each record provides:
  - features: explicitly typed organizational fields + raw aspect text strings
    - labels: optional per-aspect classification labels (high|medium|low)
    - repayment_rate: optional numeric fallback used when aspect labels are missing

The endpoint converts raw aspect texts to BERT embeddings internally.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

AspectLabel = Literal["high", "medium", "low"]


class OrganizationalFeatures(BaseModel):
    """Organisational features (categorical fields are raw string labels)."""

    profit_status: str
    organization_type: str
    enterprise_type: str
    years_operated: int
    total_workers: int
    ifund: float
    total_project_cost: float
    proponent_equity: float


class AspectTexts(BaseModel):
    """Raw text content per aspect — will be embedded by the BERT pipeline."""

    marketing_aspect: str = Field(..., min_length=1)
    technological_aspect: str = Field(..., min_length=1)
    financial_aspect: str = Field(..., min_length=1)
    management_aspect: str = Field(..., min_length=1)
    socio_economic_aspect: str = Field(..., min_length=1)
    environmental_aspect: str = Field(..., min_length=1)


class FeatureRecord(BaseModel):
    """Combined feature payload — org features + raw aspect texts."""

    # Organisational features (categorical fields are raw string labels)
    profit_status: str
    organization_type: str
    enterprise_type: str
    years_operated: int
    total_workers: int
    ifund: float
    total_project_cost: float
    proponent_equity: float

    # Raw aspect texts (not embeddings)
    marketing_aspect: str = Field(..., min_length=1)
    technological_aspect: str = Field(..., min_length=1)
    financial_aspect: str = Field(..., min_length=1)
    management_aspect: str = Field(..., min_length=1)
    socio_economic_aspect: str = Field(..., min_length=1)
    environmental_aspect: str = Field(..., min_length=1)


class LabelRecord(BaseModel):
    """Per-aspect classification labels for a single training record."""

    technological_aspect: Optional[AspectLabel] = None
    financial_aspect: Optional[AspectLabel] = None
    marketing_aspect: Optional[AspectLabel] = None
    management_aspect: Optional[AspectLabel] = None
    socio_economic_aspect: Optional[AspectLabel] = None
    environmental_aspect: Optional[AspectLabel] = None
    repayment_rate: Optional[float] = None

    @model_validator(mode="after")
    def validate_repayment_rate_for_missing_labels(self) -> "LabelRecord":
        """Ensure repayment_rate is present when any aspect target is missing."""
        aspect_labels = [
            self.technological_aspect,
            self.financial_aspect,
            self.marketing_aspect,
            self.management_aspect,
            self.socio_economic_aspect,
            self.environmental_aspect,
        ]
        if (
            any(label is None for label in aspect_labels)
            and self.repayment_rate is None
        ):
            raise ValueError(
                "repayment_rate is required when any per-aspect label is missing"
            )
        return self


class TrainRecord(BaseModel):
    """A single labeled training record."""

    features: FeatureRecord
    labels: LabelRecord


class RetrainRequest(BaseModel):
    """Payload for POST /retrain."""

    records: List[TrainRecord] = Field(..., min_length=1)


class RetrainResponse(BaseModel):
    """Response from POST /retrain."""

    success: bool
    rows_appended: int
    message: str
    stdout: Optional[str] = None
    stderr: Optional[str] = None
    champion_challenger: "ChampionChallengerSchema | None" = None


class ModelOutcomeSchema(BaseModel):
    """Champion-challenger outcome for a single model artifact."""

    model_key: str
    promoted: bool
    challenger_f1: float
    champion_f1: float | None


class ChampionChallengerSchema(BaseModel):
    """Aggregate champion-challenger decision for a training run."""

    total_samples: int
    min_samples_met: bool
    outcomes: List[ModelOutcomeSchema]
