"""
Evaluation Module - DTOs
Data Transfer Objects for project evaluation
"""

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr
from typing import List, Literal

CategoryName = Literal[
    "Technical Readiness",
    "Financial Capacity",
    "Organizational Readiness",
    "Management Capability",
    "Socio-Economic Impact",
    "Environmental and Health Impact & Gender Sensitivity",
    "Marketing Strategy",
]


class ProponentDto(BaseModel):
    """Proponent information extracted from documents"""

    name: str = Field(..., description="Proponent organization or person name")
    address: str = Field(..., description="Physical address")
    email: str = Field(..., description="Contact email address")
    contact_number: str = Field(..., description="Contact phone number")


class ProjectDto(BaseModel):
    """Project metadata extracted from documents"""

    project_title: str = Field(..., description="Title of the project")
    budget: str = Field(..., description="Project budget as string")
    duration: str = Field(..., description="Project duration as string")
    sector: str = Field(..., description="Project sector/industry")


class ActionItemDto(BaseModel):
    """Action item for recommendations"""

    description: str = Field(..., description="Action item description")
    display_order: int = Field(..., ge=1, description="Display order (1-based)")


class RecommendationDto(BaseModel):
    """Recommendations for improvement"""

    category: CategoryName = Field(..., description="Section name/category")
    impact_level: Literal["High Impact", "Medium Impact", "Low Impact"] = Field(
        ..., description="Impact level of the recommendation"
    )
    title: str = Field(..., description="Recommendation title")
    description: str = Field(..., description="Recommendation description")
    display_order: int = Field(..., ge=1, description="Display order (1-based)")
    action_items: List[ActionItemDto] = Field(
        default_factory=list, description="Specific action items"
    )


class ModelMetadataDto(BaseModel):
    """Model version metadata"""

    model_name: str = Field(..., description="Name of the model")
    version_tag: str = Field(..., description="Version tag")
    storage_path: str = Field(..., description="Storage path of the model")


class EvaluationExplanationDto(BaseModel):
    """Explanation for evaluation scores"""

    reasoning: str = Field(..., description="Detailed reasoning")
    key_insights: str = Field(..., description="Key insights from the evaluation")


class SectionEvaluationDto(BaseModel):
    """Evaluation of a specific project section"""

    section_name: CategoryName = Field(..., description="Name of the section")
    section_id: str = Field(..., description="Unique section identifier")
    success_label: str = Field(
        ...,
        description="Classification label derived from the ML score: 'High', 'Medium', or 'Low'",
    )
    confidence_score: float = Field(
        ..., ge=0, le=100, description="Confidence score (0-100)"
    )
    explanation: EvaluationExplanationDto
    recommendations: List[RecommendationDto] = Field(
        default_factory=list, description="List of recommendations"
    )
    model_version: ModelMetadataDto

    # Private attribute — not serialised to JSON.
    # Holds the raw numeric success score (0–100) so that
    # DecisionService (final_decision_service.py) can build its
    # meta-feature vector without exposing the number in the API response.
    _success_score: float = PrivateAttr(default=0.0)


class MetaEvaluationDto(BaseModel):
    """Meta evaluation with overall scores"""

    overall_success_rate: float = Field(
        ..., ge=0, le=100, description="Overall success rate (0-100)"
    )
    overall_confidence: float = Field(
        ..., ge=0, le=100, description="Overall confidence (0-100)"
    )
    status_label: str = Field(..., description="Status label")
    recommendationSummary: str = Field(
        ..., description="Overall recommendation summary"
    )


class AnalysisSummaryDto(BaseModel):
    """AI-generated analysis summary"""

    strengths: str = Field(..., description="Key strengths identified in the project")
    areas_for_attention: str = Field(
        ..., description="Areas that need attention or improvement"
    )
    market_assessment: str = Field(
        ..., description="Assessment of market potential and viability"
    )


class EvaluationRecordDto(BaseModel):
    """Raw input features returned alongside evaluation results.

    Contains the original organisational features and per-aspect text
    strings exactly as they were received / extracted, without any
    computed BERT embeddings or prediction outputs.  Intended for
    downstream storage and later use as a /retrain payload.
    """

    # Organisational features (categorical fields are strings: "profit", "non-profit", etc.)
    profit_status: str
    organization_type: str
    enterprise_type: str
    years_operated: int
    total_workers: int
    ifund: float
    total_project_cost: float
    proponent_equity: float

    # Raw per-aspect text strings
    marketing_aspect: str
    technological_aspect: str
    financial_aspect: str
    management_aspect: str
    socio_economic_aspect: str
    environmental_aspect: str


class EvaluationRequest(BaseModel):
    """Request model for project evaluation"""

    proposal_content: str = Field(
        ..., description="Base64 encoded project proposal (PDF/DOCX)"
    )
    tna_content: str = Field(..., description="Base64 encoded TNA document (PDF/DOCX)")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "proposal_content": "JVBERi0xLjQKJeLjz9...",
                "tna_content": "JVBERi0xLjQKJeLjz9...",
            }
        }
    )


class MLResponseDto(BaseModel):
    """Response model for project evaluation (ML Response)"""

    proponent: ProponentDto
    project: ProjectDto
    sections: List[SectionEvaluationDto] = Field(default_factory=list)
    meta_evaluation: MetaEvaluationDto
    analysis_summary: AnalysisSummaryDto
    record: EvaluationRecordDto = Field(
        ...,
        description=(
            "Raw input features (org fields + aspect texts) with no embeddings. "
            "Intended for downstream storage and /retrain payloads."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "proponent": {
                    "name": "Tech Innovations Inc.",
                    "address": "123 Innovation St., Tech City",
                    "email": "contact@techinnovations.com",
                    "contact_number": "+63-917-123-4567",
                },
                "project": {
                    "project_title": "AI-Powered Agricultural System",
                    "budget": "5,000,000.00",
                    "duration": "24 months",
                    "sector": "Agriculture & Technology",
                },
                "sections": [],
                "meta_evaluation": {
                    "overall_success_rate": 78.5,
                    "overall_confidence": 85.0,
                    "status_label": "Recommended with Conditions",
                    "recommendationSummary": "The project shows strong potential with some areas requiring attention.",
                },
                "analysis_summary": {
                    "strengths": "Strong technical approach with innovative solutions and experienced team. Clear project objectives aligned with market needs.",
                    "areas_for_attention": "Budget justification needs more detail. Timeline may be optimistic for deliverables. Risk mitigation strategies should be expanded.",
                    "market_assessment": "Good market potential with growing demand in the sector. Competition is moderate. Target market is well-defined but could benefit from more detailed analysis.",
                },
            }
        }
    )


__all__ = [
    "CategoryName",
    "ProponentDto",
    "ProjectDto",
    "ActionItemDto",
    "RecommendationDto",
    "ModelMetadataDto",
    "EvaluationExplanationDto",
    "SectionEvaluationDto",
    "MetaEvaluationDto",
    "AnalysisSummaryDto",
    "EvaluationRecordDto",
    "EvaluationRequest",
    "MLResponseDto",
]
