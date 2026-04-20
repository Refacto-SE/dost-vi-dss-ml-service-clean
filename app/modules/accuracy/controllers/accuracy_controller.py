"""
Accuracy Controller
Handles model accuracy metadata endpoint
"""

from fastapi import APIRouter, Depends

from app.common.guards.auth_guard import verify_auth_key
from app.modules.accuracy.dto import AccuracyResponse
from app.modules.accuracy.services.accuracy_service import accuracy_service

router = APIRouter()


@router.get(
    "/accuracy",
    response_model=AccuracyResponse,
    summary="Get Current Model Accuracy",
    description="Returns best weighted F1 score from final decision model metrics metadata",
    dependencies=[Depends(verify_auth_key)],
)
async def get_accuracy() -> AccuracyResponse:
    """Get the current deployed final decision model accuracy metadata."""
    result = accuracy_service.get_accuracy()
    return AccuracyResponse(**result)
