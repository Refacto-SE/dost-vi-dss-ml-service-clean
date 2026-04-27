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
    description="Returns average best weighted F1 score across all base models (aspect and organizational)",
    dependencies=[Depends(verify_auth_key)],
)
async def get_accuracy() -> AccuracyResponse:
    """Get the average accuracy of the currently deployed base models."""
    result = accuracy_service.get_accuracy()
    return AccuracyResponse(**result)
