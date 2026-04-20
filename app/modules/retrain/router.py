"""
POST /retrain router.

Endpoint flow:
    1. Validate payload via Pydantic (labels may be optional per aspect when repayment_rate is provided).
    2. For each record, transform org features via fitted scaler/encoders and reduce BERT embeddings via PCA.
    3. Flatten records → engineered CSV rows (scaled org features + reduced embeddings + target_* labels).
    4. Append rows to train.csv (creates file with headers on first call).
    5. Trigger training pipeline and await champion-challenger evaluation.
    6. Return success/failure with row count and subprocess output.
"""

import logging

from fastapi import APIRouter, HTTPException, Depends
from app.common.guards.auth_guard import verify_auth_key

from app.modules.retrain.schemas import (
    ChampionChallengerSchema,
    ModelOutcomeSchema,
    RetrainRequest,
    RetrainResponse,
)
from app.modules.retrain import service as retrain_service

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/retrain",
    response_model=RetrainResponse,
    dependencies=[Depends(verify_auth_key)],
)
async def retrain(request: RetrainRequest) -> RetrainResponse:
    """
    Append labeled records to train.csv and trigger a full model re-train.

    Raw aspect texts are embedded internally via the BERT pipeline.
    """
    # Step 1–4: Engineer + flatten + append rows to train.csv
    try:
        rows_appended = retrain_service.append_to_csv(
            request.records,
            retrain_service.TRAIN_CSV_PATH,
        )
    except Exception as exc:
        logger.exception("Failed to append records to train.csv")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to write training data: {exc}",
        )

    # Step 5: Trigger training
    try:
        (
            return_code,
            champion_result,
            error_message,
        ) = await retrain_service.trigger_training(
            retrain_service.PROJECT_ROOT,
            retrain_service.TRAIN_CSV_PATH,
        )
        success = return_code == 0
    except Exception as exc:
        logger.exception("Failed to launch training process")
        return RetrainResponse(
            success=False,
            rows_appended=rows_appended,
            message=f"Records appended but training failed to start: {exc}",
        )

    champion_challenger = None
    if champion_result is not None:
        champion_challenger = ChampionChallengerSchema(
            total_samples=champion_result.total_samples,
            min_samples_met=champion_result.min_samples_met,
            outcomes=[
                ModelOutcomeSchema(
                    model_key=outcome.model_key,
                    promoted=outcome.promoted,
                    challenger_f1=outcome.challenger_f1,
                    champion_f1=outcome.champion_f1,
                )
                for outcome in champion_result.outcomes
            ],
        )

    return RetrainResponse(
        success=success,
        rows_appended=rows_appended,
        message="Training completed successfully." if success else "Training failed.",
        stderr=error_message,
        champion_challenger=champion_challenger,
    )
