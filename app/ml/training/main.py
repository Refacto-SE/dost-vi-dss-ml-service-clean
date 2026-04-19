"""
Main training pipeline for hierarchical ML model.

This script orchestrates the complete training process:
1. Load and prepare data (target variable driven by config)
2. Train 5 aspect-specific models
3. Train 1 organizational model
4. Train final decision model / meta-model

Target variable is configured via TargetConfig:
- TargetVariable.STATUS: predict project status (default)
- TargetVariable.rate_of_refund: predict rate_of_refund performance class
"""

from dataclasses import dataclass
import logging
import shutil

from pathlib import Path

from app.ml.training.aspect_model_trainer import AspectModelTrainer
from app.ml.training.config import TrainingPipelineConfig
from app.ml.training.data_loader import DataLoader
from app.ml.training.final_decision_model_trainer import FinalDecisionModelTrainer
from app.ml.training.organizational_model_trainer import OrganizationalModelTrainer
from app.ml.training.champion_store import (
    challenger_wins,
    read_champion_metrics,
    write_champion_metrics,
)
from app.core.config import settings

# Add project root to path
project_root = Path(__file__).resolve().parents[3]


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("training.log")],
)

logger = logging.getLogger(__name__)

MODEL_FILENAME = "model.pkl"
BACKUP_MODEL_FILENAME = "model_champion_backup.pkl"


@dataclass
class ModelOutcome:
    model_key: str
    promoted: bool
    challenger_f1: float
    champion_f1: float | None


@dataclass
class ChampionChallengerResult:
    total_samples: int
    min_samples_met: bool
    outcomes: list[ModelOutcome]


@dataclass
class _TrainedModel:
    model_key: str
    output_dir: Path
    best_model_name: str | None
    evaluation_results: dict


def _extract_best_f1_from_metrics(metrics: dict | None) -> float | None:
    if not metrics:
        return None
    score = metrics.get("best_f1_weighted")
    if score is None:
        return None
    return float(score)


def _backup_champion_model(output_dir: Path) -> None:
    model_path = output_dir / MODEL_FILENAME
    backup_path = output_dir / BACKUP_MODEL_FILENAME
    if model_path.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_path, backup_path)


def _restore_champion_model(output_dir: Path) -> None:
    model_path = output_dir / MODEL_FILENAME
    backup_path = output_dir / BACKUP_MODEL_FILENAME
    if backup_path.exists():
        shutil.copy2(backup_path, model_path)
    elif model_path.exists():
        # No prior champion existed; avoid deploying unpromoted challenger artifact.
        model_path.unlink()


def _cleanup_backup(output_dir: Path) -> None:
    backup_path = output_dir / BACKUP_MODEL_FILENAME
    if backup_path.exists():
        backup_path.unlink()


def main(
    pipeline_config: TrainingPipelineConfig | None = None,
) -> ChampionChallengerResult:
    """Execute the complete hierarchical training pipeline.

    Args:
        pipeline_config: Pipeline configuration. Uses defaults if None.
    """
    config = pipeline_config or TrainingPipelineConfig()

    logger.info("=" * 80)
    logger.info("HIERARCHICAL ML TRAINING PIPELINE")
    logger.info("=" * 80)

    DATA_PATH = project_root / config.data_path
    MODELS_DIR = project_root / config.models_output_dir
    MODEL_CFG = config.model_config
    TEST_SIZE = MODEL_CFG.test_size

    logger.info(f"Data path: {DATA_PATH}")
    logger.info(f"Models directory: {MODELS_DIR}")
    logger.info(f"Target variable: {config.target_config.target.value}")
    logger.info(f"Random state: {MODEL_CFG.random_state}")
    logger.info(f"Test size: {TEST_SIZE}")

    # =========================================================================
    # STEP 1: Load and Prepare Data
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: DATA LOADING AND PREPARATION")
    logger.info("=" * 80)

    data_loader = DataLoader(
        data_path=str(DATA_PATH),
        target_config=config.target_config,
        test_size=TEST_SIZE,
        random_state=MODEL_CFG.random_state,
    )

    data_loader.prepare_all()
    total_samples = len(data_loader.df) if data_loader.df is not None else 0

    model_directories = [
        MODELS_DIR / "aspect_models" / aspect for aspect in DataLoader.ASPECTS
    ]
    model_directories.extend(
        [
            MODELS_DIR / "organizational_model",
            MODELS_DIR / "final_decision_model",
        ]
    )

    for output_dir in model_directories:
        _backup_champion_model(output_dir)

    # =========================================================================
    # STEP 2: Train Aspect-Specific Models
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: TRAINING ASPECT-SPECIFIC MODELS")
    logger.info("=" * 80)

    aspect_trainers = {}
    trained_models: list[_TrainedModel] = []

    for aspect in DataLoader.ASPECTS:
        logger.info(f"\n{'─' * 80}")
        logger.info(f"Training {aspect.upper()} aspect model")
        logger.info(f"{'─' * 80}")

        X_train, X_test, y_train, y_test = data_loader.get_split(f"{aspect}_aspect")

        trainer = AspectModelTrainer(aspect_name=aspect, model_config=MODEL_CFG)
        trainer.train(X_train, y_train, X_test, y_test)

        output_dir = MODELS_DIR / "aspect_models" / aspect
        trainer.save_model(output_dir)
        trained_models.append(
            _TrainedModel(
                model_key=f"aspect/{aspect}",
                output_dir=output_dir,
                best_model_name=trainer.best_model_name,
                evaluation_results=trainer.evaluation_results,
            )
        )

        aspect_trainers[aspect] = trainer
        logger.info(f"✓ {aspect.capitalize()} model training complete")

    # =========================================================================
    # STEP 3: Train Organizational Model
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: TRAINING ORGANIZATIONAL MODEL")
    logger.info("=" * 80)

    X_train_org, X_test_org, y_train_org, y_test_org = data_loader.get_split(
        "organizational"
    )

    org_trainer = OrganizationalModelTrainer(model_config=MODEL_CFG)
    org_trainer.train(X_train_org, y_train_org, X_test_org, y_test_org)

    org_output_dir = MODELS_DIR / "organizational_model"
    org_trainer.save_model(org_output_dir)
    trained_models.append(
        _TrainedModel(
            model_key="organizational",
            output_dir=org_output_dir,
            best_model_name=org_trainer.best_model_name,
            evaluation_results=org_trainer.evaluation_results,
        )
    )
    logger.info("✓ Organizational model training complete")

    # =========================================================================
    # STEP 4: Generate Meta-Features (Stage 2 Training Data)
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: GENERATING META-FEATURES FOR FINAL MODEL")
    logger.info("=" * 80)

    train_aspect_probas = {}
    test_aspect_probas = {}

    for aspect in DataLoader.ASPECTS:
        X_train, X_test, _, _ = data_loader.get_split(f"{aspect}_aspect")

        trainer = aspect_trainers[aspect]
        train_proba = trainer.predict_proba(X_train)
        test_proba = trainer.predict_proba(X_test)

        train_aspect_probas[aspect] = train_proba
        test_aspect_probas[aspect] = test_proba

        logger.info(
            f"  {aspect}: train_proba={train_proba.shape}, "
            f"test_proba={test_proba.shape}"
        )

    train_org_proba = org_trainer.predict_proba(X_train_org)
    test_org_proba = org_trainer.predict_proba(X_test_org)

    logger.info(
        f"  organizational: train_proba={train_org_proba.shape}, "
        f"test_proba={test_org_proba.shape}"
    )

    # =========================================================================
    # STEP 5: Train Final Decision Model (Meta-Model)
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: TRAINING FINAL DECISION MODEL (META-MODEL)")
    logger.info("=" * 80)

    final_trainer = FinalDecisionModelTrainer(model_config=MODEL_CFG)

    X_train_meta = final_trainer.prepare_meta_features(
        train_aspect_probas, train_org_proba
    )
    X_test_meta = final_trainer.prepare_meta_features(
        test_aspect_probas, test_org_proba
    )

    _, _, y_train_final, y_test_final = data_loader.get_split(
        f"{DataLoader.ASPECTS[0]}_aspect"
    )

    final_trainer.train(X_train_meta, y_train_final, X_test_meta, y_test_final)

    final_output_dir = MODELS_DIR / "final_decision_model"
    final_trainer.save_model(final_output_dir)
    trained_models.append(
        _TrainedModel(
            model_key="final",
            output_dir=final_output_dir,
            best_model_name=final_trainer.best_model_name,
            evaluation_results=final_trainer.evaluation_results,
        )
    )
    logger.info("✓ Final decision model training complete")

    # =========================================================================
    # STEP 6: Champion-Challenger Deployment Gate
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: CHAMPION-CHALLENGER DEPLOYMENT")
    logger.info("=" * 80)

    outcomes: list[ModelOutcome] = []
    min_samples = settings.champion_min_samples
    threshold = settings.champion_metric_threshold
    min_samples_met = total_samples >= min_samples

    logger.info(
        "Champion gate: total_samples=%d, min_samples=%d, threshold=%.4f",
        total_samples,
        min_samples,
        threshold,
    )

    for trained in trained_models:
        champion_metrics = read_champion_metrics(trained.output_dir)
        challenger_f1 = _extract_best_f1_from_metrics(trained.evaluation_results) or 0.0
        champion_f1 = _extract_best_f1_from_metrics(champion_metrics)

        promoted = challenger_wins(
            challenger_f1=challenger_f1,
            champion_metrics=champion_metrics,
            threshold=threshold,
            total_samples=total_samples,
            min_samples=min_samples,
        )

        if promoted:
            write_champion_metrics(
                trained.output_dir,
                {
                    "best_f1_weighted": challenger_f1,
                    "best_model": trained.best_model_name,
                    "train_samples": total_samples,
                },
            )
            logger.info(
                "✓ Promoted challenger for %s (challenger=%.4f, champion=%s)",
                trained.model_key,
                challenger_f1,
                f"{champion_f1:.4f}" if champion_f1 is not None else "none",
            )
        else:
            _restore_champion_model(trained.output_dir)
            logger.info(
                "↺ Kept champion for %s (challenger=%.4f, champion=%s)",
                trained.model_key,
                challenger_f1,
                f"{champion_f1:.4f}" if champion_f1 is not None else "none",
            )

        outcomes.append(
            ModelOutcome(
                model_key=trained.model_key,
                promoted=promoted,
                challenger_f1=challenger_f1,
                champion_f1=champion_f1,
            )
        )

    for output_dir in model_directories:
        _cleanup_backup(output_dir)

    # =========================================================================
    # TRAINING COMPLETE
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("🎉 TRAINING PIPELINE COMPLETE")
    logger.info("=" * 80)

    target_name = config.target_config.target.value
    logger.info(f"\nTarget variable: {target_name}")
    logger.info("\nModel Summary:")
    logger.info(f"  📁 Models directory: {MODELS_DIR}")
    logger.info(f"\n  ✓ Aspect Models ({len(aspect_trainers)}):")
    for aspect, trainer in aspect_trainers.items():
        logger.info(
            f"    - {aspect}: {trainer.best_model_name} (F1: {trainer.best_score:.4f})"
        )

    logger.info("\n  ✓ Organizational Model:")
    logger.info(
        f"    - {org_trainer.best_model_name} (F1: {org_trainer.best_score:.4f})"
    )

    logger.info(f"\n  ✓ Final Decision Model (target: {target_name}):")
    logger.info(
        f"    - {final_trainer.best_model_name} (F1: {final_trainer.best_score:.4f})"
    )

    logger.info("\n" + "=" * 80)
    logger.info("All models saved successfully!")
    logger.info("=" * 80)

    return ChampionChallengerResult(
        total_samples=total_samples,
        min_samples_met=min_samples_met,
        outcomes=outcomes,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Training pipeline failed: {e}", exc_info=True)
