"""Main entry point for the PCA reduction step.

Run with::

    poetry run nlp-pca

Reads ``processed_nlp_data.csv`` (written by ``poetry run nlp``), fits a
per-aspect PCA model (384 → 50 dimensions), saves each model to
``trained_models/pca_models/{aspect}_pca.pkl``, and overwrites
``processed_nlp_data.csv`` with the reduced embeddings.
"""

import logging
import logging.config
import tomllib
from pathlib import Path

from app.core.config import settings

from .config import INPUT_CSV_PATH, OUTPUT_CSV_PATH
from .pca_pipeline import PcaPipeline
from app.ml.nlp.spacy.utils import load_csv, save_csv


logger = logging.getLogger(__name__)


def main() -> None:
    """CLI entry point for ``poetry run nlp-pca``."""
    # Setup logging
    config_path = Path(__file__).parents[4] / "logging.toml"
    if config_path.is_file():
        with config_path.open("rb") as f:
            logging.config.dictConfig(tomllib.load(f))
    else:
        logging.basicConfig(level=logging.INFO)

    logger.info("Starting PCA reduction pipeline")
    logger.info("  Input  : %s", INPUT_CSV_PATH)
    logger.info("  Output : %s", OUTPUT_CSV_PATH)
    logger.info("  Aspects: %s", settings.EXPECTED_ASPECTS)

    try:
        df = load_csv(INPUT_CSV_PATH)
        logger.info("Loaded %d rows from %s", len(df), INPUT_CSV_PATH)

        pipeline = PcaPipeline()
        df = pipeline.fit_transform(df, aspects=settings.EXPECTED_ASPECTS)

        save_csv(df, OUTPUT_CSV_PATH)
        logger.info("PCA reduction complete — saved to %s", OUTPUT_CSV_PATH)

    except FileNotFoundError as exc:
        logger.error("Input file not found: %s", exc)
        raise
    except Exception as exc:
        logger.error("PCA pipeline failed: %s", exc, exc_info=True)
        raise


if __name__ == "__main__":
    main()
