"""
Feature engineering main entry point.
CLI for running the feature engineering pipeline.
"""

import argparse
import logging
import pickle
from pathlib import Path
from app.ml.features.pipeline import FeaturePipeline
from app.core.config import settings

# Add project root to path
project_root = Path(__file__).resolve().parents[3]


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


def main():
    """Main entry point for feature engineering CLI."""
    parser = argparse.ArgumentParser(
        description="Feature Engineering Pipeline for DOST VI DSS ML Service"
    )

    parser.add_argument(
        "--input",
        type=str,
        help="Path to input CSV file",
        default=str(settings.csv_dir / "processed_nlp_data.csv"),
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Path to output CSV file",
        default=str(settings.csv_dir / "train.csv"),
    )

    parser.add_argument(
        "--builders",
        nargs="+",
        type=str,
        help="List of builder names to use (default: all)",
        default=None,
    )

    parser.add_argument(
        "--include-target",
        action="store_true",
        help="Include target column in output",
    )

    parser.add_argument(
        "--target-column",
        type=str,
        default="Status",
        help="Name of target column (default: Status)",
    )

    parser.add_argument(
        "--show-builders",
        action="store_true",
        help="Show available builders and exit",
    )

    args = parser.parse_args()

    # Show builders if requested
    if args.show_builders:
        from app.ml.features.registry import FeatureRegistry

        builders = FeatureRegistry.list_builders()
        print("\nAvailable Feature Builders:")
        for builder in builders:
            print(f"  - {builder}")
        print()
        return

    # Load data
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")

    logger.info(f"Loading data from {input_path}")
    import pandas as pd

    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} rows with {len(df.columns)} columns")

    # Initialize pipeline
    logger.info(
        f"Initializing feature pipeline with builders: {args.builders or 'all'}"
    )
    pipeline = FeaturePipeline(builder_names=args.builders)

    # Fit pipeline
    logger.info("Fitting pipeline on data")
    pipeline.fit(df)

    # Save features
    output_path = Path(args.output)
    pipeline.save_features(
        df,
        output_path,
        include_target=args.include_target,
        target_column=args.target_column,
    )

    # Persist the fitted OrganizationalFeatureBuilder so the inference extractor
    # uses the exact same encoders and scaler that were applied to the training data.
    org_builder = pipeline.builders.get("organizational")
    if org_builder is not None:
        builder_path = settings.trained_models_dir / "organizational_scaler.pkl"
        builder_path.parent.mkdir(parents=True, exist_ok=True)
        with open(builder_path, "wb") as f:
            pickle.dump(org_builder, f)
        logger.info(f"Organizational feature builder saved to {builder_path}")
    else:
        logger.warning("No 'organizational' builder found in pipeline — skipping save")

    # Show summary
    logger.info("\n" + "=" * 80)
    logger.info("FEATURE ENGINEERING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_path}")
    logger.info(f"Features generated: {len(pipeline.get_feature_names())}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
