"""PCA configuration constants."""

from app.core.config import settings

# Number of principal components to retain
PCA_N_COMPONENTS: int = 50

# Where fitted PCA models are persisted — one file per aspect
PCA_MODELS_DIR = settings.trained_models_dir / "pca_models"

# CSV paths (PCA step reads the NLP output and overwrites it in-place)
INPUT_CSV_PATH = settings.csv_dir / "processed_nlp_data.csv"
OUTPUT_CSV_PATH = settings.csv_dir / "processed_nlp_data.csv"
