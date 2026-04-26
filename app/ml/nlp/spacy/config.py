"""spaCy configuration — backward-compatibility shim.

All spaCy settings are now consolidated in ``app.core.config.Settings``.
These module-level constants delegate to the global settings instance
so existing imports continue to work.
"""

from typing import List

from app.core.config import settings

# Paths
CSV_DIR = settings.csv_dir
AUGMENTED_INPUT_CSV_PATH = CSV_DIR / "labeled_cleaned_augmented.csv"
INPUT_CSV_PATH = (
    AUGMENTED_INPUT_CSV_PATH
    if AUGMENTED_INPUT_CSV_PATH.exists()
    else CSV_DIR / "labeled_cleaned.csv"
)
OUTPUT_CSV_PATH = CSV_DIR / "processed_nlp_data.csv"

# spaCy Model
SPACY_MODEL = settings.spacy_model

# Processing
BATCH_SIZE = settings.spacy_batch_size
DISABLE_COMPONENTS: List[str] = settings.spacy_disable_components

# Column Configuration
TEXT_COLUMNS: List[str] = settings.nlp_text_columns
