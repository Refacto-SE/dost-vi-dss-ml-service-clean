"""Configuration for synthetic data generation."""

from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import settings


@dataclass
class SynthesisConfig:
    """Configuration for synthetic low/medium viability row generation."""

    csv_dir: Path = field(default_factory=lambda: settings.csv_dir)
    input_csv: Path = field(
        default_factory=lambda: settings.csv_dir / "labeled_cleaned.csv"
    )
    output_csv: Path = field(
        default_factory=lambda: settings.csv_dir / "labeled_cleaned_augmented.csv"
    )
    num_degraded_rows: int = 0
    num_llm_rows: int = 45
    num_template_rows: int = 15
    skip_template: bool = False

    ollama_base_url: str = settings.ollama_base_url
    ollama_model: str = settings.ollama_model
    ollama_timeout: float = settings.ollama_timeout

    seed: int = 42

    dedup_threshold: float = 0.70
    max_retry_multiplier: int = 3

    def __post_init__(self) -> None:
        self.input_csv = Path(self.input_csv)
        self.output_csv = Path(self.output_csv)
        self.csv_dir = Path(self.csv_dir)
