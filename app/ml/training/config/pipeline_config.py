"""
Training pipeline configuration.

Master configuration that orchestrates all component configurations for the
complete hierarchical training pipeline.
"""

from dataclasses import dataclass, field
from typing import Optional

from app.core.config import settings
from app.ml.training.config.aspect_config import AspectConfig
from app.ml.training.config.final_decision_config import FinalDecisionConfig
from app.ml.training.config.grid_search_config import GridSearchConfig
from app.ml.training.config.model_config import ModelConfig
from app.ml.training.config.organizational_config import OrganizationalConfig
from app.ml.training.config.target_config import TargetConfig


@dataclass
class TrainingPipelineConfig:
    """Master configuration for the entire training pipeline."""

    # Data paths
    data_path: str = field(default_factory=lambda: str(settings.csv_dir / "train.csv"))
    models_output_dir: str = field(default_factory=lambda: settings.model_path)

    # Target variable configuration
    target_config: TargetConfig = field(default_factory=TargetConfig)

    # General settings
    model_config: ModelConfig = field(default_factory=ModelConfig)
    grid_search_config: GridSearchConfig = field(default_factory=GridSearchConfig)

    # Enable/disable grid search globally
    enable_grid_search: bool = True

    # Logging
    save_training_logs: bool = True
    log_file: str = "training.log"

    # Performance
    use_parallel_training: bool = True  # Train aspect models in parallel
    max_workers: Optional[int] = None  # None = use all cores

    def get_aspect_config(self, aspect_name: str) -> AspectConfig:
        """Create aspect configuration with global settings.

        Args:
            aspect_name: Name of the aspect

        Returns:
            AspectConfig instance
        """
        return AspectConfig(
            aspect_name=aspect_name, use_grid_search=self.enable_grid_search
        )

    def get_organizational_config(self) -> OrganizationalConfig:
        """Create organizational configuration with global settings.

        Returns:
            OrganizationalConfig instance
        """
        return OrganizationalConfig(use_grid_search=self.enable_grid_search)

    def get_final_decision_config(self) -> FinalDecisionConfig:
        """Create final decision configuration with global settings.

        Returns:
            FinalDecisionConfig instance
        """
        return FinalDecisionConfig(use_grid_search=self.enable_grid_search)


__all__ = ["TrainingPipelineConfig"]
