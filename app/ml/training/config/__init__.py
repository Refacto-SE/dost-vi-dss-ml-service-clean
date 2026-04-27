"""
Training configuration module.

This package provides configuration classes for all aspects of model training,
including hyperparameter grid search, aspect-specific settings, and pipeline configuration.

All configurations use dataclasses for type safety and immutability.
"""

from app.ml.training.config.aspect_config import AspectConfig
from app.ml.training.config.grid_search_config import GridSearchConfig
from app.ml.training.config.model_config import ModelConfig
from app.ml.training.config.organizational_config import OrganizationalConfig
from app.ml.training.config.pipeline_config import TrainingPipelineConfig
from app.ml.training.config.target_config import TargetConfig, TargetVariable

__all__ = [
    "AspectConfig",
    "GridSearchConfig",
    "ModelConfig",
    "OrganizationalConfig",
    "TargetConfig",
    "TargetVariable",
    "TrainingPipelineConfig",
]
