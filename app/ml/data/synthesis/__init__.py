"""Synthetic data augmentation module."""

from .config import SynthesisConfig
from .degrader import TextDegrader
from .main import main
from .ollama_generator import OllamaGenerator
from .synthesizer import DataSynthesizer

__all__ = [
    "SynthesisConfig",
    "TextDegrader",
    "OllamaGenerator",
    "DataSynthesizer",
    "main",
]
