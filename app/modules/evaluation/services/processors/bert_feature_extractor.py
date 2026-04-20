"""
BERT Feature Extractor
Generates BERT embeddings for aspect texts at inference time.
Uses the shared NLP pipeline's BERTEmbeddingService.
"""

import logging
from typing import Any, Dict

import numpy as np

from app.core.config import settings
from app.ml.nlp.bert.embeddings import BERTEmbeddingService
from app.ml.nlp.pca import load_pca_model
from app.modules.evaluation.constants import ASPECT_FIELDS, set_bert_embedding_dim

logger = logging.getLogger(__name__)
PCA_MODELS_DIR = settings.trained_models_dir / "pca_models"

_bert_service: BERTEmbeddingService | None = None


def _get_bert_service() -> BERTEmbeddingService:
    """Lazily load and cache the BERT embedding service."""
    global _bert_service
    if _bert_service is None:
        logger.info("Loading BERT embedding service for inference…")
        _bert_service = BERTEmbeddingService()
        set_bert_embedding_dim(_bert_service.embedding_dimension)
        logger.info(
            f"BERT embedding service ready (dim={_bert_service.embedding_dimension})"
        )
    return _bert_service


class BERTFeatureExtractor:
    """Enriches extracted details with BERT embeddings for every aspect."""

    @staticmethod
    def _apply_pca_if_available(vec: np.ndarray, aspect_name: str) -> np.ndarray:
        """Apply a pre-fitted PCA model for the given aspect if present."""
        pca_path = PCA_MODELS_DIR / f"{aspect_name}_pca.pkl"
        if not pca_path.exists():
            logger.warning(f"PCA model not found at {pca_path}, using raw embedding")
            return vec

        try:
            pca_model: Any = load_pca_model(pca_path)
            if pca_model is None:
                logger.warning(
                    f"PCA transform failed for {aspect_name}, using raw embedding: model unavailable"
                )
                return vec

            reshaped_vec = np.array(vec).reshape(1, -1)
            return pca_model.transform(reshaped_vec)[0]
        except Exception as exc:
            logger.warning(
                f"PCA transform failed for {aspect_name}, using raw embedding: {exc}"
            )
            return vec

    def enrich(self, extracted_details: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate BERT embeddings for each aspect text and add them to the dict.

        Args:
            extracted_details: Dictionary produced by DocumentExtractor.to_dict()

        Returns:
            The same dictionary, augmented with ``*_bert_embeddings`` keys.
        """
        service = _get_bert_service()
        dim = service.embedding_dimension

        for text_key, emb_key in ASPECT_FIELDS:
            aspect_name = text_key.removesuffix("_aspect")
            text: str = extracted_details.get(text_key) or ""
            if text.strip():
                raw_embedding: np.ndarray = service.generate_embeddings(text)
            else:
                raw_embedding = np.zeros(dim, dtype=np.float32)

            extracted_details[emb_key] = self._apply_pca_if_available(
                raw_embedding,
                aspect_name,
            )

        logger.info(
            f"BERT embeddings generated for {len(ASPECT_FIELDS)} aspects (dim={dim})"
        )
        return extracted_details
