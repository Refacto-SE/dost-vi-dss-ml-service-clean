"""
LLM Fallback Recovery
Collects fields that regex extraction missed, delegates to LLMFieldExtractor,
and merges recovered values (including proponent_equity recalculation) back
into the caller's field dict.
"""

import logging
from typing import Any

from app.core.config import Settings
from .llm_field_extractor import LLMFieldExtractor

logger = logging.getLogger(__name__)
settings = Settings()


class LLMFallbackRecovery:
    """Mediator that drives the LLM fallback step for document field extraction.

    Responsibilities:
    - Identify which fields in the provided dict are ``None``.
    - Invoke :class:`LLMFieldExtractor` for those fields.
    - Merge recovered values back, recalculating ``proponent_equity`` when
      either ``ifund`` or ``total_project_cost`` is recovered.

    Usage::

        recovery = LLMFallbackRecovery(llm_field_extractor)
        fields = recovery.recover(
            fields={
                "project_title": None,
                "ifund": 1_500_000.0,
                ...
            },
            text=initial_pages_text,
            filename="example.pdf",
        )
        project_title = fields["project_title"]
        proponent_equity = fields.get("proponent_equity")
    """

    def __init__(self, llm_field_extractor: LLMFieldExtractor) -> None:
        self._extractor = llm_field_extractor

    def recover(
        self,
        fields: dict[str, Any],
        text: str,
        filename: str = "",
    ) -> dict[str, Any]:
        """Run LLM fallback for any ``None`` field in *fields*.

        Args:
            fields: Dict of field_name -> current value (``None`` = missing).
                    Must include all keys in ``settings.RECOVERABLE_FIELDS`` that the
                    caller wants to attempt recovery for.
            text: Raw text from the initial pages of the document.
            filename: Used only for log messages.

        Returns:
            A copy of *fields* with recovered values merged in.
            ``proponent_equity`` is recalculated if ``ifund`` or
            ``total_project_cost`` was recovered.
        """
        missing: dict[str, None] = {
            key: None for key in settings.RECOVERABLE_FIELDS if fields.get(key) is None
        }

        if not missing:
            return dict(fields)

        logger.info(
            "Attempting LLM fallback for '%s' (%d field(s)): %s",
            filename,
            len(missing),
            list(missing.keys()),
        )

        recovered = self._extractor.extract_fields(missing, text)

        result = dict(fields)
        for key in settings.RECOVERABLE_FIELDS:
            if recovered.get(key) is not None:
                result[key] = recovered[key]

        # Recalculate proponent_equity whenever ifund or total_project_cost changes.
        ifund = result.get("ifund")
        total_project_cost = result.get("total_project_cost")
        if ifund is not None and total_project_cost is not None:
            result["proponent_equity"] = total_project_cost - ifund

        return result
