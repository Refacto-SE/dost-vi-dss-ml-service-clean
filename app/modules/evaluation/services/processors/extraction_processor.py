"""
Extraction Processor
Simplified processor that delegates all extraction to DocumentExtractor
and enriches results with BERT embeddings and organizational feature vectors.
"""

import logging
from typing import Dict, Any, Optional
from app.modules.evaluation.dto import ProponentDto, ProjectDto
from app.ml.data.extraction.document_extractor import DocumentExtractor
from app.modules.evaluation.services.processors.bert_feature_extractor import (
    BERTFeatureExtractor,
)
from app.modules.evaluation.services.processors.organizational_feature_extractor import (
    OrganizationalFeatureExtractor,
)
from app.common.exceptions.http_exceptions import BadRequestException
from app.modules.evaluation.services.utils.normalization import normalize_company_name
from app.modules.evaluation.services.utils.file_manager import (
    create_temp_file,
    cleanup_temp_file,
)

logger = logging.getLogger(__name__)


class ExtractionProcessor:
    """
    Processor for extracting information from documents

    This class now serves as a thin wrapper around DocumentExtractor,
    which handles all the actual extraction logic, then enriches the
    result with BERT embeddings and organizational feature vectors.
    """

    def __init__(self):
        self._bert_extractor = BERTFeatureExtractor()
        self._org_extractor = OrganizationalFeatureExtractor()

    async def extract_all_details(
        self, proposal_bytes: bytes, filename: str = "No filename provided"
    ) -> Optional[Dict[str, Any]]:
        """
        Extract all project details using DocumentExtractor

        This is the main extraction method that handles everything:
        - Financial details
        - Organizational details
        - Project aspects
        - Proponent information
        - Project metadata

        Args:
            proposal_bytes: PDF file bytes
            filename: Original filename

        Returns:
            Dictionary with all extracted project details, or None on failure
        """
        temp_path = None

        try:
            temp_path, temp_file = create_temp_file(proposal_bytes)

            # Extract using DocumentExtractor
            with DocumentExtractor(temp_path, filename) as extractor:
                details = extractor.extract_project_details()

                if details and details.is_valid:
                    logger.info(
                        f"Successfully extracted all project details from {filename}"
                    )
                    extracted = details.to_dict()

                    # Enrich with BERT embeddings for aspect evaluators
                    try:
                        extracted = self._bert_extractor.enrich(extracted)
                    except Exception as e:
                        logger.warning(
                            "BERT enrichment failed, evaluators will use zero vectors: %s",
                            e,
                        )

                    # Enrich with organizational feature vector
                    try:
                        extracted = self._org_extractor.enrich(extracted)
                    except Exception as e:
                        logger.warning(
                            "Organizational feature enrichment failed: %s", e
                        )

                    return extracted
                elif details and not details.is_valid:
                    errors = details.get_errors()
                    logger.warning(f"Document '{filename}' is invalid: {errors}")
                    return None
                else:
                    logger.warning(f"Could not extract valid details from {filename}")
                    return None

        except Exception as e:
            logger.error(
                f"Failed to extract project details from {filename}: {e}", exc_info=True
            )
            return None
        finally:
            cleanup_temp_file(temp_path)

    async def extract_aspects_only(
        self, proposal_bytes: bytes, filename: str = "No filename provided"
    ) -> Optional[Dict[str, Any]]:
        """
        Extract only the five aspect sections from a document.

        Skips all financial, organizational, proponent, and metadata extraction
        as well as BERT embedding enrichment — significantly faster when only
        aspect text is needed.

        Args:
            proposal_bytes: PDF file bytes
            filename: Original filename

        Returns:
            Dictionary with keys: marketing_aspect, technological_aspect,
            financial_aspect, socio_economic_aspect, management_aspect.
            Returns None on failure.
        """
        temp_path = None
        temp_file = None
        try:
            temp_path, temp_file = create_temp_file(proposal_bytes)

            with DocumentExtractor(temp_path, filename) as extractor:
                (
                    marketing,
                    technological,
                    management,
                    socio_economic,
                    environmental,
                    financial,
                ) = extractor.extract_aspects()

            logger.info(f"Aspect-only extraction completed for '{filename}'")
            return {
                "marketing_aspect": marketing,
                "technological_aspect": technological,
                "financial_aspect": financial,
                "socio_economic_aspect": socio_economic,
                "environmental_aspect": environmental,
                "management_aspect": management,
            }

        except Exception as e:
            logger.error(
                f"Aspect-only extraction failed for '{filename}': {e}", exc_info=True
            )
            return None
        finally:
            cleanup_temp_file(temp_path)

    def extract_proponent(self, extracted_details: Dict[str, Any]) -> ProponentDto:
        """
        Extract proponent information from already-extracted details

        Args:
            extracted_details: Dictionary with all extracted details

        Returns:
            ProponentDto with proponent information
        """
        logger.info("Creating ProponentDto from extracted details")

        return ProponentDto(
            name=extracted_details.get("proponent_name") or "Unknown Organization",
            address=extracted_details.get("proponent_address") or "Address not found",
            email=extracted_details.get("proponent_email") or "no-email@example.com",
            contact_number=extracted_details.get("proponent_contact_number") or "N/A",
        )

    def extract_metadata(self, extracted_details: Dict[str, Any]) -> ProjectDto:
        """
        Extract project metadata from already-extracted details

        Args:
            extracted_details: Dictionary with all extracted details

        Returns:
            ProjectDto with project metadata
        """
        logger.info("Creating ProjectDto from extracted details")

        # Format budget
        budget = extracted_details.get("ifund")
        budget_str = "0"
        if budget is not None and budget > 0:
            budget_str = f"{budget}"
        # Sector from enterprise type
        sector = extracted_details.get("sector") or "Unknown"

        # Project title
        title = extracted_details.get("project_title") or "Untitled Project"

        return ProjectDto(
            project_title=title,
            budget=budget_str,
            sector=sector,
        )

    async def extract_proponent_name_from_bytes(
        self, document_bytes: bytes, filename: str = "Document"
    ) -> Optional[str]:
        """
        Extract the proponent/company name from a document's bytes.

        Uses DocumentExtractor + ProponentNameExtractor to pull the company/proponent
        name from the document. This reuses the existing extractor patterns.

        Args:
            document_bytes: PDF file bytes
            filename: Original filename for logging

        Returns:
            Proponent name if found, None otherwise
        """
        temp_path = None

        try:
            temp_path, temp_file = create_temp_file(document_bytes)

            with DocumentExtractor(temp_path, filename) as extractor:
                first_page_text = extractor._get_page_text_ocr(0)
                proponent_name = extractor.proponent_name_extractor.extract(
                    first_page_text
                )

            logger.info(f"Extracted proponent name from '{filename}': {proponent_name}")
            return proponent_name

        except Exception as e:
            logger.error(
                f"Failed to extract proponent name from '{filename}': {e}",
                exc_info=True,
            )
            return None
        finally:
            cleanup_temp_file(temp_path)

    def validate_proponent_match(
        self, proposal_name: Optional[str], tna_name: Optional[str]
    ) -> None:
        """
        Validate that proponent names match across proposal and TNA documents.

        Normalizes both names (lowercase, strip punctuation/extra whitespace)
        then compares.

        Args:
            proposal_name: Proponent name from proposal document
            tna_name: Proponent name from TNA document

        Raises:
            BadRequestException: If names don't match after normalization
        """
        if not proposal_name or not tna_name:
            logger.info(
                "Skipping proponent match validation due to missing name extraction."
            )
            return

        normalized_proposal = normalize_company_name(proposal_name)
        normalized_tna = normalize_company_name(tna_name)

        logger.info(
            f"Comparing normalized proponent names: "
            f"proposal='{normalized_proposal}' vs tna='{normalized_tna}'"
        )

        if normalized_proposal != normalized_tna:
            raise BadRequestException(
                detail=(
                    f"Proponent name mismatch: Proposal contains '{proposal_name}' "
                    f"but TNA document contains '{tna_name}'. "
                    f"Please ensure the documents are for the same proponent."
                )
            )
