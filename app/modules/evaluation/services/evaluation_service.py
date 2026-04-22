"""
Evaluation Service
Business logic for project evaluation
Orchestrates processors to evaluate project proposals
"""

import logging

from app.modules.evaluation.dto import EvaluationRecordDto
from app.modules.evaluation.services.processors import (
    FileProcessor,
    ExtractionProcessor,
    SectionProcessor,
    MetaProcessor,
)
from app.modules.evaluation.services.final_decision_service import DecisionService
from app.common.exceptions.http_exceptions import (
    BadRequestException,
    InternalServerException,
)

logger = logging.getLogger(__name__)


class EvaluationService:
    """
    Evaluation service - handles project evaluation logic
    Orchestrates processors to evaluate project proposals
    """

    def __init__(self):
        """Initialize the evaluation service with all processors"""
        self.file_processor = FileProcessor()
        self.extraction_processor = ExtractionProcessor()
        self.section_processor = SectionProcessor()
        self.meta_processor = MetaProcessor()
        self.decision_service = DecisionService()

    async def evaluate_project(
        self,
        proposal_content: str,
        tna_content: str,
    ) -> dict:
        """
        Evaluate a project based on proposal and TNA documents

        Args:
            proposal_content: Base64 encoded proposal document
            tna_content: Base64 encoded TNA document

        Returns:
            dict: Evaluation results

        Raises:
            BadRequestException: If input validation fails
            InternalServerException: If evaluation processing fails
        """
        try:
            logger.info("Starting project evaluation")

            # Step 1: Decode base64 files
            proposal_bytes, tna_bytes = self.file_processor.decode_files(
                proposal_content, tna_content
            )

            # Step 2: Extract ALL details using DocumentExtractor
            # This handles: financial, organizational, aspects, proponent, and metadata
            proposal_extracted_details = (
                await self.extraction_processor.extract_all_details(
                    proposal_bytes, filename="Proposal Document"
                )
            )
            tna_extracted_details = (
                await self.extraction_processor.extract_aspects_only(tna_bytes)
            )

            if not proposal_extracted_details:
                raise BadRequestException(
                    "Failed to extract project details from project proposal document"
                )

            if not tna_extracted_details:
                raise BadRequestException(
                    "Failed to extract project details from tna document"
                )

            # Step 2b: Validate proponent names match across documents
            logger.info("Validating proponent name match between documents")
            tna_proponent_name = (
                await self.extraction_processor.extract_proponent_name_from_bytes(
                    tna_bytes, filename="TNA Document"
                )
            )

            self.extraction_processor.validate_proponent_match(
                proposal_name=proposal_extracted_details.get("proponent_name"),
                tna_name=tna_proponent_name,
            )

            # Step 3: Extract proponent information from extracted details
            proponent = self.extraction_processor.extract_proponent(
                proposal_extracted_details
            )

            # Step 4: Extract project metadata from extracted details
            metadata = self.extraction_processor.extract_metadata(
                proposal_extracted_details
            )

            # Step 5: Evaluate sections
            sections = await self.section_processor.evaluate_sections(
                proposal_extracted_details, tna_extracted_details
            )

            # Step 5b: Get marketing probabilities for decision model
            marketing_probas = self.section_processor.get_marketing_probas(
                proposal_extracted_details
            )
            section_probas = {}
            if marketing_probas is not None:
                section_probas["marketing"] = marketing_probas

            # Step 6: Use the final decision model for meta-evaluation
            overall_score, overall_confidence = self.decision_service.predict(
                sections, section_probas
            )
            status_label = self.meta_processor.determine_status_label(overall_score)
            logger.info(
                "Decision model prediction: score=%.1f, confidence=%.1f, status=%s",
                overall_score,
                overall_confidence,
                status_label,
            )

            # Step 7: Generate AI analysis summary
            ai_summary = await self.meta_processor.generate_ai_summary(
                sections, overall_score
            )

            # Step 8: Generate recommendation summary
            recommendation_summary = (
                await self.meta_processor.generate_recommendation_summary(
                    overall_score, sections
                )
            )

            # Step 9: Create meta evaluation
            meta_evaluation = self.meta_processor.create_meta_evaluation(
                overall_score,
                overall_confidence,
                status_label,
                recommendation_summary,
            )

            logger.info("Project evaluation completed successfully")

            # Build the raw-input record (org features + aspect texts, no embeddings)
            p = proposal_extracted_details
            record = EvaluationRecordDto(
                profit_status=p.get("profit_status") or "profit",
                organization_type=p.get("organization_type") or "single",
                enterprise_type=p.get("enterprise_type") or "micro",
                years_operated=int(p.get("years_operated") or 0),
                total_workers=int(p.get("total_workers") or 0),
                ifund=float(p.get("ifund") or 0.0),
                total_project_cost=float(p.get("total_project_cost") or 0.0),
                proponent_equity=float(p.get("proponent_equity") or 0.0),
                marketing_aspect=p.get("marketing_aspect") or "",
                technological_aspect=p.get("technological_aspect") or "",
                financial_aspect=p.get("financial_aspect") or "",
                management_aspect=p.get("management_aspect") or "",
                socio_economic_aspect=p.get("socio_economic_aspect") or "",
                environmental_aspect=p.get("environmental_aspect") or "",
            )

            return {
                "proponent": proponent,
                "project": metadata,
                "sections": sections,
                "meta_evaluation": meta_evaluation,
                "analysis_summary": ai_summary,
                "record": record,
            }

        except BadRequestException:
            raise
        except Exception as e:
            logger.error(f"Evaluation failed: {e}", exc_info=True)
            raise InternalServerException(f"Evaluation failed: {str(e)}")


evaluation_service = EvaluationService()
