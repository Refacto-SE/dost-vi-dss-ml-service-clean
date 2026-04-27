import pymupdf
import logging.config
from typing import Optional
from .extractors import (
    YearsOperatedExtractor,
    TotalWorkersExtractor,
    IFundExtractor,
    ProjectCostExtractor,
    AspectExtractor,
    OrganizationTypeExtractor,
    ProfitStatusExtractor,
    EnterpriseTypeExtractor,
    SectorExtractor,
    ProponentNameExtractor,
    EmailExtractor,
    PhoneNumberExtractor,
    AddressExtractor,
    ProjectTitleExtractor,
)
from .llm_extractors import LLMFieldExtractor, LLMFallbackRecovery
from .schemas.project import ProjectDetails
from app.core.config import settings
import pandas as pd
import os

logger = logging.getLogger(__name__)


class DocumentExtractor:
    """Main extractor for documents - handles all extraction logic"""

    def __init__(self, pdf_path: str, filename: str = "No Filename Provided"):
        self.pdf_path = pdf_path
        self.filename = filename
        self.doc = pymupdf.open(pdf_path)

        # Financial and organizational extractors
        self.years_extractor = YearsOperatedExtractor()
        self.workers_extractor = TotalWorkersExtractor()
        self.ifund_extractor = IFundExtractor()
        self.cost_extractor = ProjectCostExtractor()
        self.org_type_extractor = OrganizationTypeExtractor()
        self.profit_status_extractor = ProfitStatusExtractor()
        self.enterprise_type_extractor = EnterpriseTypeExtractor()
        self.sector_extractor = SectorExtractor()
        self.aspects_extractor = AspectExtractor()

        # Proponent and project metadata extractors
        self.proponent_name_extractor = ProponentNameExtractor()
        self.email_extractor = EmailExtractor()
        self.phone_extractor = PhoneNumberExtractor()
        self.address_extractor = AddressExtractor()
        self.title_extractor = ProjectTitleExtractor()

        # LLM fallback extractor (used when regex returns None on pages 0–3)
        self.llm_field_extractor = LLMFieldExtractor()
        self.llm_fallback_recovery = LLMFallbackRecovery(self.llm_field_extractor)

    def extract_aspects(
        self, page_index: int = 1
    ) -> tuple[str | None, str | None, str | None, str | None, str | None, str | None]:
        """
        Extract only the five aspect sections from the document.

        Reads pages from ``page_index`` onwards (where the aspects live) and
        skips all financial, organizational, and proponent extraction entirely.

        Args:
            page_index: Page to start reading from (default: 1)

        Returns:
            Tuple of (marketing, technological, management, socio_economic, environmental, financial)
            aspects, each is a str or None when not found.
        """
        logger.info(f"Extracting aspects from '{self.filename}' (page {page_index}+)")
        try:
            remaining_text = self._get_all_text(page_index)
            (
                marketing_aspect,
                technological_aspect,
                management_aspect,
                socio_economic_aspect,
                environmental_aspect,
                financial_aspect,
            ) = self.aspects_extractor.extract(remaining_text)
            return (
                marketing_aspect,
                technological_aspect,
                management_aspect,
                socio_economic_aspect,
                environmental_aspect,
                financial_aspect,
            )
        except Exception as e:
            logger.error(
                f"Aspect extraction failed for '{self.filename}': {e}", exc_info=True
            )
            return None, None, None, None, None, None

    def extract_project_details(self, page_index: int = 2) -> Optional[ProjectDetails]:
        """
        Extract all project details from the document

        This method handles ALL extraction logic including:
        - Financial details (costs, funding)
        - Organizational details (type, status, workers)
        - Project aspects (marketing, technical, etc.)
        - Proponent information (name, email, phone, address)
        - Project metadata (title)
        - LLM fallback for any fields that regex could not extract from pages 0–3

        Args:
            page_index: Page to start extracting aspects from (default: 2)

        Returns:
            ProjectDetails object with all extracted information or None on failure
        """
        logger.info(f"Extracting all project details from {self.filename}")

        try:
            # Extract from first page - financial and cost data
            page1_text = self._get_page_text(0)
            ifund = self.ifund_extractor.extract(page1_text)
            total_project_cost = self.cost_extractor.extract(page1_text)
            proponent_equity = (
                (total_project_cost - ifund)
                if total_project_cost is not None and ifund is not None
                else None
            )

            # Extract from all text - for comprehensive extraction
            all_text = self._get_all_text(0)

            profit_status = self.profit_status_extractor.extract(all_text)
            organization_type = self.org_type_extractor.extract(all_text)
            enterprise_type = self.enterprise_type_extractor.extract(all_text)
            sector = self.sector_extractor.extract(all_text)
            years_operated = self.years_extractor.extract(all_text)
            total_workers = self.workers_extractor.extract(all_text)

            # Extract proponent information
            proponent_name = self.proponent_name_extractor.extract(all_text)
            proponent_email = self.email_extractor.extract(all_text)
            proponent_phone = self.phone_extractor.extract(all_text)
            proponent_address = self.address_extractor.extract(all_text)

            # Extract project metadata
            project_title = self.title_extractor.extract(all_text)

            # ── LLM Fallback (pages 0–3 only) ────────────────────────────
            if settings.llm_extraction_fallback_enabled:
                recovered = self.llm_fallback_recovery.recover(
                    fields={
                        "project_title": project_title,
                        "proponent_name": proponent_name,
                        "years_operated": years_operated,
                        "total_workers": total_workers,
                        "ifund": ifund,
                        "total_project_cost": total_project_cost,
                        "organization_type": organization_type,
                        "profit_status": profit_status,
                        "enterprise_type": enterprise_type,
                    },
                    text=self._get_initial_pages_text(),
                    filename=self.filename,
                )
                project_title = recovered["project_title"]
                proponent_name = recovered["proponent_name"]
                years_operated = recovered["years_operated"]
                total_workers = recovered["total_workers"]
                ifund = recovered["ifund"]
                total_project_cost = recovered["total_project_cost"]
                organization_type = recovered["organization_type"]
                profit_status = recovered["profit_status"]
                enterprise_type = recovered["enterprise_type"]
                proponent_equity = recovered.get("proponent_equity", proponent_equity)
            # ── End LLM Fallback ──────────────────────────────────────────

            # Delegate aspect extraction
            (
                marketing_aspect,
                technological_aspect,
                management_aspect,
                socio_economic_aspect,
                environmental_aspect,
                financial_aspect,
            ) = self.extract_aspects(page_index)
            return ProjectDetails(
                filename=self.filename,
                # Proponent information
                proponent_name=proponent_name,
                proponent_address=proponent_address,
                proponent_email=proponent_email,
                proponent_contact_number=proponent_phone,
                # Project metadata
                project_title=project_title,
                # Financial and organizational
                profit_status=profit_status,
                enterprise_type=enterprise_type,
                sector=sector,
                organization_type=organization_type,
                years_operated=years_operated,
                total_workers=total_workers,
                ifund=ifund,
                total_project_cost=total_project_cost,
                proponent_equity=proponent_equity,
                # Aspects
                marketing_aspect=marketing_aspect,
                technological_aspect=technological_aspect,
                financial_aspect=financial_aspect,
                socio_economic_aspect=socio_economic_aspect,
                environmental_aspect=environmental_aspect,
                management_aspect=management_aspect,
            )

        except FileNotFoundError:
            logger.error(f"File not found: {self.pdf_path}")
            return None
        except Exception as e:
            logger.error(f"Extraction failed for {self.filename}: {e}", exc_info=True)
            return None

    def _needs_ocr(self, text: str) -> bool:
        """Return True if the page text should be replaced with OCR output."""
        return (
            settings.ocr_force_all_pages
            or len(text.strip()) < settings.ocr_min_text_length
        )

    def _get_initial_pages_text(self) -> str:
        """Get combined text from pages 0 to llm_extraction_max_pages (exclusive).

        Used to feed context to the LLM fallback extractor. Falls back to OCR
        per page using the same logic as _get_all_text.
        """
        end_page = min(settings.llm_extraction_max_pages, len(self.doc))
        all_text: list[str] = []
        for page_num in range(0, end_page):
            page = self.doc.load_page(page_num)
            text = str(page.get_text("text"))
            if self._needs_ocr(text):
                logger.info(
                    f"Page {page_num} of '{self.filename}' has little/no selectable "
                    "text — falling back to OCR (LLM context)."
                )
                tp = page.get_textpage_ocr(language="eng", dpi=300, full=True)
                text = str(page.get_text("text", textpage=tp))
            all_text.append(text)
        return "".join(all_text).lower()

    def _get_page_text_ocr(self, page_index: int) -> str:
        """Extract text from a specific page using Tesseract OCR as fallback."""
        logger.debug(f"Running OCR on page {page_index} of {self.filename}")
        page = self.doc.load_page(page_index)
        tp = page.get_textpage_ocr(language="eng", dpi=300, full=True)
        return str(page.get_text("text", textpage=tp))

    def _get_all_text_ocr(self, starting_page_index: int) -> str:
        """Extract text from all pages starting at index using OCR as fallback."""
        logger.debug(f"Running OCR from page {starting_page_index} of {self.filename}")
        all_text = []
        for page_num in range(starting_page_index, len(self.doc)):
            page = self.doc.load_page(page_num)
            tp = page.get_textpage_ocr(language="eng", dpi=300, full=True)
            all_text.append(str(page.get_text("text", textpage=tp)))
        return "".join(all_text)

    def _get_page_text(self, page_index: int) -> str:
        """Get text from a specific page, falling back to OCR if unparseable."""
        page = self.doc.load_page(page_index)
        text = str(page.get_text("text"))
        if self._needs_ocr(text):
            logger.info(
                f"Page {page_index} of '{self.filename}' has little/no selectable "
                "text — falling back to OCR."
            )
            text = self._get_page_text_ocr(page_index)
        return text.lower()

    def _get_all_text(self, starting_page_index: int) -> str:
        """Get the remaining text from starting page to end of document,
        falling back to OCR per page when text is unparseable."""
        all_text = []
        for page_num in range(starting_page_index, len(self.doc)):
            page = self.doc.load_page(page_num)
            text = str(page.get_text("text"))
            if self._needs_ocr(text):
                logger.info(
                    f"Page {page_num} of '{self.filename}' has little/no selectable "
                    "text — falling back to OCR."
                )
                tp = page.get_textpage_ocr(language="eng", dpi=300, full=True)
                text = str(page.get_text("text", textpage=tp))
            all_text.append(text)
        return "".join(all_text).lower()

    def close(self) -> None:
        """Close the document"""
        if not self.doc.is_closed:
            self.doc.close()

    def write_to_csv(
        self, details: ProjectDetails, filepath: str | None = None
    ) -> None:
        """Write project details to CSV file"""

        if filepath is None:
            csv_dir = settings.csv_dir
            csv_dir.mkdir(parents=True, exist_ok=True)
            filepath = str(csv_dir / "data.csv")

        df = pd.DataFrame([details.to_dict()])
        df.to_csv(filepath, mode="a", header=not os.path.exists(filepath), index=False)

    def write_to_failed_extraction_csv(self, errors) -> None:
        csv_dir = settings.csv_dir
        csv_dir.mkdir(parents=True, exist_ok=True)
        failed_csv = csv_dir / "failed_extraction.csv"

        error_str = "; ".join(errors) if isinstance(errors, list) else str(errors)
        df = pd.DataFrame([{"filename": self.filename, "errors": error_str}])
        df.to_csv(
            failed_csv, mode="a", header=not os.path.exists(failed_csv), index=False
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
