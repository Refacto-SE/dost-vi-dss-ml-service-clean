from ..base_extractor import BaseExtractor
import re


class AspectExtractor(BaseExtractor):
    """Extract aspects texts"""

    MARKETING_ASPECT_REGEX = r"(marketing aspects?)([\s\S]*?)(?=\n[A-Z ]+ ASPECTS?|\Z)"
    TECHNOLOGICAL_ASPECT_REGEX = r"(technological aspects?|technical aspects?)([\s\S]*?)(?=\n[A-Z ]+ ASPECTS?|\Z)"
    MANAGEMENT_ASPECT_REGEX = r"(management(?:/administrative)? aspects?|administrative aspects?)([\s\S]*?)(?=\n[A-Z ]+ ASPECTS?|\Z)"
    SOCIOECONOMIC_ASPECT_REGEX = (
        r"(socio-?economic aspects?|expected output)([\s\S]*?)(?=\n[A-Z ]+ ASPECTS?|\Z)"
    )
    ENVIROMENTAL_ASPECT_REGEX = r"(environmental?|waste management(?:/disposal)?|environmental management)([\s\S]*?)(?=\n[A-Z ]+ ASPECTS?|\Z)"
    FINANCIAL_ASPECT_REGEX = r"(financial aspects?)([\s\S]*?)(?=\n[A-Z ]+ ASPECTS?|\Z)"

    def extract(
        self, text: str
    ) -> tuple[str | None, str | None, str | None, str | None, str | None, str | None]:
        """Extract all aspects from the text."""
        normalized_text = re.sub(r"\s+", " ", text)
        normalized_text = re.sub(r"\s*\n\s*", "\n", normalized_text)

        # document parts
        marketing = self._extract_aspect(normalized_text, self.MARKETING_ASPECT_REGEX)
        technological = self._extract_aspect(
            normalized_text, self.TECHNOLOGICAL_ASPECT_REGEX
        )
        management = self._extract_aspect(normalized_text, self.MANAGEMENT_ASPECT_REGEX)
        socioeconomic = self._extract_aspect(
            normalized_text, self.SOCIOECONOMIC_ASPECT_REGEX
        )
        environmental = self._extract_aspect(
            normalized_text, self.ENVIROMENTAL_ASPECT_REGEX
        )
        financial = self._extract_aspect(normalized_text, self.FINANCIAL_ASPECT_REGEX)
        return (
            marketing,
            technological,
            management,
            socioeconomic,
            environmental,
            financial,
        )

    def _extract_aspect(self, text: str, regex: str) -> str | None:
        """Extract text matching the given regex pattern."""
        match = re.search(regex, text)
        if match and match.lastindex is not None and match.lastindex >= 2:
            extracted = match.group(2).strip()
            cleaned = self._clean_text(extracted)
            return cleaned if cleaned else None
        return None

    def _clean_text(self, text: str) -> str:
        """This should clean the return text, removes symbols, extra spaces"""

        # Keep alphanumeric, spaces, and sentence-ending punctuation
        # Remove symbols that don't contribute to semantic meaning
        text = re.sub(r"[^\w\s.,!?;:\-]", "", text)

        # Normalize whitespace - preserve sentence boundaries
        text = re.sub(r"[ \t]+", " ", text)

        # Normalize newlines to periods for sentence boundary
        text = re.sub(r"\n+", ". ", text)

        # Clean up multiple periods
        text = re.sub(r"\.{2,}", ".", text)

        # Remove spaces before punctuation
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)

        # Ensure space after punctuation for sentence segmentation
        text = re.sub(r"([.,!?;:])([^\s])", r"\1 \2", text)

        # Remove multiple spaces
        text = re.sub(r"\s+", " ", text)

        return text.strip()
