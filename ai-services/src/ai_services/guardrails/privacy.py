"""Mask transcript PII locally before constructing text intended for external indexing."""

from collections.abc import Mapping
from typing import ClassVar, Protocol

import spacy
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import SpacyNlpEngine
from presidio_analyzer.predefined_recognizers import EmailRecognizer
from presidio_anonymizer import AnonymizerEngine


class PrivacyError(RuntimeError):
    """Stop preparation when the configured local PII protection cannot be applied."""


class TextMasker(Protocol):
    """Define the local masking boundary used by preparation and offline tests."""

    def mask(self, text: str) -> str:
        """Return protected text without making network requests."""
        ...


class OfflineSpacyEngine(SpacyNlpEngine):
    """Load an installed language package without Presidio's automatic model downloader."""

    def load(self) -> None:
        """Load only configured local spaCy packages and fail if an asset is unavailable."""
        self.nlp = {model["lang_code"]: spacy.load(model["model_name"]) for model in self.models}


class OfflineEmailRecognizer(EmailRecognizer):
    """Keep Presidio email patterns without a network-based public suffix validation step."""

    def validate_result(self, pattern_text: str):
        """Accept pattern candidates at their normal score, including private-domain email addresses."""
        return


class PresidioMasker:
    """Use local NER and pattern recognizers for an explicit set of identifying entities."""

    entities: ClassVar[list[str]] = [
        "PERSON",
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "IP_ADDRESS",
        "CREDIT_CARD",
        "IBAN_CODE",
        "US_SSN",
    ]

    def __init__(self, model: str = "en_core_web_sm"):
        """Load local assets only and hide exceptions that could contain transcript content."""
        try:
            engine = OfflineSpacyEngine(models=[{"lang_code": "en", "model_name": model}])
            engine.load()
            self.analyzer = AnalyzerEngine(nlp_engine=engine, supported_languages=["en"])
            self.analyzer.registry.remove_recognizer("EmailRecognizer")
            self.analyzer.registry.add_recognizer(OfflineEmailRecognizer())
            self.anonymizer = AnonymizerEngine()
        except Exception:  # noqa: BLE001 - provider errors may contain sensitive local paths or text.
            raise PrivacyError(
                "Local PII model is unavailable. Install the configured PRESIDIO_LANGUAGE_MODEL "
                "in the backend environment before preparing transcripts; no text was sent externally."
            ) from None

    def mask(self, text: str) -> str:
        """Replace detected identifying spans while leaving meeting timing and source coordinates intact."""
        try:
            results = self.analyzer.analyze(text=text, language="en", entities=self.entities)
            return self.anonymizer.anonymize(text=text, analyzer_results=results).text
        except Exception:  # noqa: BLE001 - never expose an NLP error containing transcript text.
            raise PrivacyError(
                "Local PII masking failed; transcript preparation stopped."
            ) from None


def build_masker(config: Mapping) -> TextMasker:
    """Require the explicit masking policy and never silently fall back to unprotected text."""
    if config.get("PII_POLICY", "mask") != "mask":
        raise PrivacyError("PII_POLICY must be mask for transcript ingestion.")
    return PresidioMasker(config.get("PRESIDIO_LANGUAGE_MODEL") or "en_core_web_sm")
