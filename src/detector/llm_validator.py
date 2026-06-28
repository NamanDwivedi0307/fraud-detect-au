import fitz
import re
from transformers import pipeline


class LLMValidator:
    """
    Layer 3 — LLM Cross-Validator
    Extracts text from document and uses a zero-shot LLM classifier
    to detect logical inconsistencies typical of AI-generated documents.
    Returns a risk score between 0 (clean) and 100 (highly suspicious).
    """

    # Patterns specific to Australian financial documents
    ABN_PATTERN = re.compile(r"\b\d{2}\s\d{3}\s\d{3}\s\d{3}\b")
    TFN_PATTERN = re.compile(r"\b\d{3}\s\d{3}\s\d{3}\b")
    BSB_PATTERN = re.compile(r"\b\d{3}-\d{3}\b")
    DATE_PATTERN = re.compile(
        r"\b(\d{1,2})[\/\-](\d{1,2})[\/\-](\d{2,4})\b"
    )

    SUSPICIOUS_PHRASES = [
        "as per our records",
        "kindly find attached",
        "please be informed",
        "as requested herewith",
        "to whom it may concern",
        "this is to certify that",
    ]

    def __init__(self):
        print("Loading LLM classifier — this may take a moment...")
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=-1  # CPU
        )
        self.findings = []
        self.score = 0
        print("LLM classifier ready")

    def _extract_text(self, filepath: str) -> str:
        """Extract all text from PDF or image-based document."""
        try:
            doc = fitz.open(filepath)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            return text.strip()
        except Exception as e:
            return ""

    def _check_australian_identifiers(self, text: str):
        """Validate Australian-specific document identifiers."""
        # Check ABN format
        abns = self.ABN_PATTERN.findall(text)
        if not abns:
            self.findings.append("No valid ABN format found — real Australian payslips must include ABN")
            self.score += 20
        else:
            # Validate ABN check digit (simplified)
            for abn in abns:
                digits = abn.replace(" ", "")
                if len(digits) != 11:
                    self.findings.append(f"Invalid ABN length detected: {abn}")
                    self.score += 15

        # Check BSB for payslips referencing bank accounts
        bsbs = self.BSB_PATTERN.findall(text)
        if bsbs:
            for bsb in bsbs:
                prefix = int(bsb.split("-")[0])
                # Valid Australian BSB prefixes: 01-09, 10-19, 20-29, 30-39, 40-49, 60-69, 70-79, 80-89
                if not (1 <= prefix <= 89):
                    self.findings.append(f"Invalid BSB prefix detected: {bsb}")
                    self.score += 20

    def _check_date_consistency(self, text: str):
        """Check for date inconsistencies in the document."""
        dates = self.DATE_PATTERN.findall(text)
        years = []

        for day, month, year in dates:
            year = int(year)
            if year < 100:
                year += 2000
            years.append(year)
            month = int(month)
            if month > 12:
                self.findings.append(f"Invalid month value detected: {month}")
                self.score += 25

        if years:
            year_range = max(years) - min(years)
            if year_range > 2:
                self.findings.append(f"Document contains dates spanning {year_range} years — inconsistent for a payslip")
                self.score += 20

    def _check_suspicious_phrases(self, text: str):
        """Detect AI-generated boilerplate language."""
        text_lower = text.lower()
        found = []
        for phrase in self.SUSPICIOUS_PHRASES:
            if phrase in text_lower:
                found.append(phrase)

        if found:
            self.findings.append(f"AI-generated boilerplate phrases detected: {found}")
            self.score += len(found) * 10

    def _check_salary_tax_consistency(self, text: str):
        """Check if salary and tax figures are logically consistent."""
        # Extract dollar amounts
        amounts = re.findall(r"\$[\d,]+(?:\.\d{2})?", text)
        amounts_clean = []

        for amt in amounts:
            try:
                val = float(amt.replace("$", "").replace(",", ""))
                amounts_clean.append(val)
            except:
                continue

        if len(amounts_clean) >= 2:
            amounts_clean.sort(reverse=True)
            gross = amounts_clean[0]
            # Australian tax on gross > $18,200 should be at least 19%
            if gross > 18200:
                tax_threshold = gross * 0.19
                # Check if any amount could be tax
                possible_tax = [a for a in amounts_clean[1:] if a < gross]
                if possible_tax and min(possible_tax) < tax_threshold * 0.3:
                    self.findings.append(
                        f"Tax amount appears too low for gross of ${gross:,.2f} — may be fabricated"
                    )
                    self.score += 30

    def _llm_classify(self, text: str):
        """Use zero-shot LLM to classify document authenticity."""
        if not text or len(text) < 50:
            self.findings.append("Document contains insufficient text for LLM analysis")
            self.score += 25
            return

        # Truncate to 512 chars for speed
        sample = text[:512]

        candidate_labels = [
            "legitimate official financial document",
            "AI-generated or forged document",
            "template document with fake information"
        ]

        try:
            result = self.classifier(
                sample,
                candidate_labels=candidate_labels,
                hypothesis_template="This document is a {}."
            )

            top_label = result["labels"][0]
            top_score = result["scores"][0]

            if "forged" in top_label or "fake" in top_label or "template" in top_label:
                self.findings.append(
                    f"LLM classified document as: '{top_label}' with {top_score:.0%} confidence"
                )
                self.score += int(top_score * 40)
            else:
                self.findings.append(
                    f"LLM classified document as: '{top_label}' with {top_score:.0%} confidence"
                )

        except Exception as e:
            self.findings.append(f"LLM classification failed: {str(e)}")
            self.score += 10

    def analyse(self, filepath: str) -> dict:
        """Run all LLM checks and return findings + risk score."""
        self.findings = []
        self.score = 0

        text = self._extract_text(filepath)

        if not text:
            return {
                "layer": "llm_validator",
                "risk_score": 60,
                "findings": ["Could not extract text — document may be image-only or corrupted"]
            }

        self._check_australian_identifiers(text)
        self._check_date_consistency(text)
        self._check_suspicious_phrases(text)
        self._check_salary_tax_consistency(text)
        self._llm_classify(text)

        return {
            "layer": "llm_validator",
            "risk_score": min(self.score, 100),
            "findings": self.findings
        }
