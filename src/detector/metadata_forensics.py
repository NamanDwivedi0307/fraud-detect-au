import fitz
import os
import magic
from datetime import datetime


class MetadataForensics:
    """
    Layer 1 — Metadata Forensics
    Analyses document metadata for signs of AI-generation or tampering.
    Returns a risk score between 0 (clean) and 100 (highly suspicious).
    """

    SUSPICIOUS_CREATORS = [
        "fpdf", "reportlab", "PIL", "pillow", "canva",
        "libreoffice", "openoffice", "unknown", "python"
    ]

    LEGITIMATE_CREATORS = [
        "myob", "xero", "microsoft word", "adobe acrobat",
        "quickbooks", "sage", "reckon"
    ]

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.findings = []
        self.score = 0

    def analyse(self) -> dict:
        """Run all metadata checks and return findings + risk score."""
        self._check_file_type()
        self._check_pdf_metadata()
        self._check_timestamp_anomalies()
        self._check_file_size()

        return {
            "layer": "metadata_forensics",
            "risk_score": min(self.score, 100),
            "findings": self.findings
        }

    def _check_file_type(self):
        """Verify file type matches its extension."""
        try:
            mime = magic.from_file(self.filepath, mime=True)
            ext = os.path.splitext(self.filepath)[1].lower()

            if ext == ".pdf" and mime != "application/pdf":
                self.findings.append("File extension is PDF but MIME type is not — possible disguised file")
                self.score += 40
            elif ext in [".jpg", ".jpeg"] and "jpeg" not in mime:
                self.findings.append("File extension is JPEG but MIME type mismatch detected")
                self.score += 30
        except Exception as e:
            self.findings.append(f"File type check failed: {str(e)}")
            self.score += 10

    def _check_pdf_metadata(self):
        """Extract and analyse PDF metadata fields."""
        try:
            doc = fitz.open(self.filepath)
            meta = doc.metadata

            creator = (meta.get("creator") or "").lower()
            producer = (meta.get("producer") or "").lower()
            author = (meta.get("author") or "").strip()

            # Check for suspicious creator tools
            for tool in self.SUSPICIOUS_CREATORS:
                if tool in creator or tool in producer:
                    self.findings.append(f"Suspicious creation tool detected: '{creator or producer}'")
                    self.score += 35
                    break

            # Check if creator matches legitimate payroll software
            legitimate = any(
                tool in creator or tool in producer
                for tool in self.LEGITIMATE_CREATORS
            )
            if not legitimate and creator:
                self.findings.append(f"Unrecognised document creator: '{creator}'")
                self.score += 15

            # Missing author on a payslip is suspicious
            if not author:
                self.findings.append("No author field present in document metadata")
                self.score += 10

            doc.close()

        except Exception as e:
            self.findings.append(f"PDF metadata extraction failed: {str(e)}")
            self.score += 20

    def _check_timestamp_anomalies(self):
        """Check for suspicious timestamp patterns."""
        try:
            doc = fitz.open(self.filepath)
            meta = doc.metadata

            created = meta.get("creationDate", "")
            modified = meta.get("modDate", "")

            # Created and modified at exact same time = likely programmatically generated
            if created and modified and created == modified:
                self.findings.append("Creation and modification timestamps are identical — likely auto-generated")
                self.score += 25

            # Missing timestamps entirely
            if not created:
                self.findings.append("No creation timestamp found in document")
                self.score += 15

            doc.close()

        except Exception as e:
            self.findings.append(f"Timestamp check failed: {str(e)}")
            self.score += 5

    def _check_file_size(self):
        """Flag documents with suspiciously small file sizes."""
        try:
            size_kb = os.path.getsize(self.filepath) / 1024

            # Real multi-page payslips are rarely under 30KB
            if size_kb < 30:
                self.findings.append(f"Unusually small file size: {size_kb:.1f}KB — may be a minimal generated document")
                self.score += 20

        except Exception as e:
            self.findings.append(f"File size check failed: {str(e)}")

