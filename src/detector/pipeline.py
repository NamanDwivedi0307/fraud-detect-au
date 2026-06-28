from src.detector.metadata_forensics import MetadataForensics
from src.detector.vision_model import VisionModel
from src.detector.llm_validator import LLMValidator


class FraudDetectionPipeline:
    """
    Master pipeline — runs all 3 detection layers and returns
    a unified fraud risk score, verdict and full explanation.

    Layer weights:
        - Metadata forensics : 25%
        - Vision model       : 40%
        - LLM validator      : 35%
    """

    WEIGHTS = {
        "metadata_forensics": 0.25,
        "vision_model": 0.40,
        "llm_validator": 0.35
    }

    VERDICT_THRESHOLDS = {
        "GENUINE":     (0, 30),
        "SUSPICIOUS":  (30, 60),
        "LIKELY FRAUD":(60, 80),
        "FRAUD":       (80, 101)
    }

    def __init__(self, model_path: str = None):
        print("Initialising FraudDetect-AU pipeline...")
        self.vision = VisionModel(model_path=model_path)
        self.llm = LLMValidator()
        print("Pipeline ready")

    def _get_verdict(self, score: float) -> str:
        """Map final score to human-readable verdict."""
        for verdict, (low, high) in self.VERDICT_THRESHOLDS.items():
            if low <= score < high:
                return verdict
        return "FRAUD"

    def _weighted_score(self, results: list) -> float:
        """Compute weighted average across all 3 layers."""
        total = 0.0
        for result in results:
            layer = result["layer"]
            score = result["risk_score"]
            weight = self.WEIGHTS.get(layer, 0)
            total += score * weight
        return round(total, 2)

    def run(self, filepath: str) -> dict:
        """
        Run full pipeline on a document.

        Args:
            filepath: path to the document (PDF or image)

        Returns:
            dict with final_score, verdict, layer_results, all_findings
        """
        print(f"\nAnalysing: {filepath}")

        # Layer 1 — Metadata
        print("Running Layer 1: Metadata Forensics...")
        meta_result = MetadataForensics(filepath).analyse()

        # Layer 2 — Vision
        print("Running Layer 2: Vision Model...")
        vision_result = self.vision.analyse(filepath)

        # Layer 3 — LLM
        print("Running Layer 3: LLM Validator...")
        llm_result = self.llm.analyse(filepath)

        results = [meta_result, vision_result, llm_result]

        # Compute final weighted score
        final_score = self._weighted_score(results)
        verdict = self._get_verdict(final_score)

        # Collect all findings
        all_findings = []
        for r in results:
            for finding in r.get("findings", []):
                all_findings.append({
                    "layer": r["layer"],
                    "finding": finding
                })

        output = {
            "filepath": filepath,
            "final_score": final_score,
            "verdict": verdict,
            "risk_level": self._risk_level(final_score),
            "layer_results": {
                "metadata_forensics": {
                    "score": meta_result["risk_score"],
                    "weight": "25%"
                },
                "vision_model": {
                    "score": vision_result["risk_score"],
                    "weight": "40%"
                },
                "llm_validator": {
                    "score": llm_result["risk_score"],
                    "weight": "35%"
                }
            },
            "all_findings": all_findings
        }

        self._print_summary(output)
        return output

    def _risk_level(self, score: float) -> str:
        """Return colour-coded risk level for UI."""
        if score < 30:
            return "LOW"
        elif score < 60:
            return "MEDIUM"
        elif score < 80:
            return "HIGH"
        else:
            return "CRITICAL"

    def _print_summary(self, output: dict):
        """Print clean summary to terminal."""
        print("\n" + "="*50)
        print(f"  VERDICT      : {output['verdict']}")
        print(f"  FINAL SCORE  : {output['final_score']}/100")
        print(f"  RISK LEVEL   : {output['risk_level']}")
        print("="*50)
        print("\nLayer breakdown:")
        for layer, data in output["layer_results"].items():
            print(f"  {layer:<25} score={data['score']:>6}  weight={data['weight']}")
        print("\nFindings:")
        for f in output["all_findings"]:
            print(f"  [{f['layer']}] {f['finding']}")
        print()
