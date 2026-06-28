from pydantic import BaseModel
from typing import List, Dict, Any


class LayerResult(BaseModel):
    score: float
    weight: str


class Finding(BaseModel):
    layer: str
    finding: str


class FraudDetectionResponse(BaseModel):
    filepath: str
    final_score: float
    verdict: str
    risk_level: str
    layer_results: Dict[str, LayerResult]
    all_findings: List[Finding]


class HealthResponse(BaseModel):
    status: str
    model: str
    version: str
