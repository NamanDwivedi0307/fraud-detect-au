from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.api.schemas import FraudDetectionResponse, HealthResponse
from src.detector.pipeline import FraudDetectionPipeline
import tempfile
import os
import shutil

app = FastAPI(
    title="FraudDetect-AU",
    description="AI-powered document fraud detection for Australian banking",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Initialise pipeline once at startup
pipeline = None

@app.on_event("startup")
async def startup():
    global pipeline
    print("Loading FraudDetect-AU pipeline...")
    pipeline = FraudDetectionPipeline()
    print("Pipeline ready")


@app.get("/", response_model=HealthResponse)
def health_check():
    return {
        "status": "online",
        "model": "FraudDetect-AU",
        "version": "1.0.0"
    }


@app.post("/detect", response_model=FraudDetectionResponse)
async def detect_fraud(file: UploadFile = File(...)):
    """
    Upload a document (PDF or image) and receive a fraud risk assessment.
    """
    # Validate file type
    allowed_types = ["application/pdf", "image/jpeg", "image/png"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Allowed: PDF, JPEG, PNG"
        )

    # Save uploaded file to temp location
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = pipeline.run(tmp_path)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.get("/sample-test")
def sample_test():
    """Run pipeline on the built-in sample payslip for demo purposes."""
    sample_path = "data/samples/test_payslip.pdf"
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail="Sample file not found")
    result = pipeline.run(sample_path)
    return result

