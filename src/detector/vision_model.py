import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import fitz
import os
import numpy as np


class VisionModel:
    """
    Layer 2 — Vision Model
    Uses EfficientNet-B0 to detect visual tampering in document images.
    Returns a risk score between 0 (clean) and 100 (highly suspicious).
    """

    def __init__(self, model_path: str = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_path)
        self.transform = self._build_transform()
        self.findings = []

    def _load_model(self, model_path: str) -> nn.Module:
        """Load EfficientNet-B0 — pretrained if no fine-tuned weights exist yet."""
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

        # Replace final classifier for binary output (genuine vs forged)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(model.classifier[1].in_features, 2)
        )

        # Load fine-tuned weights if available
        if model_path and os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded fine-tuned weights from {model_path}")
        else:
            print("No fine-tuned weights found — using pretrained EfficientNet-B0 backbone")

        model.to(self.device)
        model.eval()
        return model

    def _build_transform(self) -> transforms.Compose:
        """Standard EfficientNet input transforms."""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def _pdf_to_image(self, filepath: str) -> Image.Image:
        """Convert first page of PDF to PIL Image for vision model input."""
        doc = fitz.open(filepath)
        page = doc[0]
        # Render at 2x resolution for better detail
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()
        return img

    def _load_image(self, filepath: str) -> Image.Image:
        """Load document as image regardless of format."""
        ext = os.path.splitext(filepath)[1].lower()
        if ext == ".pdf":
            return self._pdf_to_image(filepath)
        else:
            return Image.open(filepath).convert("RGB")

    def analyse(self, filepath: str) -> dict:
        """Run vision analysis and return risk score + findings."""
        self.findings = []

        try:
            img = self._load_image(filepath)
            tensor = self.transform(img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(tensor)
                probabilities = torch.softmax(output, dim=1)
                forged_prob = probabilities[0][1].item()

            risk_score = round(forged_prob * 100, 2)

            if risk_score > 70:
                self.findings.append(f"High visual anomaly score: {risk_score:.1f} — strong signs of tampering")
            elif risk_score > 40:
                self.findings.append(f"Moderate visual anomaly score: {risk_score:.1f} — possible manipulation")
            else:
                self.findings.append(f"Low visual anomaly score: {risk_score:.1f} — appears visually consistent")

            return {
                "layer": "vision_model",
                "risk_score": risk_score,
                "findings": self.findings,
                "device_used": str(self.device)
            }

        except Exception as e:
            return {
                "layer": "vision_model",
                "risk_score": 50,
                "findings": [f"Vision analysis failed: {str(e)}"],
                "device_used": str(self.device)
            }
