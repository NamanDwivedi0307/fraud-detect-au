# 🔍 FraudDetect-AU

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green?style=flat-square&logo=fastapi)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Spaces-yellow?style=flat-square&logo=huggingface)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

> AI-powered document fraud detection system built for the Australian banking context — detecting AI-generated payslips, forged passports, and fabricated tax returns using a 3-layer multimodal pipeline.

---

## 🇦🇺 Real Problem. Real Context.

In 2026, Australian banks including CBA, NAB, Westpac and ANZ faced over **$1 billion in fraudulent home loans** obtained using AI-generated documents — synthetic payslips, forged Medicare cards, and fabricated tax returns at a quality that defeats human visual inspection.

This project builds a detection pipeline that addresses exactly that gap.

---

## 🏗️ Architecture
---

## ⚙️ Tech Stack

| Layer | Tool | Purpose |
|---|---|---|
| Metadata forensics | PyMuPDF, python-magic, ExifTool | File structure + anomaly detection |
| Vision model | PyTorch + EfficientNet-B0 | Visual tampering detection |
| LLM validator | HuggingFace Transformers | Content consistency check |
| Explainability | SHAP | Why the model flagged a document |
| API | FastAPI | REST endpoints |
| Frontend | Streamlit | Drag-and-drop demo UI |
| Deployment | HuggingFace Spaces | Free, always-on hosting |
| CI/CD | GitHub Actions | Auto-test on every push |

---

## 🚀 Run Locally

```bash
# Clone the repo
git clone https://github.com/NamanDwivedi0307/fraud-detect-au.git
cd fraud-detect-au

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the API
uvicorn src.api.main:app --reload

# Run the Streamlit UI (separate terminal)
streamlit run app.py
```

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | TBD |
| F1 Score | TBD |
| False Positive Rate | TBD |
| Inference Latency | TBD |

> Metrics will be updated as training completes.

---

## 🗂️ Project Structure
---

## 🔗 Live Demo

> Coming soon — will be deployed on HuggingFace Spaces

---

## 👤 Author

**Naman Dwivedi**
Master of IT (AI Major) + Master of Data Science — University of Melbourne
[GitHub](https://github.com/NamanDwivedi0307) · [LinkedIn](https://linkedin.com/in/your-linkedin)

---

## 📄 License

MIT License — free to use, modify and distribute.
