---
title: FraudDetect-AU
emoji: 🔍
colorFrom: red
colorTo: purple
sdk: streamlit
sdk_version: 1.35.0
python_version: "3.10"
app_file: app.py
pinned: true
license: mit
---

# 🔍 FraudDetect-AU

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?style=flat-square&logo=streamlit)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Spaces-yellow?style=flat-square&logo=huggingface)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

> AI-powered document fraud detection system built for the Australian banking context — detecting AI-generated payslips, forged passports, and fabricated tax returns using a 3-layer multimodal pipeline.

## 🚀 Live Demo
👉 **[Try it live on HuggingFace Spaces](https://huggingface.co/spaces/naman0307/fraud-detect-au)**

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
| Metadata forensics | PyMuPDF, python-magic | File structure + anomaly detection |
| Vision model | PyTorch + EfficientNet-B0 | Visual tampering detection |
| LLM validator | HuggingFace BART | Content consistency check |
| API | FastAPI | REST endpoints |
| Frontend | Streamlit | Drag-and-drop demo UI |
| Deployment | HuggingFace Spaces | Free, always-on hosting |

---

## 🚀 Run Locally

```bash
git clone https://github.com/NamanDwivedi0307/fraud-detect-au.git
cd fraud-detect-au
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 👤 Author

**Naman Dwivedi**
Master of IT (AI Major) + Master of Data Science — University of Melbourne
[GitHub](https://github.com/NamanDwivedi0307) · [HuggingFace](https://huggingface.co/naman0307)

---

## 📄 License
MIT License
