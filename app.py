import streamlit as st
import tempfile
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.detector.pipeline import FraudDetectionPipeline
import fitz

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="FraudDetect-AU",
    page_icon="🔍",
    layout="wide"
)

# ── Styling ───────────────────────────────────────────────────
st.markdown("""
<style>
.verdict-fraud     { background:#ff4b4b; color:white; padding:12px 24px; border-radius:8px; font-size:24px; font-weight:bold; text-align:center; }
.verdict-likely    { background:#ff8c00; color:white; padding:12px 24px; border-radius:8px; font-size:24px; font-weight:bold; text-align:center; }
.verdict-suspicious{ background:#ffd700; color:black; padding:12px 24px; border-radius:8px; font-size:24px; font-weight:bold; text-align:center; }
.verdict-genuine   { background:#00c853; color:white; padding:12px 24px; border-radius:8px; font-size:24px; font-weight:bold; text-align:center; }
.finding-card      { background:#1e1e1e; border-left:4px solid #ff4b4b; padding:10px 16px; margin:6px 0; border-radius:4px; font-size:14px; }
.layer-card        { background:#262626; padding:14px 18px; border-radius:8px; text-align:center; }
</style>
""", unsafe_allow_html=True)

# ── Load pipeline once ────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    return FraudDetectionPipeline()

# ── Header ────────────────────────────────────────────────────
st.title("🔍 FraudDetect-AU")
st.markdown("**AI-powered document fraud detection for Australian banking**")
st.markdown("Detects AI-generated payslips, forged IDs and fabricated tax returns using a 3-layer multimodal pipeline.")
st.divider()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("About")
    st.markdown("""
    **3-Layer Detection Pipeline**

    **Layer 1 — Metadata Forensics**
    Checks file structure, creation tools and timestamps

    **Layer 2 — Vision Model**
    EfficientNet-B0 detects visual tampering and font anomalies

    **Layer 3 — LLM Validator**
    BART checks logical consistency — ABN, tax figures, dates

    ---
    **Built for**
    Australian banking fraud detection context (CBA, NAB, Westpac, ANZ)

    **Tech Stack**
    PyTorch · HuggingFace · FastAPI · Streamlit
    
    ---
    **Author**
    Naman Dwivedi
    University of Melbourne
    """)

    st.divider()
    if st.button("🧪 Run Sample Test"):
        st.session_state["run_sample"] = True

# ── Create sample doc ─────────────────────────────────────────
def create_sample_doc() -> str:
    os.makedirs("data/samples", exist_ok=True)
    path = "data/samples/test_payslip.pdf"
    if not os.path.exists(path):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), """PAYSLIP
Employee: John Smith
Employer: ABC Pty Ltd
Gross Salary: $95,000
Tax Withheld: $1,200
ABN: 12 345 678 901
Pay Period: 01/01/2024 - 31/01/2024
As per our records kindly find attached
""", fontsize=12)
        doc.save(path)
        doc.close()
    return path

# ── Run sample ────────────────────────────────────────────────
if st.session_state.get("run_sample"):
    with st.spinner("Loading pipeline — first run downloads models (~1.6GB), please wait..."):
        pipeline = load_pipeline()
    sample_path = create_sample_doc()
    with st.spinner("Analysing sample payslip through 3-layer pipeline..."):
        st.session_state["result"] = pipeline.run(sample_path)
        st.session_state["run_sample"] = False

# ── Upload section ────────────────────────────────────────────
st.subheader("Upload a document to analyse")
uploaded = st.file_uploader(
    "Drag and drop a payslip, passport or tax return",
    type=["pdf", "jpg", "jpeg", "png"]
)

if uploaded:
    with st.spinner("Loading pipeline..."):
        pipeline = load_pipeline()

    suffix = "." + uploaded.name.split(".")[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name

    with st.spinner("Analysing document through 3-layer pipeline..."):
        try:
            st.session_state["result"] = pipeline.run(tmp_path)
        except Exception as e:
            st.error(f"Analysis failed: {str(e)}")
        finally:
            os.unlink(tmp_path)

# ── Results ───────────────────────────────────────────────────
if "result" in st.session_state:
    result = st.session_state["result"]
    verdict = result["verdict"]
    score = result["final_score"]
    risk = result["risk_level"]

    st.divider()
    st.subheader("Analysis Result")

    verdict_class = {
        "FRAUD": "verdict-fraud",
        "LIKELY FRAUD": "verdict-likely",
        "SUSPICIOUS": "verdict-suspicious",
        "GENUINE": "verdict-genuine"
    }.get(verdict, "verdict-suspicious")

    st.markdown(f'<div class="{verdict_class}">⚠ {verdict}</div>', unsafe_allow_html=True)
    st.markdown("")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Final Risk Score", f"{score}/100")
    with col2:
        st.metric("Risk Level", risk)

    st.progress(int(score))
    st.divider()

    st.subheader("Layer Breakdown")
    c1, c2, c3 = st.columns(3)
    layers = result["layer_results"]

    with c1:
        s = layers["metadata_forensics"]["score"]
        st.markdown(f"""<div class="layer-card">
        <b>Layer 1</b><br>Metadata Forensics<br>
        <h2>{s}/100</h2>Weight: 25%</div>""", unsafe_allow_html=True)

    with c2:
        s = layers["vision_model"]["score"]
        st.markdown(f"""<div class="layer-card">
        <b>Layer 2</b><br>Vision Model<br>
        <h2>{round(s)}/100</h2>Weight: 40%</div>""", unsafe_allow_html=True)

    with c3:
        s = layers["llm_validator"]["score"]
        st.markdown(f"""<div class="layer-card">
        <b>Layer 3</b><br>LLM Validator<br>
        <h2>{s}/100</h2>Weight: 35%</div>""", unsafe_allow_html=True)

    st.divider()

    st.subheader("Detailed Findings")
    findings = result["all_findings"]

    if findings:
        layer_colors = {
            "metadata_forensics": "🟡",
            "vision_model": "🔵",
            "llm_validator": "🔴"
        }
        for f in findings:
            icon = layer_colors.get(f["layer"], "⚪")
            st.markdown(
                f'<div class="finding-card">{icon} <b>[{f["layer"]}]</b> {f["finding"]}</div>',
                unsafe_allow_html=True
            )
    else:
        st.success("No suspicious findings detected")

    st.divider()
    with st.expander("View raw JSON response"):
        st.json(result)
