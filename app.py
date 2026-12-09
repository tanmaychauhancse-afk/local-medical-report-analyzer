import tempfile
import urllib.parse
from pathlib import Path
import streamlit as st

from src.ingestion.parser import extract_report_content
from src.extraction.extractor import parse_with_local_llm
from src.rag.retriever import ClinicalVectorRAG
from src.generation.explainer import stream_patient_explanation, stream_doctor_note
from src.store.sessional_db import SessionReportDB

st.set_page_config(page_title="Local Medical Report Analyzer", layout="wide")


@st.cache_resource
def load_engines():
    return SessionReportDB(), ClinicalVectorRAG()

@st.cache_data(show_spinner=False)
def cached_extract_text(file_bytes: bytes, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        return extract_report_content(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@st.cache_data(show_spinner=False)
def cached_llm_parse(raw_text: str) -> dict:
    structured = parse_with_local_llm(raw_text)
    return structured.model_dump()

@st.cache_data(show_spinner=False)
def cached_extract_and_parse(file_bytes: bytes, suffix: str) -> dict:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        raw_text = extract_report_content(tmp_path)
        structured = parse_with_local_llm(raw_text)
        return structured.model_dump()
    finally:
        Path(tmp_path).unlink(missing_ok=True)


sessional_db, rag = load_engines()

st.title("Medical Report Analyzer")
st.caption("Analyze reports privately on your machine")

with st.sidebar:
    st.header("1. Report & Language")
    uploaded_file = st.file_uploader(
        "Upload Report (PDF, JPG, PNG)",
        type=["pdf", "jpg", "jpeg", "png"]
    )
    target_language = st.selectbox(
        "Select Patient Summary Language",
        ["English", "Hindi"]
    )
    doctor_email = st.text_input("Doctor's email (Optional, for one-click draft)")
    analyze_btn = st.button("Analyze Report", type="primary", use_container_width=True)

if analyze_btn:
    if not uploaded_file:
        st.warning("Please upload your report to analyze")
        st.session_state.pop("analysis", None)
        st.session_state.pop("lang", None)
        st.session_state.pop("patient_text", None)
        st.session_state.pop("doctor_text", None)
        st.stop()

    file_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix

    with st.status("Running local analysis pipeline...", expanded=True) as status:
        try:
            st.write("1/3 Reading report layout/OCR...")
            raw_text = cached_extract_text(file_bytes, suffix)

            st.write("2/3 Extracting structured biomarkers with local LLM...")
            parsed_dict = cached_llm_parse(raw_text)

            st.write("3/3 Checking demographic & reference thresholds...")
            sessional_db.load_extracted_report(parsed_dict)
            analysis = sessional_db.build_verified_fact_sheet(vector_rag_fallback=rag)

            status.update(label="Analysis Complete!", state="complete", expanded=False)
        except Exception as e:
            status.update(label="Pipeline Failed", state="error", expanded=True)
            st.exception(e)
            st.stop()
    st.session_state["analysis"] = analysis
    st.session_state["lang"] = target_language
    st.session_state.pop("patient_text", None)
    st.session_state.pop("doctor_text", None)

if st.session_state.get("analysis"):
    analysis = st.session_state["analysis"]
    lang = st.session_state.get("lang", target_language)

    has_critical = any(
        item.get("status") in {"CRITICAL_LOW", "CRITICAL_HIGH"}
        for item in analysis.get("flagged", [])
    )
    if has_critical:
        st.error(
            "CRITICAL VALUE DETECTED: One or more markers fall into a critical range. "
            "Please contact a physician or seek prompt medical attention."
        )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader(f"Patient Explanation ({lang})")
        if "patient_text" not in st.session_state:
            st.session_state["patient_text"] = st.write_stream(
                stream_patient_explanation(analysis, target_language=lang)
            )
        else:
            st.markdown(st.session_state["patient_text"])

    with col2:
        st.subheader("Doctor Handoff Note (Clinical English)")
        if "doctor_text" not in st.session_state:
            doctor_note_placeholder = st.empty()
            with doctor_note_placeholder.container():
                st.session_state["doctor_text"] = st.write_stream(stream_doctor_note(analysis))
            doctor_note_placeholder.empty()

        edited_note = st.text_area(
            "Copy or edit before sending:",
            value=st.session_state["doctor_text"],
            height=260
        )

        subject = urllib.parse.quote("Pre-Visit Lab Report Summary")
        body = urllib.parse.quote(edited_note)
        mailto_link = f"mailto:{doctor_email}?subject={subject}&body={body}"
        st.link_button("Open in Email Client", mailto_link, use_container_width=True)

    with st.expander("View Extracted Biomarkers Table & Audit Data"):
        st.json(analysis)