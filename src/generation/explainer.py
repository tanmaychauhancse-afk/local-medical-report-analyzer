import json 
import os 
from ollama import chat 
from pydantic import BaseModel, Field
from typing import List, Dict, Any , Iterator


class DualReportOutput(BaseModel):
    critical_alert: bool = Field (
        ...,
        description="True if any biomarker status is CRITICAL_LOW or CRITICAL_HIGH."
    )
    patient_explanation: str = Field ( 
        ...,
        description="Simple, empathetic explanation of the abnormalities in the result in the requested target language. Keep medical biomarkers names in English alongside the local language."
    )
    doctor_handoff_note: str = Field ( 
        ...,
        description="Concise, objective clinical summary ALWAYS writen in English, formatted for emailing or showing to a doctor, listing exact valuse, reference ranges, and why each item was flagged."
    )
def _format_ref_range(item: Dict[str, Any]) -> str: 
    low,high = item.get("ref_low"), item.get("ref_high")
    unit = item.get("unit") or ""
    if low is not None and high is not None: 
        return f"{low}-{high} {unit}".strip()
    if high is not None: 
        return f"< {high} {unit}".strip()
    if low is not None:
        return f"> {low} {unit}".strip()
    return "N/A"

# def generate_dual_summary(
#         analysis_result: Dict[str, Any],
#         target_language: str = "English",
#         model_name : str = "qwen2.5:3b"
# ) -> DualReportOutput:

#     flagged = analysis_result.get("flagged", [])
#     normal_names = [ item["name"] for item in analysis_result.get("normal",[])]
#     patient_info = analysis_result.get("patient",[])


#     if not flagged:
#         summary_list = ", ".join(normal_names) if normal_names else "All tested markers"
#         return DualReportOutput(
#             critical_alert= False,
#             patient_explanation="Good news - all analyzed biomarkers in your report fall within their normal reference ranges.",
#             doctor_handoff_note=(
#                 f"Subject: Pre-Visit Lab Summary - {patient_info.get('age_year', 'N/A')} Y/{patient_info.get('sex','N/A')}\n\n"
#                 f"All analyzed biomarkers ({summary_list}) are within normal limits."
#             )
#         )
#     system_prompt = f""" You are a medical communication assistant. You will receive pre-verified, out-of-range lab results along with vetted clinical context.
#     STRICT RULES: 
#     1. DO NOT invent diagnoses, prescibe medications, or recommend specific supplement dosage. Use associative language ("is commonly linked to", "may indicate").
#     2. Rely ONLY on the provided values, reference ranges, and clinical_context. 
#     3. For 'patent_explanation':
#         - Write in {target_language} using warm, simple, everday language.
#         - Keep standard biomarker names in English alongside the translation (e.g., "हीमोग्लोबिन (Hemoglobin)") so the patient can discuss them with a doctor.
#         - Explain what each flagged marker does, why its value is flagged, and suggest 2-3 practical question to ask their doctor.
#     4. For 'doctor_handoff_note':
#         - ALWAYS write in crisp, objective clinical English (even if target_language is not English).
#         - Format as a ready-to-send email/note with: 
#             * Subject line with Patient Age/Sex
#             * Bullet points for each out-of-range marker showing: Exact Values, Reference Range, Status, and the specific basis for flagging.
#             * Brief bulleted discussion points for the consultation 
#     """
#     payload = {
#         "patient" : patient_info,
#         "flagged_biomarkers": flagged,
#         "multi_marker_patterns": analysis_result.get("clinical_patterns", []),
#         "addition_unmapped_markers": analysis_result.get("unmapped_enriched", []),
#         "normal_biomarker": normal_names,
#     }

#     response = chat( 
#         model= model_name,
#         messages= [
#             {"role": "system","content" : system_prompt},
#             {"role": "user", "content": json.dumps(payload, indent = 2)}
#         ],
#         format=DualReportOutput.model_json_schema(),
#         options={"temperature":0.2}
#     )

#     return DualReportOutput.model_validate_json(response.message.content)

def stream_patient_explanation(
        analysis_result : Dict[str, Any],
        target_language: str = "English",
        model_name : str = "qwen2.5:3b"
) -> Iterator[str]: 
    flagged = analysis_result.get("flagged",[])
    unmapped = analysis_result.get("unmapped_enriched", [])
    en_model = os.getenv("ENGLISH_EXPLAINER_MODEL", model_name)
    indic_model = os.getenv("INDIC_EXPLAINER_MODEL", "gemma3:4b")
    active_model = en_model if is_english else indic_model
    if not flagged and not unmapped: 
        yield "Good news - all analyzed biomarkers in your report fall within their normal reference ranges."
        return
    
    is_english = target_language.strip().lower() == "english"
    active_model = model_name if is_english else "gemma3:4b"

    system_prompt = f"""You are a warm, clear medical communication assistant speaking directly TO the patient.
Write a patient-friendly explanation of the out-of-range lab results in natural, everyday {target_language}.

STRICT RULES:
- Start directly with "Hello," (or "नमस्ते," in Hindi) — NEVER write [Patient's Name] or any bracketed placeholder.
- Use bullet points (one bullet per abnormal marker).
- Keep standard biomarker names and units in English alongside {target_language} (e.g., "हीमोग्लोबिन (Hemoglobin - 9.2 g/dL)").
- Rely ONLY on the provided values, reference ranges, and clinical_note. Never diagnose or prescribe dosages.
- Only include a 'Combined Patterns Observation' bullet if 'multi_marker_patterns' is present in the input.
- End with 2-3 practical questions the patient can ask their doctor.""" 
    
    payload = { 
        "patient": analysis_result.get("patient",{}),
        "flagged_biomarkers": flagged, 
    }
    if analysis_result.get("clinical_patterns"):
        payload["multi_marker_patterns"] = analysis_result["clinical_patterns"]
    if unmapped:
        payload["additional_unmapped_markers"] = unmapped

    stream = chat(
        model=active_model,
        messages=[
            {"role": "system","content": system_prompt},
            {"role": "user","content": json.dumps(payload, indent=2, ensure_ascii=False)}
        ],
        stream= True,
        options={
            "temperature": 0.2 if is_english else 0.3,
            "repeat_penalty": 1.2,
            "repeat_last_n": 128,
            "num_predict": 700
            }
    )

    for chunk in stream: 
        token = chunk.get("message",{}).get("content","")
        if token : yield token

def stream_doctor_note(
        analysis_result: Dict[str, Any],
        model_name: str = "qwen2.5:3b",
) -> Iterator[str]:
    flagged = analysis_result.get("flagged",[])
    normal_names = [item["name"] for item in analysis_result.get("normal",[])]
    patient_info = analysis_result.get("patient", {})
    age = patient_info.get('age_year') or 'N/A'
    sex = patient_info.get('sex') or 'N/A'

    if not flagged: 
        normal_str = ", ".join(normal_names) if normal_names else "All tested markers"
        yield (
        f"Subject: Pre-Visit Lab Summary - {age} Y/{sex} \n\n"
        f"All analyzed biomarkers ({normal_str}) are within normal limits."
        )
        return

    lines = [
        f"Subject: Pre-Visit Lab Summary - {patient_info.get('age_year', 'N/A')} Y/{patient_info.get('sex','N/A')}\n",
        "Out-of Range Findings:"
    ]

    for item in flagged:
        unit = item.get("unit") or ""
        if item.get("value") is None: 
            lines.append(f" {item['name']}:{unit} | Status: {item['status']}")
        else: 
            ref_str = _format_ref_range(item)
            lines.append(f" {item['name']}: {item['value']} {unit} (Ref: {ref_str}) | Status: {item['status']}")
        if item.get("clinical_note"):
            lines.append(f" Basis: {item['clinical_note']}")
        
    
    normal_str =  ", ".join(normal_names) if normal_names else "None"
    lines.append(f"\nWithin Normal Limits: {normal_str}\n\n Suggested Clinical Discussion Points: \n")
    yield "\n".join(lines)

    system_prompt = (
        "Output ONLY 2-3 concise clinical discussion bullet points (starting with '- ') for a physician "
        "reviewing these abnormal lab markers. Do NOT write a Subject line, Findings list, or Normal Limits section."
    )

    payload = { 
        "patient": patient_info,
        "flagged_biomarkers": flagged,
        "multi_marker_patterns": analysis_result.get("clinical_patterns",[]),
    }
    stream = chat(
        model=model_name,
        messages=[
            {"role": "system","content": system_prompt},
            {"role": "user","content": json.dumps(payload, indent=2)}
        ],
        stream=True,
        options={"temperature":0.1}
    )

    for chunk in stream:
        token = chunk.get("message",{}).get("content","")
        if token: yield token 