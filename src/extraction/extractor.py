import os
from ollama import chat
from pydantic import BaseModel, Field
from typing import List, Optional

EXTRACTION_MODEL = os.getenv("EXTRACTION_MODEL", "qwen2.5:3b")

class PatientMetadata(BaseModel):
    age_year: Optional[int] = None
    sex: Optional[str] = Field(None, description="'M' or 'F'")


class ExtractedBiomarkers(BaseModel):
    raw_name: str
    value: Optional[float] = Field(None, description="Numeric test value only; null for qualitative/text results")
    qualitative_result: Optional[str] = Field(
        None,
        description="Test result for non-numeric tests (e.g., 'Positive', 'Reactive', 'Non-Reactive', 'Trace', 'Absent')"
    )
    unit: Optional[str] = None
    printed_ref_low: Optional[float] = None
    printed_ref_high: Optional[float] = None


class ParsedLabReport(BaseModel):
    patient: PatientMetadata
    biomarker: List[ExtractedBiomarkers]


def _trim_boilerplate(raw_text: str) -> str:
    """Drop trailing lab disclaimers and interpretation guides to save LLM tokens."""
    cutoff_markers = [
        "Possible causes of abnormal parameters",
        "End of report",
        "NOT VALID FOR MEDICO LEGAL PURPOSE",
    ]
    cleaned = raw_text
    for marker in cutoff_markers:
        idx = cleaned.find(marker)
        if idx != -1:
            cleaned = cleaned[:idx]
    return cleaned.strip()


def parse_with_local_llm(raw_text: str) -> ParsedLabReport:
    compact_text = _trim_boilerplate(raw_text)

    # Use physical CPU cores (half of logical threads on SMT/Hyper-Threaded CPUs)
    physical_cores = max(2, (os.cpu_count() or 4) // 2)

    system_prompt = """Extract patient demographics and ONLY the patient's actual lab test rows from the report.
STRICT EXTRACTION RULES:
1. IGNORE summary guidelines, interpretation charts, or reference tables without patient results.
2. Strip commas from numbers (e.g., "5,100" -> 5100.0).
3. If a test is non-numeric (e.g., "Positive", "Reactive", "Non-Reactive"), set "value": null and put the text in "qualitative_result".
4. Reference range parsing:
   - "13-17" or "4,800 10,800" -> printed_ref_low: 13.0 (or 4800.0), printed_ref_high: 17.0 (or 10800.0)
   - "< 2" or "Up to 100" -> printed_ref_low: null, printed_ref_high: 2.0 (or 100.0)
   - "> 40.00" -> printed_ref_low: 40.0, printed_ref_high: null"""

    response = chat(
        model=EXTRACTION_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": compact_text}
        ],
        format=ParsedLabReport.model_json_schema(),
        keep_alive="15m",
        options={
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 2048,
            "num_thread": physical_cores,
        }
    )
    return ParsedLabReport.model_validate_json(response.message.content)