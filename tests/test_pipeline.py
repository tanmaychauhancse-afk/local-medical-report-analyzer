from src.ingestion.parser import extract_report_content
from src.extraction.extractor import parse_with_local_llm
from src.anomaly_engine.detector import AnomalyDetector
from src.generation.explainer import generate_dual_summary
from src.rag.retriever import ClinicalVectorRAG
import json 


raw_text = extract_report_content("data/sample_reports/Normal-Lipid-profile-test-report-format-example-sample-template-Drlogy-lab-report.pdf")
# print("=== STAGE 1: RAW TEXT ===")
# print(raw_text)

structured = parse_with_local_llm(raw_text)
# print("\n=== STAGE 2: LLM JSON ===")
# print(structured.model_dump_json(indent=2))

detector = AnomalyDetector()
analysis = detector.analyze_report(structured.model_dump())
# print("\n=== STAGE 3: ANALYSIS ===")
# print(json.dumps(analysis, indent=2))

rag = ClinicalVectorRAG()
analysis = rag.enrich_analysis(analysis)

output = generate_dual_summary(analysis, target_language="English")

print("=== CRITICAL ALERT ===", output.critical_alert)
print("\n=== PATIET EXPLANATION ===\n")
print(output.patient_explanation)
print("\n=== DOCTOR HANDOFF NOTE (EMAIL READY) ===\n")
print(output.doctor_handoff_note)