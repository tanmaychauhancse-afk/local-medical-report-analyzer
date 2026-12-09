# Local Medical Report Analyzer (Privacy-First Clinical RAG & SQL Pipeline)

A 100% local, privacy-preserving medical laboratory report analyzer built with **Python**, **Streamlit**, **SQLite**, **ChromaDB**, **PaddleOCR**, and **Ollama**. It extracts structured biomarkers from digital or scanned lab reports, deterministically validates values against age- and sex-specific clinical reference ranges, detects multi-marker clinical patterns, and generates dual summaries: a plain-language patient explanation (in English or regional Indian languages) and a clinical English doctor handoff note.

> **Disclaimer:** This tool is intended for informational and educational communication support only. It does not provide medical diagnoses, prescribe treatments, or replace professional clinical judgment.

---

## Key Features

- **100% Local & Offline Processing:** Patient PDFs and lab images never leave your machine. All OCR, database validation, embeddings, and LLM inference run locally.
- **Hybrid Document Ingestion:** Automatically detects whether an uploaded PDF contains selectable text (`pdfplumber` with multi-line table cell unmerging) or requires optical character recognition (`PyMuPDF` + `PaddleOCR` spatial row reconstruction for scanned PDFs and mobile photos).
- **Deterministic SQL Clinical Engine:** Uses an in-memory SQLite relational schema (`SessionReportDB`) with fuzzy alias matching (`RapidFuzz`) to check reference ranges, flag critical values (`CRITICAL_LOW` / `CRITICAL_HIGH`), evaluate qualitative serology/urine results, and compute clinical ratios (such as **TG/HDL** and the **Mentzer Index**).
- **Semantic RAG Fallback:** Uses local embeddings (`BAAI/bge-small-en-v1.5` via `ChromaDB`) to enrich unmapped biomarkers with vetted clinical context.
- **Multilingual Dual-Output Generation:**
  - **Patient Explanation:** Streams warm, jargon-free explanations in **English** (`qwen2.5:3b`) or **Hindi / Indian regional languages** (`gemma3:4b`), retaining English biomarker names and units in parentheses for doctor consultations.
  - **Doctor Handoff Note:** Generates a structured, pre-visit clinical summary in English with one-click `mailto:` email drafting.

---

## Architecture

```text
PDF / Image Upload
       │
       ▼
1. Ingestion Layer (src/ingestion/parser.py)
   ├── Digital PDF  ──► pdfplumber (layout + multi-line table cell splitting)
   └── Scan / Image ──► PyMuPDF (200 DPI) + PaddleOCR (spatial row sorting)
       │
       ▼
2. Structured Extraction (src/extraction/extractor.py)
   └── Ollama (qwen2.5:3b) + Pydantic JSON Schema enforcement
       │
       ▼
3. Deterministic Validation & RAG (src/store/sessional_db.py & src/rag/retriever.py)
   ├── SQLite Reference Ranges, Critical Thresholds & Multi-Marker Pattern Rules
   ├── Clinical Ratios (TG/HDL, Mentzer Index)
   └── ChromaDB (BAAI/bge-small-en-v1.5) fallback for unmapped tests
       │
       ▼
4. Dual-Audience Verbalization (src/generation/explainer.py)
   ├── Patient Summary (English via qwen2.5:3b | Hindi/Indic via gemma3:4b)
   └── Clinical Doctor Handoff Note (English) + Audit JSON Inspector
```

---

## Project Structure

```text
med-report-rag/
├── app.py                          # Streamlit UI, caching, and streaming workflow
├── requirements.txt                # Python dependencies
├── .env.example                    # Optional environment variable overrides
├── .gitignore                      # Excludes local PDFs, models, and virtual environments
├── data/
│   └── reference_db/
│       ├── biomarkers.json         # LOINC codes, aliases, units, and age/sex ranges
│       └── clinical_knowledge.json # Multi-marker pattern rules & unmapped test context
└── src/
    ├── ingestion/
    │   └── parser.py               # pdfplumber & PaddleOCR text/table extraction
    ├── extraction/
    │   └── extractor.py            # Pydantic-constrained local LLM extraction
    ├── store/
    │   └── sessional_db.py         # In-memory SQLite validation & clinical ratio engine
    ├── rag/
    │   └── retriever.py            # Offline ChromaDB vector fallback
    └── generation/
        └── explainer.py            # Streaming patient & doctor summary generators
```

---

## Setup & Installation

### 1. Prerequisites
- **Python 3.10+**
- **[Ollama](https://ollama.com/)** installed and running locally

### 2. Pull Required Local Models
```bash
ollama pull qwen2.5:3b
ollama pull gemma3:4b
```

### 3. Clone & Install Dependencies
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

# Optional: Copy environment template to customize models or paths
cp .env.example .env
```

### 4. Run the Application
```bash
streamlit run app.py
```