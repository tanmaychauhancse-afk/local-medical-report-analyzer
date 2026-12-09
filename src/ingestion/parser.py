import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"

import tempfile
import pymupdf
import pdfplumber
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=1)
def _get_OCR_engine():
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        raise RuntimeError(
            "Scanned document/image detected, but PaddleOCR is not installed. "
            "Run: pip install paddlepaddle paddleocr"
        )
    return PaddleOCR(
        lang="en",
        enable_mkldnn=False,
        use_doc_unwarping=False,
        use_doc_orientation_classify=False,
        use_textline_orientation=False,
    )


def _ocr_single_image(image_path: str) -> str:
    ocr = _get_OCR_engine()
    result = ocr.predict(image_path) if hasattr(ocr, "predict") else ocr.ocr(image_path)

    lines = []
    for res in result or []:
        if isinstance(res, dict):
            texts = res.get("rec_texts", [])
            polys = res.get("rec_polys", [])
        else:
            texts = [line[1][0] for line in (res or [])]
            polys = [line[0] for line in (res or [])]

        if not texts:
            continue

        paired = sorted(
            zip(polys, texts),
            key=lambda item: (round(float(item[0][0][1]) / 12), float(item[0][0][0]))
        )
        rows: dict[int, list[tuple[float, str]]] = {}

        for poly, text in paired:
            row_key = round(float(poly[0][1]) / 12)
            rows.setdefault(row_key, []).append((float(poly[0][0]), text))

        for row_key in sorted(rows.keys()):
            row_tokens = sorted(rows[row_key], key=lambda t: t[0])
            lines.append("  ".join(t[1] for t in row_tokens))

    return "\n".join(lines)


def extract_with_ocr(file_path: str) -> str:
    path = Path(file_path)
    if path.suffix.lower() != ".pdf":
        return _ocr_single_image(str(path))

    page_texts = []
    with pymupdf.open(str(path)) as doc:
        for page_num, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=200)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_img:
                tmp_img_path = tmp_img.name
            try:
                pix.save(tmp_img_path)
                page_texts.append(f"---PAGE {page_num}---")
                page_texts.append(_ocr_single_image(tmp_img_path))
            finally:
                Path(tmp_img_path).unlink(missing_ok=True)

    return "\n".join(page_texts)


def extract_report_content(file_path: str) -> str:
    path = Path(file_path)

    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        return extract_with_ocr(str(path))

    with pymupdf.open(file_path) as doc:
        has_text = any(len(page.get_text().strip()) > 50 for page in doc)

    if not has_text:
        return extract_with_ocr(str(path))

    extracted_blocks = []
    with pdfplumber.open(file_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            extracted_blocks.append(f"---PAGE {page_num}---")
            layout_text = page.extract_text(layout=True) or ""
            extracted_blocks.append(layout_text)

            tables = page.extract_tables()
            if tables:
                extracted_blocks.append("\n[EXTRACTED TABLES]")
                for table in tables:
                    for row in table:
                        split_cells = [
                            [line.strip() for line in (cell or "").split("\n") if line.strip()]
                            for cell in row
                        ]
                        max_lines = max((len(c) for c in split_cells), default=0)
                        for idx in range(max_lines):
                            sub_rows = [c[idx] if idx < len(c) else "" for c in split_cells]
                            if any(sub_rows):
                                extracted_blocks.append(" | ".join(sub_rows))

    return "\n".join(extracted_blocks)