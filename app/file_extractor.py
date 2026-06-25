import os

import pdfplumber

from .ocr import extract_text as ocr_extract_text
from .utils import log_error

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp", ".gif"}

MIN_EMBEDDED_TEXT_CHARS = 10


def extract_text_from_file(file_path):
    
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt":
        return _extract_from_txt(file_path)
    if ext in IMAGE_EXTENSIONS:
        return ocr_extract_text(file_path)
    if ext == ".pdf":
        return _extract_from_pdf(file_path)

    raise ValueError(
        f"Unsupported file type '{ext}'. Supported: .txt, .pdf, "
        f"{', '.join(sorted(IMAGE_EXTENSIONS))}"
    )


def _extract_from_txt(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _extract_from_pdf(file_path):
    text_parts = []

    with pdfplumber.open(file_path) as pdf:
        if len(pdf.pages) == 0:
            raise ValueError(f"PDF '{file_path}' has no pages.")

        for page_number, page in enumerate(pdf.pages, start=1):
            embedded_text = (page.extract_text() or "").strip()

            if len(embedded_text) >= MIN_EMBEDDED_TEXT_CHARS:
                text_parts.append(embedded_text)
            else:
                
                log_error(
                    f"Page {page_number} of '{file_path}' has no embedded "
                    f"text layer, falling back to OCR."
                )
                page_image = page.to_image(resolution=200).original
                text_parts.append(ocr_extract_text(page_image))

    return "\n".join(text_parts)
