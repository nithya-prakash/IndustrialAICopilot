"""OCR for scanned pages. OCR output has no font sizes, so headings come from the text-pattern
rule in pdf_extractor only."""

from pathlib import Path

import pytesseract
from pdf2image import convert_from_path

from app.ingestion.pdf_extractor import ExtractedBlock, text_pattern_heading_level


def ocr_pages(path: Path, page_numbers: list[int]) -> list[ExtractedBlock]:
    if not page_numbers:
        return []

    # One page at a time: rendering the span from first to last scanned page ran a 321-page guide
    # out of memory.
    blocks: list[ExtractedBlock] = []
    for page_number in sorted(set(page_numbers)):
        images = convert_from_path(str(path), first_page=page_number, last_page=page_number)
        for image in images:
            text = pytesseract.image_to_string(image)
            blocks.extend(_classify_lines(text, page_number))
    return blocks


def _classify_lines(text: str, page_number: int) -> list[ExtractedBlock]:
    blocks: list[ExtractedBlock] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        level = text_pattern_heading_level(line)
        if level is not None:
            blocks.append(
                ExtractedBlock(page_number, "heading", level, line, level_source="pattern")
            )
        else:
            blocks.append(ExtractedBlock(page_number, "text", 0, line))
    return blocks
