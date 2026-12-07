"""PDF -> text blocks (OCR for scanned pages) -> chunks -> database rows + Qdrant vectors."""

import shutil
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db import Chunk, Document
from app.ingestion.chunker import chunk_blocks
from app.ingestion.pdf_extractor import extract_pdf
from app.rag import qdrant_store
from app.rag.embeddings import embed_texts


def _ocr(path: Path, pages: list[int]):
    if not shutil.which("tesseract"):
        print(f"tesseract not installed: {len(pages)} scanned page(s) of {path.name} skipped")
        return []
    from app.ingestion.ocr import ocr_pages

    return ocr_pages(path, pages)


async def ingest_pdf(
    db: AsyncSession,
    path: Path,
    *,
    filename: str | None = None,
    equipment_type: str | None = None,
    equipment_id: str | None = None,
) -> Document:
    settings = get_settings()
    extraction = extract_pdf(path)
    blocks, ocr_blocks = extraction.blocks, []
    if extraction.low_text_pages:
        scanned = set(extraction.low_text_pages)
        ocr_blocks = _ocr(path, extraction.low_text_pages)
        blocks = [b for b in blocks if b.page_number not in scanned] + ocr_blocks
        blocks.sort(key=lambda b: b.page_number)

    pieces = chunk_blocks(blocks, settings.chunk_target_chars, settings.chunk_overlap_chars)
    if not pieces:
        raise ValueError(f"No extractable text in {path.name}")

    document = Document(
        filename=filename or path.name,
        equipment_type=equipment_type,
        equipment_id=equipment_id,
        page_count=extraction.page_count,
        used_ocr=bool(ocr_blocks),
    )
    db.add(document)
    await db.flush()
    rows = [
        Chunk(
            document_id=document.id,
            chunk_index=p.chunk_index,
            page_number=p.page_number,
            section=p.section,
            subsection=p.subsection,
            content=p.content,
        )
        for p in pieces
    ]
    db.add_all(rows)
    await db.flush()
    vectors = embed_texts([r.content for r in rows])
    qdrant_store.upsert(
        [(r.id, v, {"document_id": document.id}) for r, v in zip(rows, vectors, strict=True)]
    )
    await db.commit()
    return document
