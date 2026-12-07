"""The evaluation index: the sample manual plus every PDF in data/manuals/eval (3 synthetic manuals
and the real DOE/PNNL documents from scripts/download_real_manuals.py)."""

from sqlalchemy import select

from app.db import Document, SessionLocal, create_tables
from app.ingestion.pipeline import ingest_pdf
from app.rag.retrieval import load_chunks
from evaluation import DATA

MANUALS = [
    DATA / "manuals" / "electric_motor_manual.pdf",
    *sorted((DATA / "manuals" / "eval").glob("*.pdf")),
]


async def ensure_index() -> None:
    await create_tables()
    async with SessionLocal() as db:
        indexed = set((await db.execute(select(Document.filename))).scalars())
        for path in MANUALS:
            if path.name not in indexed:
                print(f"indexing {path.name} (first run only)")
                await ingest_pdf(db, path, equipment_type=path.stem)
        print(f"index: {len(MANUALS)} documents, {len(await load_chunks(db))} chunks")
