from app.ingestion.chunker import chunk_blocks
from app.ingestion.pdf_extractor import extract_pdf
from app.ingestion.pipeline import ingest_pdf
from app.rag.bm25 import bm25_search
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.retrieval import get_manual_section, hybrid_search, load_chunks, rank
from tests.helpers import MANUAL


def test_extractor_finds_sections_and_chunks_keep_them():
    blocks = extract_pdf(MANUAL).blocks
    headings = {b.text for b in blocks if b.block_type == "heading"}
    assert any("Troubleshooting" in h for h in headings)
    chunks = chunk_blocks(blocks, target_chars=1000, overlap_chars=150)
    assert chunks and all(c.content for c in chunks)
    assert any(c.section and "Troubleshooting" in c.section for c in chunks)


def test_bm25_and_fusion():
    corpus = [("a", "bearing grease interval"), ("b", "motor overheating fan"), ("c", "x")]
    assert [s.chunk_id for s in bm25_search("overheating motor", corpus, 5)] == ["b"]
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert fused[0][0] == "b"  # ranked by both lists


async def test_ingest_then_hybrid_search_cites_the_right_section(db):
    doc = await ingest_pdf(db, MANUAL, equipment_id="MOTOR-001")
    chunks = await load_chunks(db)
    assert doc.page_count > 0 and len(chunks) > 5

    results = await hybrid_search(db, "excessive vibration")
    assert results and "vibration" in results[0].content.lower()
    assert results[0].citation.startswith(f"[{MANUAL.name}, ")

    section = results[0].section
    assert section and await get_manual_section(db, doc.id, section)


async def test_ablation_switches(db):
    await ingest_pdf(db, MANUAL)
    chunks = await load_chunks(db)
    for flags in ({"use_dense": False}, {"use_bm25": False}, {"use_rerank": False}):
        assert rank("motor overheating", chunks, **flags)
    assert rank("   ", chunks) == []
