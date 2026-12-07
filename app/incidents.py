"""Past incidents: earlier diagnoses a supervisor approved, found by meaning.

Only approved diagnoses are remembered, so a model's earlier mistake cannot feed later answers.
It embeds the 200 most recent approved incidents per call: fine for hundreds, not thousands.
"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import Approval, Diagnosis
from app.rag.embeddings import embed_texts

MAX_CANDIDATES = 200
MIN_SIMILARITY = 0.30
SAME_EQUIPMENT_BONUS = 0.10


def _text(d: Diagnosis) -> str:
    causes = "; ".join(c.get("cause", "") for c in d.possible_causes[:3])
    return f"{d.question}. {d.summary or ''}. {causes}"


async def search_past_incidents(
    db: AsyncSession, query: str, equipment_id: str | None = None, limit: int = 3
) -> list[tuple[float, Diagnosis]]:
    result = await db.execute(
        select(Diagnosis)
        .join(Approval, Approval.diagnosis_id == Diagnosis.id)
        .where(Diagnosis.status == "completed", Approval.decision == "approved")
        .order_by(Diagnosis.created_at.desc())
        .limit(MAX_CANDIDATES)
    )
    past = list(result.scalars())
    if not past or not query.strip():
        return []
    query_vec, *vectors = embed_texts([query, *[_text(d) for d in past]])
    scored = []
    for d, vec in zip(past, vectors, strict=True):
        similarity = sum(a * b for a, b in zip(query_vec, vec, strict=True))  # unit vectors
        if similarity < MIN_SIMILARITY:
            continue
        if equipment_id and d.equipment_id == equipment_id:
            similarity += SAME_EQUIPMENT_BONUS
        scored.append((round(similarity, 3), d))
    return sorted(scored, key=lambda pair: -pair[0])[:limit]
