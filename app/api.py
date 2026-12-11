import shutil
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.runner import resume, run_diagnosis
from app.config import get_settings
from app.db import Approval, Diagnosis, Document, SensorReading, create_tables, get_db
from app.ingestion.pipeline import ingest_pdf
from app.sensors import to_utc


@asynccontextmanager
async def lifespan(_: FastAPI):
    await create_tables()
    yield


app = FastAPI(title="Industrial AI Copilot", lifespan=lifespan)
PAGE = Path(__file__).parent / "static" / "index.html"


class Reading(BaseModel):
    metric: str = Field(max_length=64)
    value: float
    recorded_at: datetime


class SensorBatch(BaseModel):
    equipment_id: str = Field(max_length=128)
    readings: list[Reading] = Field(min_length=1, max_length=10_000)


class DiagnosisRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    requested_by: str = Field(min_length=1, max_length=64)
    equipment_id: str | None = Field(default=None, max_length=128)
    readings: dict[str, float] | None = None


class Decision(BaseModel):
    reviewer: str = Field(min_length=1, max_length=64)
    decision: Literal["approved", "rejected"]
    comments: str | None = Field(default=None, max_length=2000)


def _out(d: Diagnosis, approval: Approval | None = None) -> dict:
    data = {c.name: getattr(d, c.name) for c in Diagnosis.__table__.columns}
    data["approval"] = (
        {
            "decision": approval.decision,
            "reviewer": approval.reviewer,
            "comments": approval.comments,
        }
        if approval
        else None
    )
    return data


async def _get(db: AsyncSession, diagnosis_id: str) -> Diagnosis:
    diagnosis = await db.get(Diagnosis, diagnosis_id)
    if diagnosis is None:
        raise HTTPException(404, "Diagnosis not found")
    return diagnosis


@app.get("/", include_in_schema=False)
async def page():
    """A small web page over this API, for trying it in a browser."""
    return FileResponse(PAGE)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/documents", status_code=201)
async def upload_document(
    file: UploadFile,
    equipment_type: str | None = Form(None),
    equipment_id: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
):
    if file.content_type != "application/pdf":
        raise HTTPException(415, "Only PDF files are supported")
    folder = Path(get_settings().upload_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(file.filename or "upload.pdf").name  # no directory parts from the client
    with path.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        doc = await ingest_pdf(db, path, equipment_type=equipment_type, equipment_id=equipment_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"id": doc.id, "filename": doc.filename, "pages": doc.page_count, "ocr": doc.used_ocr}


@app.get("/documents")
async def list_documents(db: AsyncSession = Depends(get_db)):
    docs = (await db.execute(select(Document).order_by(Document.created_at))).scalars()
    return [{"id": d.id, "filename": d.filename, "pages": d.page_count} for d in docs]


@app.post("/sensors", status_code=201)
async def add_readings(batch: SensorBatch, db: AsyncSession = Depends(get_db)):
    db.add_all(
        SensorReading(
            equipment_id=batch.equipment_id,
            metric=r.metric,
            value=r.value,
            recorded_at=to_utc(r.recorded_at),
        )
        for r in batch.readings
    )
    await db.commit()
    return {"stored": len(batch.readings)}


@app.post("/diagnoses", status_code=201)
async def diagnose(req: DiagnosisRequest, db: AsyncSession = Depends(get_db)):
    diagnosis = await run_diagnosis(
        db,
        req.question,
        requested_by=req.requested_by,
        equipment_id=req.equipment_id,
        readings=req.readings,
    )
    return _out(diagnosis)


@app.get("/diagnoses/{diagnosis_id}")
async def get_diagnosis(diagnosis_id: str, db: AsyncSession = Depends(get_db)):
    diagnosis = await _get(db, diagnosis_id)
    approval = await db.scalar(select(Approval).where(Approval.diagnosis_id == diagnosis_id))
    return _out(diagnosis, approval)


@app.get("/approvals/pending")
async def pending(db: AsyncSession = Depends(get_db)):
    decided = select(Approval.diagnosis_id)
    query = select(Diagnosis).where(
        Diagnosis.status == "completed",
        Diagnosis.requires_approval.is_(True),
        Diagnosis.id.not_in(decided),
    )
    return [_out(d) for d in (await db.execute(query.order_by(Diagnosis.created_at))).scalars()]


@app.post("/diagnoses/{diagnosis_id}/decision")
async def decide(diagnosis_id: str, body: Decision, db: AsyncSession = Depends(get_db)):
    diagnosis = await _get(db, diagnosis_id)
    if diagnosis.status != "completed":
        raise HTTPException(409, "Only a completed diagnosis can be approved or rejected")
    if body.reviewer == diagnosis.requested_by:
        raise HTTPException(403, "A second person must review a diagnosis")
    approval = Approval(diagnosis_id=diagnosis_id, **body.model_dump())
    db.add(approval)
    try:
        await db.commit()
    except IntegrityError as exc:  # one decision per diagnosis, enforced by a unique key
        raise HTTPException(409, "This diagnosis was already decided") from exc
    await resume(db, diagnosis_id, body.decision, body.reviewer)
    return _out(diagnosis, approval)
