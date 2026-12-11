import pytest
from httpx import ASGITransport, AsyncClient

from app.api import app
from tests.helpers import MANUAL, FakeModel


@pytest.fixture
async def client(db, monkeypatch):
    monkeypatch.setattr("app.agents.runner.call_model", FakeModel(severity="high"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_upload_diagnose_and_second_person_approval(client):
    with MANUAL.open("rb") as f:
        r = await client.post(
            "/documents",
            files={"file": (MANUAL.name, f, "application/pdf")},
            data={"equipment_id": "MOTOR-001"},
        )
    assert r.status_code == 201 and r.json()["pages"] > 0

    r = await client.post(
        "/sensors",
        json={
            "equipment_id": "MOTOR-001",
            "readings": [
                {"metric": "temperature", "value": 82.5, "recorded_at": "2026-01-01T10:00:00Z"}
            ],
        },
    )
    assert r.json() == {"stored": 1}

    r = await client.post(
        "/diagnoses",
        json={"question": "Motor vibrates", "requested_by": "ana", "equipment_id": "MOTOR-001"},
    )
    diagnosis = r.json()
    assert r.status_code == 201 and diagnosis["status"] == "completed"
    assert diagnosis["requires_approval"]  # severity "high"
    pending = (await client.get("/approvals/pending")).json()
    assert [d["id"] for d in pending] == [diagnosis["id"]]

    url = f"/diagnoses/{diagnosis['id']}/decision"
    assert (
        await client.post(url, json={"reviewer": "ana", "decision": "approved"})
    ).status_code == 403
    r = await client.post(url, json={"reviewer": "ben", "decision": "approved"})
    assert r.status_code == 200 and r.json()["approval"]["reviewer"] == "ben"
    assert (
        await client.post(url, json={"reviewer": "cy", "decision": "rejected"})
    ).status_code == 409
    assert (await client.get("/approvals/pending")).json() == []


async def test_approved_diagnoses_become_searchable_incidents(client, db):
    from app.tools import run_tool

    r = await client.post(
        "/diagnoses",
        json={
            "question": "Bearing noise on conveyor",
            "requested_by": "ana",
            "equipment_id": "CONV-7",
        },
    )
    url = f"/diagnoses/{r.json()['id']}/decision"
    await client.post(url, json={"reviewer": "ben", "decision": "approved"})

    found = await run_tool("search_past_incidents", {"query": "bearing noise conveyor"}, db)
    assert found.citations and "CONV-7" in found.citations[0]


async def test_rejects_non_pdf_and_unknown_ids(client):
    r = await client.post("/documents", files={"file": ("a.txt", b"hi", "text/plain")})
    assert r.status_code == 415
    assert (await client.get("/diagnoses/nope")).status_code == 404


async def test_web_page_is_served(client):
    r = await client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "Industrial AI Copilot" in r.text
