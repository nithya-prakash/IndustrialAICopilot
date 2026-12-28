"""Work orders made from diagnoses, as the n8n ticket flow (automation/n8n) creates them."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.api import app
from app.db import Diagnosis


@pytest.fixture
async def client(db):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def add_diagnosis(db, *, severity="high", requires_approval=True, status="completed") -> str:
    diagnosis = Diagnosis(
        requested_by="ana",
        equipment_id="MOTOR-001",
        question="Motor runs hot",
        status=status,
        summary="Bearing wear is the likely cause.",
        recommended_action="Replace the drive-end bearing.",
        recommended_checks=["Measure vibration at the drive end"],
        severity=severity,
        requires_approval=requires_approval,
    )
    db.add(diagnosis)
    await db.commit()
    return diagnosis.id


async def test_a_diagnosis_becomes_one_work_order_and_follows_its_approval(client, db):
    diagnosis_id = await add_diagnosis(db, severity="high")
    first = await client.post(
        "/work-orders", json={"diagnosis_id": diagnosis_id, "ticket_ref": "T-17"}
    )
    assert first.status_code == 201
    order = first.json()
    assert (order["number"], order["priority"], order["status"]) == (
        "WO-00001",
        "P2",
        "awaiting_approval",
    )
    assert order["ticket_ref"] == "T-17" and order["recommended_checks"] == [
        "Measure vibration at the drive end"
    ]

    again = await client.post("/work-orders", json={"diagnosis_id": diagnosis_id})
    assert (
        again.status_code == 200 and again.json()["id"] == order["id"]
    )  # a retry makes no duplicate

    decided = await client.post(
        f"/diagnoses/{diagnosis_id}/decision", json={"reviewer": "ben", "decision": "approved"}
    )
    assert decided.status_code == 200
    listed = (await client.get("/work-orders")).json()
    assert [(o["number"], o["status"]) for o in listed] == [("WO-00001", "open")]


async def test_priority_from_severity_and_cancelled_when_rejected(client, db):
    low = await add_diagnosis(db, severity="low", requires_approval=False)
    critical = await add_diagnosis(db, severity="critical")
    assert (await client.post("/work-orders", json={"diagnosis_id": low})).json()[
        "priority"
    ] == "P4"
    assert (await client.post("/work-orders", json={"diagnosis_id": critical})).json()[
        "priority"
    ] == "P1"
    await client.post(
        f"/diagnoses/{critical}/decision", json={"reviewer": "ben", "decision": "rejected"}
    )

    statuses = {o["priority"]: o["status"] for o in (await client.get("/work-orders")).json()}
    assert statuses == {"P4": "open", "P1": "cancelled"}
    cancelled = (await client.get("/work-orders", params={"status": "cancelled"})).json()
    assert [o["priority"] for o in cancelled] == ["P1"]


async def test_unknown_or_failed_diagnoses_make_no_work_order(client, db):
    assert (await client.post("/work-orders", json={"diagnosis_id": "missing"})).status_code == 404
    failed = await add_diagnosis(db, status="failed")
    assert (await client.post("/work-orders", json={"diagnosis_id": failed})).status_code == 409
    assert (await client.get("/work-orders")).json() == []


async def test_a_ticket_sent_twice_keeps_one_work_order(client, db):
    first = await add_diagnosis(db)
    second = await add_diagnosis(db)  # the same ticket, diagnosed again after a resend
    made = await client.post("/work-orders", json={"diagnosis_id": first, "ticket_ref": "T-9"})
    again = await client.post("/work-orders", json={"diagnosis_id": second, "ticket_ref": "T-9"})
    assert (made.status_code, again.status_code) == (201, 200)
    assert again.json()["id"] == made.json()["id"] and again.json()["diagnosis_id"] == first
    found = (await client.get("/work-orders", params={"ticket_ref": "T-9"})).json()
    assert [o["number"] for o in found] == ["WO-00001"]
    assert (await client.get("/work-orders", params={"ticket_ref": "T-10"})).json() == []
