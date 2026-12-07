from datetime import UTC, datetime, timedelta

from app.db import SensorReading
from app.tools import run_tool, validate


def test_tool_arguments_are_validated():
    assert validate("delete_everything", {}) == "Unknown tool: delete_everything"
    assert "Missing" in validate("search_technical_documents", {})
    assert "Unknown argument" in validate("search_technical_documents", {"query": "x", "sql": "1"})
    bad_time = {"equipment_id": "M1", "metric": "t", "start_time": "yesterday", "end_time": "now"}
    assert "ISO 8601" in validate("query_sensor_history", bad_time)


async def test_sensor_history_reports_trend_and_anomaly_with_citation(db):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    values = [60.0 + i * 0.5 for i in range(30)]
    values[20] = 140.0
    db.add_all(
        SensorReading(
            equipment_id="M1", metric="temperature", value=v, recorded_at=start + timedelta(hours=i)
        )
        for i, v in enumerate(values)
    )
    await db.commit()
    args = {
        "equipment_id": "M1",
        "metric": "temperature",
        "start_time": "2026-01-01T00:00:00Z",
        "end_time": "2026-01-03T00:00:00Z",
    }
    result = await run_tool("query_sensor_history", args, db)
    assert result.error is None
    assert result.output["reading_count"] == 30
    assert result.output["trend"]["direction"] == "increasing"
    assert result.output["anomalies"][0]["value"] == 140.0
    assert result.citations == [result.evidence[0]["citation"]]
    assert "M1 sensor history, temperature" in result.citations[0]


async def test_tool_errors_are_returned_not_raised(db):
    result = await run_tool("query_sensor_history", {"equipment_id": "M1"}, db)
    assert result.error and result.error.startswith("Invalid tool input")
    empty = await run_tool("search_technical_documents", {"query": "anything"}, db)
    assert empty.output["message"] == "No relevant documentation found."
