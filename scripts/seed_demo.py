"""Loads demo data: the sample motor manual and the real hydraulic rig sensor history.

    python scripts/seed_demo.py

The sensor CSV comes from scripts/download_real_sensor_data.py (UCI, CC BY 4.0). Safe to re-run.
"""

import asyncio
import csv
import sys
from datetime import datetime
from pathlib import Path

from sqlalchemy import func, select

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.db import Document, SensorReading, SessionLocal, create_tables  # noqa: E402
from app.ingestion.pipeline import ingest_pdf  # noqa: E402
from app.sensors import to_utc  # noqa: E402

MANUAL = ROOT / "data" / "manuals" / "electric_motor_manual.pdf"
SENSORS = ROOT / "data" / "sensors" / "hydraulic_001.csv"
MACHINE = "HYDRAULIC-001"


async def main() -> None:
    await create_tables()
    async with SessionLocal() as db:
        if not await db.scalar(select(Document).where(Document.filename == MANUAL.name)):
            await ingest_pdf(db, MANUAL, equipment_type="electric_motor", equipment_id="MOTOR-001")
            print(f"indexed {MANUAL.name}")
        has_readings = await db.scalar(
            select(func.count()).where(SensorReading.equipment_id == MACHINE)
        )
        if not has_readings and SENSORS.exists():
            with SENSORS.open() as f:
                rows = list(csv.DictReader(f))
            db.add_all(
                SensorReading(
                    equipment_id=MACHINE,
                    metric=metric,
                    value=float(value),
                    recorded_at=to_utc(datetime.fromisoformat(row["timestamp"])),
                )
                for row in rows
                for metric, value in row.items()
                if metric != "timestamp" and value
            )
            await db.commit()
            print(f"stored {len(rows)} sensor rows for {MACHINE}")


if __name__ == "__main__":
    asyncio.run(main())
