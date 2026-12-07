"""Sensor history: storage queries and the simple statistics the sensors tool reports.

Anomalies are z-scores against the machine's own readings in the window, because a technician can
check "3.2 standard deviations above this machine's mean"; an opaque model score cannot be checked.
"""

import statistics
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import SensorReading


@dataclass
class Summary:
    count: int
    mean: float
    std_dev: float
    min_value: float
    max_value: float


@dataclass
class Trend:
    direction: str  # "increasing" | "decreasing" | "stable"
    slope_per_hour: float
    r_squared: float


def to_utc(dt: datetime) -> datetime:
    """Readings are stored in UTC; a timestamp without an offset is taken as UTC."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


async def query_history(
    db: AsyncSession, equipment_id: str, metric: str, start: datetime, end: datetime
) -> list[SensorReading]:
    result = await db.execute(
        select(SensorReading)
        .where(
            SensorReading.equipment_id == equipment_id,
            SensorReading.metric == metric,
            SensorReading.recorded_at >= to_utc(start),
            SensorReading.recorded_at <= to_utc(end),
        )
        .order_by(SensorReading.recorded_at)
    )
    return list(result.scalars())


def summarize(values: list[float]) -> Summary:
    return Summary(
        count=len(values),
        mean=statistics.fmean(values),
        std_dev=statistics.pstdev(values) if len(values) > 1 else 0.0,
        min_value=min(values),
        max_value=max(values),
    )


def trend(times: list[datetime], values: list[float], min_r_squared: float = 0.1) -> Trend | None:
    """Linear fit over time; a weak fit (R² below min_r_squared) is reported as stable."""
    hours = np.array([(t - times[0]).total_seconds() / 3600 for t in times])
    if len(values) < 3 or np.allclose(hours, hours[0]):
        return None
    y = np.array(values)
    slope, intercept = np.polyfit(hours, y, 1)
    ss_res = float(np.sum((y - (slope * hours + intercept)) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    direction = "stable" if r2 < min_r_squared else ("increasing" if slope > 0 else "decreasing")
    return Trend(direction, float(slope), round(r2, 3))


def anomalies(values: list[float], z_threshold: float = 3.0) -> list[tuple[int, float]]:
    """(index, z-score) of readings at least z_threshold standard deviations from the mean."""
    if len(values) < 3 or statistics.pstdev(values) == 0:
        return []
    mean, std = statistics.fmean(values), statistics.pstdev(values)
    return [
        (i, round((v - mean) / std, 2))
        for i, v in enumerate(values)
        if abs(v - mean) >= z_threshold * std
    ]


def describe(metric: str, s: Summary, t: Trend | None, n_anomalies: int) -> str:
    parts = [f"{metric}: mean={s.mean:.2f}, range=[{s.min_value:.2f}, {s.max_value:.2f}]"]
    if t and t.direction != "stable":
        parts.append(f"trend is {t.direction} ({t.slope_per_hour:+.3f}/hr, R²={t.r_squared})")
    if n_anomalies:
        parts.append(
            f"{n_anomalies} statistical {'anomaly' if n_anomalies == 1 else 'anomalies'} detected"
        )
    return "; ".join(parts)
