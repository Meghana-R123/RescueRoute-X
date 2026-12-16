
"""Synthetic emergency request generator for simulation experiments.

All requests produced here are synthetic and are not derived from real
emergency dispatch logs or 108/112 incident records.
"""

from datetime import datetime, timedelta, timezone
import math
import random
from typing import Dict, List, Optional, Tuple

from src.config import BENGALURU_BBOX, BoundingBox
from src.exceptions import SimulationError
from src.models import EmergencyRequest, EmergencySeverity
from src.simulation.fleet import (
    DEFAULT_BENGALURU_ZONES,
    _validate_zone_centers,
)


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SimulationError(f"{name} must be a positive integer.")


def _validate_nonnegative_finite(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or value < 0
    ):
        raise SimulationError(
            f"{name} must be a finite non-negative number."
        )


def _validate_positive_finite(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or value <= 0
    ):
        raise SimulationError(
            f"{name} must be a finite positive number."
        )


class EmergencyRequestSimulator:
    """Generates reproducible synthetic emergency incident requests."""

    def __init__(
        self,
        seed: int = 42,
        bbox: BoundingBox = BENGALURU_BBOX,
        zone_centers: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> None:
        if not isinstance(bbox, BoundingBox):
            raise SimulationError("bbox must be a BoundingBox instance.")

        self._rng = random.Random(seed)
        self._bbox = bbox
        self._zone_centers = (
            DEFAULT_BENGALURU_ZONES
            if zone_centers is None
            else zone_centers
        )

        _validate_zone_centers(self._zone_centers, self._bbox)

    def generate_batch(
        self,
        count: int,
        start_time: Optional[datetime] = None,
        mean_interarrival_minutes: float = 4.0,
        jitter_degrees: float = 0.02,
    ) -> List[EmergencyRequest]:
        """Generate ordered synthetic requests using exponential arrivals."""
        _validate_positive_integer(count, "count")
        _validate_positive_finite(
            mean_interarrival_minutes,
            "mean_interarrival_minutes",
        )
        _validate_nonnegative_finite(jitter_degrees, "jitter_degrees")

        current_time = (
            datetime.now(timezone.utc)
            if start_time is None
            else start_time
        )

        if not isinstance(current_time, datetime):
            raise SimulationError("start_time must be a datetime instance.")

        if (
            current_time.tzinfo is None
            or current_time.utcoffset() is None
        ):
            raise SimulationError(
                "start_time must be timezone-aware."
            )

        zones = list(self._zone_centers.keys())
        severities = list(EmergencySeverity)
        requests: List[EmergencyRequest] = []

        for idx in range(count):
            delta_minutes = self._rng.expovariate(
                1.0 / mean_interarrival_minutes
            )
            current_time += timedelta(minutes=delta_minutes)

            zone = self._rng.choice(zones)
            base_lat, base_lon = self._zone_centers[zone]

            lat = min(
                self._bbox.north,
                max(
                    self._bbox.south,
                    base_lat + self._rng.uniform(
                        -jitter_degrees, jitter_degrees
                    ),
                ),
            )
            lon = min(
                self._bbox.east,
                max(
                    self._bbox.west,
                    base_lon + self._rng.uniform(
                        -jitter_degrees, jitter_degrees
                    ),
                ),
            )

            requests.append(
                EmergencyRequest(
                    request_id=f"SIM_REQ_{idx + 1:04d}",
                    zone=zone,
                    lat=round(lat, 6),
                    lon=round(lon, 6),
                    created_at=current_time,
                    severity=self._rng.choice(severities),
                    is_simulated=True,
                )
            )

        return requests
