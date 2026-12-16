"""Synthetic emergency request generator for simulation experiments.

All requests produced here are synthetic and are not derived from real
emergency dispatch logs or 108/112 incident records.
"""

from datetime import datetime, timedelta, timezone
import random
from typing import Dict, List, Optional, Tuple

from src.config import BENGALURU_BBOX, BoundingBox
from src.exceptions import SimulationError
from src.models import EmergencyRequest, EmergencySeverity
from src.simulation.fleet import DEFAULT_BENGALURU_ZONES


class EmergencyRequestSimulator:
    """Generates reproducible synthetic emergency incident requests."""

    def __init__(
        self,
        seed: int = 42,
        bbox: BoundingBox = BENGALURU_BBOX,
        zone_centers: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> None:
        self._rng = random.Random(seed)
        self._bbox = bbox
        self._zone_centers = zone_centers or DEFAULT_BENGALURU_ZONES
        if not self._zone_centers:
            raise SimulationError("zone_centers cannot be empty.")

    def generate_batch(
        self,
        count: int,
        start_time: Optional[datetime] = None,
        mean_interarrival_minutes: float = 4.0,
        jitter_degrees: float = 0.02,
    ) -> List[EmergencyRequest]:
        """Generate a batch of synthetic emergency requests ordered by timestamp."""
        if count <= 0:
            raise SimulationError("count must be a positive integer.")
        if mean_interarrival_minutes <= 0:
            raise SimulationError("mean_interarrival_minutes must be positive.")

        current_time = start_time or datetime.now(timezone.utc)
        zones = list(self._zone_centers.keys())
        severities = list(EmergencySeverity)
        requests: List[EmergencyRequest] = []

        for idx in range(count):
            # Exponential inter-arrival offset to approximate Poisson arrivals.
            delta_minutes = self._rng.expovariate(1.0 / mean_interarrival_minutes)
            current_time = current_time + timedelta(minutes=delta_minutes)
            zone = self._rng.choice(zones)
            base_lat, base_lon = self._zone_centers[zone]
            lat = min(
                self._bbox.north,
                max(self._bbox.south, base_lat + self._rng.uniform(-jitter_degrees, jitter_degrees)),
            )
            lon = min(
                self._bbox.east,
                max(self._bbox.west, base_lon + self._rng.uniform(-jitter_degrees, jitter_degrees)),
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
