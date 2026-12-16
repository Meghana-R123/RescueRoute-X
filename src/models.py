"""Typed domain models for RescueRoute-X."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, Optional

from src.exceptions import DataValidationError


def validate_coordinates(lat: float, lon: float) -> None:
    """Validate WGS84 latitude and longitude values."""
    if not (-90.0 <= lat <= 90.0):
        raise DataValidationError(f"Latitude out of range [-90, 90]: {lat}")
    if not (-180.0 <= lon <= 180.0):
        raise DataValidationError(f"Longitude out of range [-180, 180]: {lon}")


class AmbulanceStatus(str, Enum):
    """Operational state of a simulated ambulance unit."""

    IDLE = "idle"
    DISPATCHED = "dispatched"
    ON_SCENE = "on_scene"
    TRANSPORTING = "transporting"
    REDEPLOYING = "redeploying"
    OFFLINE = "offline"


class EmergencySeverity(str, Enum):
    """Simulated triage severity levels."""

    CRITICAL = "critical"
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"


@dataclass(frozen=True)
class Hospital:
    """Hospital destination node used in dispatch and transport modeling."""

    hospital_id: str
    name: str
    zone: str
    lat: float
    lon: float
    emergency_beds: int = 0
    trauma_capable: bool = True
    data_source: str = "synthetic_placeholder"
    is_simulated: bool = True

    def __post_init__(self) -> None:
        if not self.hospital_id.strip():
            raise DataValidationError("hospital_id must be non-empty.")
        if not self.name.strip():
            raise DataValidationError("Hospital name must be non-empty.")
        if self.emergency_beds < 0:
            raise DataValidationError("emergency_beds cannot be negative.")
        validate_coordinates(self.lat, self.lon)


@dataclass
class Ambulance:
    """Simulated ambulance unit."""

    ambulance_id: str
    base_zone: str
    lat: float
    lon: float
    status: AmbulanceStatus = AmbulanceStatus.IDLE
    vehicle_type: str = "ALS"
    assigned_request_id: Optional[str] = None
    is_simulated: bool = True

    def __post_init__(self) -> None:
        if not self.ambulance_id.strip():
            raise DataValidationError("ambulance_id must be non-empty.")
        validate_coordinates(self.lat, self.lon)


@dataclass(frozen=True)
class EmergencyRequest:
    """Simulated emergency incident request."""

    request_id: str
    zone: str
    lat: float
    lon: float
    created_at: datetime
    severity: EmergencySeverity = EmergencySeverity.HIGH
    is_simulated: bool = True

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise DataValidationError("request_id must be non-empty.")
        validate_coordinates(self.lat, self.lon)


@dataclass(frozen=True)
class DispatchAssignment:
    """Output of a dispatch optimization step."""

    request_id: str
    ambulance_id: str
    target_hospital_id: Optional[str]
    estimated_travel_minutes: float
    algorithm_name: str
    is_simulated: bool = True

    def __post_init__(self) -> None:
        if self.estimated_travel_minutes < 0:
            raise DataValidationError("estimated_travel_minutes cannot be negative.")


@dataclass(frozen=True)
class RedeploymentMove:
    """Single ambulance relocation recommendation."""

    ambulance_id: str
    from_zone: str
    to_zone: str
    target_lat: float
    target_lon: float

    def __post_init__(self) -> None:
        validate_coordinates(self.target_lat, self.target_lon)


@dataclass(frozen=True)
class RedeploymentPlan:
    """Collection of dynamic fleet relocation moves."""

    algorithm_name: str
    moves: tuple[RedeploymentMove, ...] = field(default_factory=tuple)
    objective_score: Optional[float] = None
    is_simulated: bool = True


@dataclass(frozen=True)
class EvaluationMetrics:
    """Summary metrics for coverage and spatial fairness evaluation."""

    total_requests: int
    covered_within_target: int
    coverage_rate: float
    mean_response_minutes: float
    p90_response_minutes: float
    jain_fairness_index: float
    zone_mean_response_minutes: Dict[str, float] = field(default_factory=dict)
    is_simulated: bool = True
