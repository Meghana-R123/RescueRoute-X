
"""Event-driven ambulance lifecycle simulation."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import count
from typing import Dict, Iterable, List, Optional

from src.exceptions import SimulationError
from src.models import (
    Ambulance,
    AmbulanceStatus,
    DispatchAssignment,
    EmergencyRequest,
    Hospital,
)
from src.routing.travel_time import TravelTimeEstimator


@dataclass(frozen=True)
class LifecycleEvent:
    event_type: str
    timestamp: datetime
    ambulance_id: str
    request_id: str
    hospital_id: str
    latitude: float
    longitude: float


class AmbulanceLifecycleSimulator:
    """Simulates dispatch through hospital arrival and ambulance recovery."""

    def __init__(
        self,
        fleet,
        hospitals: Iterable[Hospital],
        travel_time_estimator: TravelTimeEstimator,
        start_time: datetime,
        treatment_minutes: float = 20.0,
        turnaround_minutes: float = 10.0,
    ):
        self._validate_datetime(start_time, "start_time")
        self._validate_duration(treatment_minutes, "treatment_minutes")
        self._validate_duration(turnaround_minutes, "turnaround_minutes")

        if fleet is None:
            raise SimulationError("fleet must not be None.")

        if travel_time_estimator is None:
            raise SimulationError("travel_time_estimator must not be None.")

        self.fleet = fleet
        self.travel_time_estimator = travel_time_estimator
        self.current_time = start_time
        self.treatment_minutes = float(treatment_minutes)
        self.turnaround_minutes = float(turnaround_minutes)

        self.hospitals: Dict[str, Hospital] = {}

        for hospital in hospitals:
            if hospital.hospital_id in self.hospitals:
                raise SimulationError(
                    f"Duplicate hospital ID: {hospital.hospital_id}"
                )
            self.hospitals[hospital.hospital_id] = hospital

        self._events = []
        self._sequence = count()
        self._request_hospitals: Dict[str, str] = {}
        self._active_requests: Dict[str, str] = {}
        self._completed_requests = set()
        self.history: List[LifecycleEvent] = []

    @staticmethod
    def _validate_datetime(value: datetime, name: str) -> None:
        if not isinstance(value, datetime):
            raise SimulationError(f"{name} must be a datetime.")

        if value.tzinfo is None or value.utcoffset() is None:
            raise SimulationError(f"{name} must be timezone-aware.")

    @staticmethod
    def _validate_duration(value: float, name: str) -> None:
        if isinstance(value, bool):
            raise SimulationError(
                f"{name} must be a finite non-negative number."
            )

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise SimulationError(
                f"{name} must be a finite non-negative number."
            )

        if not math.isfinite(number) or number < 0:
            raise SimulationError(
                f"{name} must be a finite non-negative number."
            )

    def _get_ambulance(self, ambulance_id: str) -> Ambulance:
        """Support both the real fleet API and simple test doubles."""

        ambulances = getattr(self.fleet, "fleet", None)

        if ambulances is None:
            ambulances = getattr(self.fleet, "ambulances", None)

        if ambulances is None:
            raise SimulationError(
                "Fleet must expose a 'fleet' or 'ambulances' collection."
            )

        if isinstance(ambulances, dict):
            ambulance = ambulances.get(ambulance_id)
        else:
            ambulance = next(
                (
                    item for item in ambulances
                    if item.ambulance_id == ambulance_id
                ),
                None,
            )

        if ambulance is None:
            raise SimulationError(f"Unknown ambulance: {ambulance_id}")

        return ambulance

    def _schedule(
        self,
        timestamp: datetime,
        event_type: str,
        ambulance_id: str,
        request_id: str,
        hospital_id: str,
    ) -> None:
        heapq.heappush(
            self._events,
            (
                timestamp,
                next(self._sequence),
                event_type,
                ambulance_id,
                request_id,
                hospital_id,
            ),
        )

    def _record(
        self,
        event_type: str,
        ambulance: Ambulance,
        request_id: str,
        hospital_id: str,
    ) -> None:
        self.history.append(
            LifecycleEvent(
                event_type=event_type,
                timestamp=self.current_time,
                ambulance_id=ambulance.ambulance_id,
                request_id=request_id,
                hospital_id=hospital_id,
                latitude=ambulance.lat,
                longitude=ambulance.lon,
            )
        )

    def dispatch(
        self,
        request: EmergencyRequest,
        assignment: DispatchAssignment,
    ) -> None:
        """Start the lifecycle for a valid dispatch assignment."""

        if request.request_id in self._active_requests:
            raise SimulationError(
                f"Request is already active: {request.request_id}"
            )

        if request.request_id in self._completed_requests:
            raise SimulationError(
                f"Request is already completed: {request.request_id}"
            )

        if assignment.request_id != request.request_id:
            raise SimulationError(
                "Assignment request ID does not match the emergency request."
            )

        if assignment.target_hospital_id is None:
            raise SimulationError("Assignment must specify a target hospital.")

        hospital = self.hospitals.get(assignment.target_hospital_id)

        if hospital is None:
            raise SimulationError(
                f"Unknown hospital: {assignment.target_hospital_id}"
            )

        ambulance = self._get_ambulance(assignment.ambulance_id)

        if ambulance.status != AmbulanceStatus.IDLE:
            raise SimulationError(
                f"Ambulance {ambulance.ambulance_id} is not IDLE."
            )

        self._validate_duration(
            assignment.estimated_travel_minutes,
            "estimated_travel_minutes",
        )

        arrival_time = self.current_time + timedelta(
            minutes=float(assignment.estimated_travel_minutes)
        )

        # Update the real fleet before recording the dispatch.
        self.fleet.update_status(
            ambulance.ambulance_id,
            AmbulanceStatus.DISPATCHED,
            request.request_id,
        )

        self._active_requests[request.request_id] = ambulance.ambulance_id
        self._request_hospitals[request.request_id] = hospital.hospital_id

        self._record(
            "DISPATCHED",
            ambulance,
            request.request_id,
            hospital.hospital_id,
        )

        self._schedule(
            arrival_time,
            "SCENE_ARRIVAL",
            ambulance.ambulance_id,
            request.request_id,
            hospital.hospital_id,
        )

    def _process_event(self, event) -> None:
        (
            timestamp,
            _,
            event_type,
            ambulance_id,
            request_id,
            hospital_id,
        ) = event

        ambulance = self._get_ambulance(ambulance_id)
        hospital = self.hospitals.get(hospital_id)

        if hospital is None:
            raise SimulationError(f"Unknown hospital in event: {hospital_id}")

        if self._active_requests.get(request_id) != ambulance_id:
            raise SimulationError(
                f"Lifecycle state mismatch for request {request_id}."
            )

        # Reject invalid event types before modifying simulation state.
        valid_events = {
            "SCENE_ARRIVAL",
            "TREATMENT_COMPLETE",
            "HOSPITAL_ARRIVAL",
            "TURNAROUND_COMPLETE",
        }

        if event_type not in valid_events:
            raise SimulationError(f"Unknown lifecycle event: {event_type}")

        self.current_time = timestamp

        if event_type == "SCENE_ARRIVAL":
            self.fleet.update_status(
                ambulance_id,
                AmbulanceStatus.ON_SCENE,
                request_id,
            )

            self._record(
                "ON_SCENE",
                ambulance,
                request_id,
                hospital_id,
            )

            self._schedule(
                timestamp + timedelta(minutes=self.treatment_minutes),
                "TREATMENT_COMPLETE",
                ambulance_id,
                request_id,
                hospital_id,
            )

        elif event_type == "TREATMENT_COMPLETE":
            # Estimate before changing ambulance state. If estimation fails,
            # the event remains pending and can be retried.
            travel_minutes = self.travel_time_estimator.estimate_minutes(
                ambulance.lat,
                ambulance.lon,
                hospital.lat,
                hospital.lon,
            )

            self._validate_duration(
                travel_minutes,
                "hospital_travel_minutes",
            )

            arrival_time = timestamp + timedelta(
                minutes=float(travel_minutes)
            )

            self.fleet.update_status(
                ambulance_id,
                AmbulanceStatus.TRANSPORTING,
                request_id,
            )

            self._record(
                "TRANSPORTING",
                ambulance,
                request_id,
                hospital_id,
            )

            self._schedule(
                arrival_time,
                "HOSPITAL_ARRIVAL",
                ambulance_id,
                request_id,
                hospital_id,
            )

        elif event_type == "HOSPITAL_ARRIVAL":
            ambulance.lat = hospital.lat
            ambulance.lon = hospital.lon

            self._record(
                "HOSPITAL_ARRIVAL",
                ambulance,
                request_id,
                hospital_id,
            )

            self._schedule(
                timestamp + timedelta(minutes=self.turnaround_minutes),
                "TURNAROUND_COMPLETE",
                ambulance_id,
                request_id,
                hospital_id,
            )

        elif event_type == "TURNAROUND_COMPLETE":
            self.fleet.update_status(
                ambulance_id,
                AmbulanceStatus.IDLE,
                None,
            )

            self._record(
                "TURNAROUND_COMPLETE",
                ambulance,
                request_id,
                hospital_id,
            )

            del self._active_requests[request_id]
            del self._request_hospitals[request_id]
            self._completed_requests.add(request_id)

    def advance_to(self, target_time: datetime) -> List[LifecycleEvent]:
        """Process all scheduled events up to target_time."""

        self._validate_datetime(target_time, "target_time")

        if target_time < self.current_time:
            raise SimulationError(
                "Cannot advance simulation backwards in time."
            )

        previous_count = len(self.history)

        while self._events and self._events[0][0] <= target_time:
            # Peek first. Remove the event only after successful processing.
            event = self._events[0]

            self._process_event(event)

            heapq.heappop(self._events)

        self.current_time = target_time

        return self.history[previous_count:]

    @property
    def active_requests(self) -> Dict[str, str]:
        return dict(self._active_requests)

    @property
    def completed_requests(self) -> set:
        return set(self._completed_requests)

    @property
    def pending_event_count(self) -> int:
        return len(self._events)
