"""Ambulance dispatch optimization interfaces and baseline stub."""

from abc import ABC, abstractmethod
from typing import List, Optional

from src.exceptions import OptimizationError
from src.models import (
    Ambulance,
    AmbulanceStatus,
    DispatchAssignment,
    EmergencyRequest,
    Hospital,
)
from src.routing.travel_time import TravelTimeEstimator


class DispatchOptimizer(ABC):
    """Abstract base class for ambulance dispatch decision algorithms."""

    algorithm_name: str = "base_dispatch_optimizer"

    @abstractmethod
    def select_dispatch(
        self,
        request: EmergencyRequest,
        fleet: List[Ambulance],
        hospitals: Optional[List[Hospital]] = None,
    ) -> DispatchAssignment:
        """Select an available ambulance (and optional destination hospital)."""


class NearestAvailableDispatchStub(DispatchOptimizer):
    """Minimal baseline dispatch stub selecting the lowest estimated travel time.

    Serves as a clean interface reference while OR-Tools / stochastic / dynamic
    dispatch formulations are developed in subsequent research phases.
    """

    algorithm_name = "nearest_available_baseline_stub"

    def __init__(self, travel_time_estimator: TravelTimeEstimator) -> None:
        self.travel_time_estimator = travel_time_estimator

    def select_dispatch(
        self,
        request: EmergencyRequest,
        fleet: List[Ambulance],
        hospitals: Optional[List[Hospital]] = None,
    ) -> DispatchAssignment:
        available = [amb for amb in fleet if amb.status == AmbulanceStatus.IDLE]
        if not available:
            raise OptimizationError(
                f"No idle ambulances available to dispatch for {request.request_id}."
            )

        best_ambulance: Optional[Ambulance] = None
        best_minutes = float("inf")

        for amb in available:
            eta = self.travel_time_estimator.estimate_minutes(
                amb.lat,
                amb.lon,
                request.lat,
                request.lon,
            )
            if eta < best_minutes:
                best_minutes = eta
                best_ambulance = amb

        if best_ambulance is None:
            raise OptimizationError("Failed to select an ambulance during dispatch.")

        target_hospital_id: Optional[str] = None
        if hospitals:
            nearest_hospital = min(
                hospitals,
                key=lambda hosp: self.travel_time_estimator.estimate_minutes(
                    request.lat,
                    request.lon,
                    hosp.lat,
                    hosp.lon,
                ),
            )
            target_hospital_id = nearest_hospital.hospital_id

        return DispatchAssignment(
            request_id=request.request_id,
            ambulance_id=best_ambulance.ambulance_id,
            target_hospital_id=target_hospital_id,
            estimated_travel_minutes=round(best_minutes, 3),
            algorithm_name=self.algorithm_name,
            is_simulated=request.is_simulated or best_ambulance.is_simulated,
        )
