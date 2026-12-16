"""Travel-time estimation interfaces and baseline estimators.

Designed around local road-network graphs (NetworkX/OSMnx) and statistical or
ML speed models rather than external proprietary routing APIs.
"""

from abc import ABC, abstractmethod
import math
from typing import Optional

from src.data.road_network import BengaluruRoadNetwork
from src.exceptions import DataValidationError, RoadNetworkError
from src.models import validate_coordinates


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    validate_coordinates(lat1, lon1)
    validate_coordinates(lat2, lon2)

    earth_radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return earth_radius_km * c


class TravelTimeEstimator(ABC):
    """Abstract interface for ambulance travel-time estimation."""

    @abstractmethod
    def estimate_minutes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
    ) -> float:
        """Estimate travel duration in minutes between two coordinates."""


class HaversineTravelTimeEstimator(TravelTimeEstimator):
    """Simple baseline estimator using great-circle distance and assumed speed.

    Intended strictly as a baseline reference and architectural placeholder before
    graph shortest-path and congestion-aware ML models are integrated.
    """

    def __init__(
        self,
        average_speed_kmh: float = 25.0,
        circuity_factor: float = 1.35,
    ) -> None:
        if average_speed_kmh <= 0:
            raise DataValidationError("average_speed_kmh must be positive.")
        if circuity_factor < 1.0:
            raise DataValidationError("circuity_factor must be >= 1.0.")
        self.average_speed_kmh = average_speed_kmh
        self.circuity_factor = circuity_factor

    def estimate_minutes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
    ) -> float:
        distance_km = haversine_km(origin_lat, origin_lon, dest_lat, dest_lon)
        adjusted_km = distance_km * self.circuity_factor
        return (adjusted_km / self.average_speed_kmh) * 60.0


class RoadNetworkTravelTimeEstimator(TravelTimeEstimator):
    """Placeholder interface for graph-based / ML-assisted travel-time estimation."""

    def __init__(
        self,
        road_network: BengaluruRoadNetwork,
        fallback_speed_kmh: float = 25.0,
    ) -> None:
        if road_network.graph is None:
            raise RoadNetworkError("Road network graph must be loaded before estimation.")
        self.road_network = road_network
        self.fallback_speed_kmh = fallback_speed_kmh
        self._fallback = HaversineTravelTimeEstimator(average_speed_kmh=fallback_speed_kmh)

    def estimate_minutes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        time_of_day_hour: Optional[int] = None,
    ) -> float:
        """Estimate travel time on the road graph.

        TODO: Replace baseline fallback with shortest-path routing over weighted
        road-network edges and trained congestion-aware travel-time predictors.
        """
        _ = time_of_day_hour
        return self._fallback.estimate_minutes(origin_lat, origin_lon, dest_lat, dest_lon)
