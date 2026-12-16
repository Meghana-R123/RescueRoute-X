"""Travel-time estimation interfaces and road-network / baseline estimators.

Designed around local road-network graphs (NetworkX/OSMnx) and statistical or
ML speed models rather than external proprietary routing APIs.
"""

from abc import ABC, abstractmethod
from typing import Optional

from src.data.road_network import BengaluruRoadNetwork
from src.exceptions import DataValidationError, RoadNetworkError
from src.geo import haversine_km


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
    """Fallback/baseline estimator using great-circle distance and assumed speed.

    Intended strictly as a fallback or baseline reference, not as a substitute
    for shortest-path road-network distance calculations.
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
    """Travel-time estimator backed by NetworkX shortest-path road distances."""

    def __init__(
        self,
        road_network: BengaluruRoadNetwork,
        average_speed_kmh: float = 25.0,
    ) -> None:
        if road_network.graph is None:
            raise RoadNetworkError("Road network graph must be loaded before estimation.")
        if average_speed_kmh <= 0:
            raise DataValidationError("average_speed_kmh must be positive.")
        self.road_network = road_network
        self.average_speed_kmh = average_speed_kmh

    def estimate_minutes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        time_of_day_hour: Optional[int] = None,
    ) -> float:
        """Estimate travel time in minutes from Dijkstra road distance and assumed speed.

        Raises RoadNetworkError when no directed path exists between snapped nodes.
        """
        if time_of_day_hour is not None and not (0 <= time_of_day_hour <= 23):
            raise DataValidationError(
                f"time_of_day_hour must be in [0, 23], got {time_of_day_hour}."
            )

        distance_km = self.road_network.shortest_path_distance_km(
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            dest_lat=dest_lat,
            dest_lon=dest_lon,
        )
        return (distance_km / self.average_speed_kmh) * 60.0
