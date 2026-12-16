
"""Travel-time estimation using road attributes and time-of-day speed profiles.

Road-class speeds and hourly traffic factors are configurable modelling
assumptions. OSM maxspeed is treated as a legal upper speed limit, not
as an observed driving speed. No live traffic data is used.
"""

import math
import re
from abc import ABC, abstractmethod
from typing import Dict, Optional

import networkx as nx

from src.data.road_network import BengaluruRoadNetwork
from src.exceptions import DataValidationError, RoadNetworkError
from src.geo import haversine_km


DEFAULT_ROAD_SPEEDS_KMH: Dict[str, float] = {
    "motorway": 55.0,
    "motorway_link": 35.0,
    "trunk": 45.0,
    "trunk_link": 30.0,
    "primary": 35.0,
    "primary_link": 25.0,
    "secondary": 30.0,
    "secondary_link": 22.0,
    "tertiary": 25.0,
    "tertiary_link": 20.0,
    "residential": 22.0,
    "living_street": 12.0,
    "unclassified": 20.0,
    "service": 12.0,
}

DEFAULT_HOURLY_SPEED_FACTORS: Dict[str, float] = {
    "night": 0.95,
    "early_morning": 1.00,
    "morning_peak": 0.60,
    "midday": 0.80,
    "evening_peak": 0.55,
    "late_evening": 0.90,
}


def get_time_period(hour: int) -> str:
    """Map a 24-hour clock hour to a traffic period."""

    if isinstance(hour, bool) or not isinstance(hour, int):
        raise DataValidationError(
            "time_of_day_hour must be an integer from 0 to 23."
        )

    if not 0 <= hour <= 23:
        raise DataValidationError(
            "time_of_day_hour must be in [0, 23]."
        )

    if 0 <= hour <= 5:
        return "night"
    if 6 <= hour <= 7:
        return "early_morning"
    if 8 <= hour <= 11:
        return "morning_peak"
    if 12 <= hour <= 15:
        return "midday"
    if 16 <= hour <= 20:
        return "evening_peak"
    return "late_evening"


def parse_maxspeed_kmh(value: object) -> Optional[float]:
    """Parse a valid numeric OSM maxspeed value into km/h."""

    if value is None:
        return None

    text = str(value).strip().lower()

    if not text or text in {
        "nan", "none", "signals", "variable", "walk"
    }:
        return None

    text = text.split(";")[0].strip()

    match = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*(km/h|kmh|kph|mph)?",
        text,
    )

    if not match:
        return None

    try:
        speed = float(match.group(1))

        if not math.isfinite(speed) or speed <= 0:
            return None

        if match.group(2) == "mph":
            speed *= 1.609344

    except (ValueError, OverflowError):
        return None

    if not math.isfinite(speed) or speed <= 0:
        return None

    return speed


class TravelTimeEstimator(ABC):
    """Abstract interface for travel-time estimation."""

    @abstractmethod
    def estimate_minutes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
    ) -> float:
        """Estimate travel duration in minutes."""


class HaversineTravelTimeEstimator(TravelTimeEstimator):
    """Straight-line distance baseline with an assumed circuity factor."""

    def __init__(
        self,
        average_speed_kmh: float = 25.0,
        circuity_factor: float = 1.35,
    ) -> None:
        if isinstance(average_speed_kmh, bool) or isinstance(circuity_factor, bool):
            raise DataValidationError(
                "Speed and circuity factor must be numeric, not boolean."
            )

        try:
            average_speed_kmh = float(average_speed_kmh)
            circuity_factor = float(circuity_factor)
        except (TypeError, ValueError, OverflowError) as exc:
            raise DataValidationError(
                "Speed and circuity factor must be numeric."
            ) from exc

        if not math.isfinite(average_speed_kmh) or average_speed_kmh <= 0:
            raise DataValidationError(
                "average_speed_kmh must be positive and finite."
            )

        if not math.isfinite(circuity_factor) or circuity_factor < 1.0:
            raise DataValidationError(
                "circuity_factor must be finite and >= 1.0."
            )

        self.average_speed_kmh = average_speed_kmh
        self.circuity_factor = circuity_factor

    def estimate_minutes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
    ) -> float:
        distance_km = haversine_km(
            origin_lat,
            origin_lon,
            dest_lat,
            dest_lon,
        )

        return (
            distance_km
            * self.circuity_factor
            / self.average_speed_kmh
            * 60.0
        )


class RoadNetworkTravelTimeEstimator(TravelTimeEstimator):
    """Directed Dijkstra estimator with configurable hourly speed profiles."""

    def __init__(
        self,
        road_network: BengaluruRoadNetwork,
        average_speed_kmh: float = 25.0,
        road_speeds_kmh: Optional[Dict[str, float]] = None,
        hourly_speed_factors: Optional[Dict[str, float]] = None,
    ) -> None:
        if road_network.graph is None:
            raise RoadNetworkError(
                "Road network graph must be loaded before estimation."
            )

        if isinstance(average_speed_kmh, bool):
            raise DataValidationError(
                "average_speed_kmh must be numeric, not boolean."
            )

        try:
            average_speed_kmh = float(average_speed_kmh)
        except (TypeError, ValueError, OverflowError) as exc:
            raise DataValidationError(
                "average_speed_kmh must be numeric."
            ) from exc

        if not math.isfinite(average_speed_kmh) or average_speed_kmh <= 0:
            raise DataValidationError(
                "average_speed_kmh must be positive and finite."
            )

        self.road_network = road_network
        self.average_speed_kmh = average_speed_kmh
        self.road_speeds_kmh = dict(DEFAULT_ROAD_SPEEDS_KMH)
        self.hourly_speed_factors = dict(DEFAULT_HOURLY_SPEED_FACTORS)

        if road_speeds_kmh is not None:
            if not isinstance(road_speeds_kmh, dict):
                raise DataValidationError(
                    "road_speeds_kmh must be a dictionary."
                )

            for road_type, speed in road_speeds_kmh.items():
                if isinstance(speed, bool):
                    raise DataValidationError(
                        f"Fallback speed for {road_type!r} must be numeric."
                    )

                try:
                    speed = float(speed)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise DataValidationError(
                        f"Fallback speed for {road_type!r} must be numeric."
                    ) from exc

                if not math.isfinite(speed) or speed <= 0:
                    raise DataValidationError(
                        f"Fallback speed for {road_type!r} "
                        "must be positive and finite."
                    )

                self.road_speeds_kmh[road_type] = speed

        if hourly_speed_factors is not None:
            if not isinstance(hourly_speed_factors, dict):
                raise DataValidationError(
                    "hourly_speed_factors must be a dictionary."
                )

            for period, factor in hourly_speed_factors.items():
                if isinstance(factor, bool):
                    raise DataValidationError(
                        f"Traffic factor for {period!r} must be numeric."
                    )

                try:
                    factor = float(factor)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise DataValidationError(
                        f"Traffic factor for {period!r} must be numeric."
                    ) from exc

                if not math.isfinite(factor) or not 0 < factor <= 1:
                    raise DataValidationError(
                        f"Traffic factor for {period!r} "
                        "must be finite and in (0, 1]."
                    )

                self.hourly_speed_factors[period] = factor

        required_periods = set(DEFAULT_HOURLY_SPEED_FACTORS)
        missing_periods = required_periods - set(self.hourly_speed_factors)

        if missing_periods:
            raise DataValidationError(
                f"Missing traffic factors for: {sorted(missing_periods)}"
            )

    def _resolve_highway_speed(self, highway: object) -> float:
        """Resolve multiple highway classifications deterministically."""

        if isinstance(highway, str):
            road_types = [
                item.strip()
                for item in highway.split(";")
                if item.strip()
            ]
        elif isinstance(highway, (list, tuple, set)):
            road_types = sorted(
                {str(item).strip() for item in highway if str(item).strip()}
            )
        elif highway is None:
            road_types = []
        else:
            road_types = [str(highway).strip()]

        known_speeds = [
            self.road_speeds_kmh[road_type]
            for road_type in road_types
            if road_type in self.road_speeds_kmh
        ]

        if known_speeds:
            return min(known_speeds)

        return self.average_speed_kmh

    def _edge_speed_kmh(
        self,
        attributes: dict,
        time_of_day_hour: Optional[int] = None,
    ) -> float:
        """Estimate operating speed using road class and legal speed cap."""

        base_speed = self._resolve_highway_speed(
            attributes.get("highway", "")
        )

        legal_limit = parse_maxspeed_kmh(attributes.get("maxspeed"))

        if legal_limit is not None:
            base_speed = min(base_speed, legal_limit)

        if time_of_day_hour is not None:
            period = get_time_period(time_of_day_hour)
            base_speed *= self.hourly_speed_factors[period]

        if not math.isfinite(base_speed) or base_speed <= 0:
            raise RoadNetworkError(
                "Calculated road operating speed is invalid."
            )

        return base_speed

    def _edge_travel_time_minutes(
        self,
        attributes: dict,
        time_of_day_hour: Optional[int] = None,
    ) -> float:
        """Calculate travel time for one directed road edge."""

        try:
            length_m = float(attributes["length"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise RoadNetworkError(
                "Road edge has an invalid length."
            ) from exc

        if not math.isfinite(length_m) or length_m < 0:
            raise RoadNetworkError(
                "Road edge length must be finite and non-negative."
            )

        speed_kmh = self._edge_speed_kmh(
            attributes,
            time_of_day_hour,
        )

        return (length_m / 1000.0) / speed_kmh * 60.0

    def estimate_minutes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        time_of_day_hour: Optional[int] = None,
    ) -> float:
        """Estimate directed route time using hourly speed assumptions.

        One selected hourly profile applies to the entire route. This is
        not a live or continuously time-dependent traffic simulation.
        """

        if time_of_day_hour is not None:
            get_time_period(time_of_day_hour)

        graph = self.road_network.graph

        if graph is None:
            raise RoadNetworkError(
                "Road network graph is not loaded."
            )

        origin = self.road_network.nearest_node(
            origin_lat,
            origin_lon,
        )

        destination = self.road_network.nearest_node(
            dest_lat,
            dest_lon,
        )

        if origin == destination:
            return 0.0

        def weight(u, v, edge_data):
            if graph.is_multigraph():
                return min(
                    self._edge_travel_time_minutes(
                        attributes,
                        time_of_day_hour,
                    )
                    for attributes in edge_data.values()
                )

            return self._edge_travel_time_minutes(
                edge_data,
                time_of_day_hour,
            )

        try:
            return float(
                nx.shortest_path_length(
                    graph,
                    source=origin,
                    target=destination,
                    weight=weight,
                    method="dijkstra",
                )
            )

        except (nx.NetworkXNoPath, nx.NodeNotFound) as exc:
            raise RoadNetworkError(
                f"No directed road path found between snapped nodes "
                f"{origin!r} and {destination!r}."
            ) from exc
