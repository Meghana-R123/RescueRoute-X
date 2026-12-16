
import unittest

import networkx as nx

from src.data.road_network import BengaluruRoadNetwork
from src.exceptions import DataValidationError, RoadNetworkError
from src.routing.travel_time import (
    HaversineTravelTimeEstimator,
    RoadNetworkTravelTimeEstimator,
    get_time_period,
    parse_maxspeed_kmh,
)


class TestTravelTimeAttributes(unittest.TestCase):

    def setUp(self):
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        graph.add_node(1, y=12.9700, x=77.5900)
        graph.add_node(2, y=12.9800, x=77.6000)
        graph.add_edge(1, 2, length=1000.0, highway="residential")

        self.network = BengaluruRoadNetwork(
            graph=graph,
            is_simulated=True,
        )
        self.estimator = RoadNetworkTravelTimeEstimator(self.network)

    def test_parse_maxspeed_values(self):
        self.assertEqual(parse_maxspeed_kmh("30"), 30.0)
        self.assertEqual(parse_maxspeed_kmh("30 km/h"), 30.0)
        self.assertEqual(parse_maxspeed_kmh("30 kmh"), 30.0)
        self.assertEqual(parse_maxspeed_kmh("30 kph"), 30.0)
        self.assertAlmostEqual(parse_maxspeed_kmh("50 mph"), 80.4672)

        for value in (
            "", "signals", "variable", "walk", None,
            "signals;40", "0", "-20", "nan", "inf", "1e999",
        ):
            with self.subTest(value=value):
                self.assertIsNone(parse_maxspeed_kmh(value))

    def test_road_class_fallback_speeds(self):
        primary = self.estimator._edge_speed_kmh({"highway": "primary"})
        residential = self.estimator._edge_speed_kmh(
            {"highway": "residential"}
        )
        self.assertGreater(primary, residential)

    def test_unknown_road_class_uses_average_speed(self):
        self.assertEqual(
            self.estimator._edge_speed_kmh({"highway": "unknown_road"}),
            25.0,
        )

    def test_missing_road_class_uses_average_speed(self):
        self.assertEqual(self.estimator._edge_speed_kmh({}), 25.0)

    def test_multiple_highway_values_use_conservative_speed(self):
        for highway in (
            ["primary", "residential"],
            ("primary", "residential"),
            {"primary", "residential"},
            "primary;residential",
        ):
            with self.subTest(highway=highway):
                self.assertEqual(
                    self.estimator._edge_speed_kmh({"highway": highway}),
                    22.0,
                )

    def test_maxspeed_is_a_legal_upper_limit(self):
        self.assertEqual(
            self.estimator._edge_speed_kmh({
                "highway": "residential",
                "maxspeed": "50",
            }),
            22.0,
        )

    def test_maxspeed_caps_operating_speed(self):
        self.assertEqual(
            self.estimator._edge_speed_kmh({
                "highway": "primary",
                "maxspeed": "30",
            }),
            30.0,
        )

    def test_invalid_maxspeed_uses_road_class_speed(self):
        self.assertEqual(
            self.estimator._edge_speed_kmh({
                "highway": "residential",
                "maxspeed": "signals",
            }),
            22.0,
        )

    def test_parallel_edges_use_fastest_traversal_time(self):
        self.network.graph.add_edge(
            1, 2, length=1000.0, maxspeed="60"
        )
        minutes = self.estimator.estimate_minutes(
            12.9700, 77.5900, 12.9800, 77.6000
        )
        self.assertAlmostEqual(minutes, 2.4, places=4)

    def test_haversine_estimator_returns_positive_time(self):
        estimator = HaversineTravelTimeEstimator()
        result = estimator.estimate_minutes(
            12.9700, 77.5900, 12.9800, 77.6000
        )
        self.assertGreater(result, 0)

    def test_invalid_fallback_speed_is_rejected(self):
        for speed in (-10, 0, float("inf"), float("nan"), True):
            with self.subTest(speed=speed):
                with self.assertRaises(DataValidationError):
                    RoadNetworkTravelTimeEstimator(
                        self.network,
                        road_speeds_kmh={"residential": speed},
                    )

    def test_invalid_average_speed_is_rejected(self):
        for speed in (0, -1, float("inf"), float("nan"), True):
            with self.subTest(speed=speed):
                with self.assertRaises(DataValidationError):
                    RoadNetworkTravelTimeEstimator(
                        self.network,
                        average_speed_kmh=speed,
                    )

    def test_partial_hourly_factor_override_preserves_defaults(self):
        estimator = RoadNetworkTravelTimeEstimator(
            self.network,
            hourly_speed_factors={"night": 0.9},
        )
        self.assertEqual(estimator.hourly_speed_factors["night"], 0.9)
        self.assertEqual(
            estimator.hourly_speed_factors["morning_peak"],
            0.60,
        )

    def test_invalid_hourly_factor_is_rejected(self):
        for factor in (0, -0.5, 1.1, float("inf"), float("nan"), True):
            with self.subTest(factor=factor):
                with self.assertRaises(DataValidationError):
                    RoadNetworkTravelTimeEstimator(
                        self.network,
                        hourly_speed_factors={"morning_peak": factor},
                    )

    def test_hourly_traffic_period_mapping(self):
        expected = {
            2: "night",
            7: "early_morning",
            9: "morning_peak",
            14: "midday",
            18: "evening_peak",
            22: "late_evening",
        }
        for hour, period in expected.items():
            with self.subTest(hour=hour):
                self.assertEqual(get_time_period(hour), period)

    def test_peak_hour_reduces_operating_speed(self):
        normal = self.estimator._edge_speed_kmh(
            {"highway": "residential"}, time_of_day_hour=7
        )
        peak = self.estimator._edge_speed_kmh(
            {"highway": "residential"}, time_of_day_hour=9
        )
        self.assertLess(peak, normal)

    def test_peak_hour_increases_estimated_route_time(self):
        normal = self.estimator.estimate_minutes(
            12.9700, 77.5900, 12.9800, 77.6000,
            time_of_day_hour=7,
        )
        peak = self.estimator.estimate_minutes(
            12.9700, 77.5900, 12.9800, 77.6000,
            time_of_day_hour=9,
        )
        self.assertGreater(peak, normal)

    def test_invalid_hour_is_rejected(self):
        for hour in (-1, 24, 2.5, True):
            with self.subTest(hour=hour):
                with self.assertRaises(DataValidationError):
                    self.estimator.estimate_minutes(
                        12.9700, 77.5900, 12.9800, 77.6000,
                        time_of_day_hour=hour,
                    )

    def test_negative_edge_length_is_rejected(self):
        with self.assertRaises(RoadNetworkError):
            self.estimator._edge_travel_time_minutes({
                "length": -10, "highway": "residential"
            })

    def test_infinite_edge_length_is_rejected(self):
        with self.assertRaises(RoadNetworkError):
            self.estimator._edge_travel_time_minutes({
                "length": float("inf"), "highway": "residential"
            })

    def test_missing_edge_length_is_rejected(self):
        with self.assertRaises(RoadNetworkError):
            self.estimator._edge_travel_time_minutes({
                "highway": "residential"
            })

    def test_invalid_edge_length_text_is_rejected(self):
        with self.assertRaises(RoadNetworkError):
            self.estimator._edge_travel_time_minutes({
                "length": "invalid", "highway": "residential"
            })

    def test_disconnected_route_raises_clear_error(self):
        self.network.graph.add_node(3, y=13.0000, x=77.6200)

        with self.assertRaisesRegex(
            RoadNetworkError, "No directed road path found"
        ):
            self.estimator.estimate_minutes(
                12.9700, 77.5900, 13.0000, 77.6200
            )

    def test_directed_graph_does_not_allow_reverse_route(self):
        with self.assertRaises(RoadNetworkError):
            self.estimator.estimate_minutes(
                12.9800, 77.6000, 12.9700, 77.5900
            )

    def test_same_snapped_node_returns_zero(self):
        result = self.estimator.estimate_minutes(
            12.9700, 77.5900, 12.9700, 77.5900
        )
        self.assertEqual(result, 0.0)


if __name__ == "__main__":
    unittest.main()
