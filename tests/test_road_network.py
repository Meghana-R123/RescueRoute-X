"""Unit tests for road-network caching, validation, snapping, and Dijkstra routing."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import networkx as nx

from src.config import BoundingBox
from src.data.road_network import BengaluruRoadNetwork
from src.exceptions import DataValidationError, RoadNetworkError
from src.geo import haversine_m
from src.routing.travel_time import (
    HaversineTravelTimeEstimator,
    RoadNetworkTravelTimeEstimator,
)


def _build_directed_test_graph() -> nx.MultiDiGraph:
    """Create a small directed MultiDiGraph with a disconnected component."""
    g = nx.MultiDiGraph(crs="EPSG:4326")
    # Component A: 1 -> 2 -> 3 (one-way detour) and direct longer 1 -> 3
    g.add_node(1, osmid=1, y=12.9700, x=77.5900)
    g.add_node(2, osmid=2, y=12.9750, x=77.5950)
    g.add_node(3, osmid=3, y=12.9800, x=77.6000)
    # Disconnected node 4 (Component B)
    g.add_node(4, osmid=4, y=12.9900, x=77.6100)

    # Shortest directed path 1 -> 2 -> 3 is 500 + 700 = 1200 m; direct 1 -> 3 is 2500 m.
    g.add_edge(1, 2, length=500.0)
    g.add_edge(2, 3, length=700.0)
    g.add_edge(1, 3, length=2500.0)
    # No path back from 3 -> 1, and no path to/from node 4.
    return g


class TestRoadNetworkValidationAndGrid(unittest.TestCase):
    """Test graph validation and synthetic grid coordinate-based edge lengths."""

    def test_synthetic_grid_edge_lengths_match_haversine(self) -> None:
        bbox = BoundingBox(north=13.00, south=12.95, east=77.65, west=77.55)
        net = BengaluruRoadNetwork.build_synthetic_grid(rows=2, cols=2, bbox=bbox)
        graph = net.graph
        self.assertIsNotNone(graph)
        assert graph is not None

        for u, v, data in graph.edges(data=True):
            expected_m = haversine_m(
                graph.nodes[u]["y"],
                graph.nodes[u]["x"],
                graph.nodes[v]["y"],
                graph.nodes[v]["x"],
            )
            self.assertAlmostEqual(float(data["length"]), expected_m, places=1)
            self.assertNotEqual(float(data["length"]), 1000.0)

    def test_validation_rejects_missing_coordinates(self) -> None:
        g = nx.MultiDiGraph()
        g.add_node(1, y=12.97)  # missing 'x'
        with self.assertRaises(RoadNetworkError):
            BengaluruRoadNetwork(g)

    def test_validation_rejects_out_of_bounds_coordinates(self) -> None:
        g = nx.MultiDiGraph()
        g.add_node(1, y=95.0, x=77.59)
        with self.assertRaises(RoadNetworkError):
            BengaluruRoadNetwork(g)

    def test_validation_rejects_missing_or_negative_edge_length(self) -> None:
        g = nx.MultiDiGraph()
        g.add_node(1, y=12.97, x=77.59)
        g.add_node(2, y=12.98, x=77.60)
        g.add_edge(1, 2, length=-10.0)
        with self.assertRaises(RoadNetworkError):
            BengaluruRoadNetwork(g)

        g2 = nx.MultiDiGraph()
        g2.add_node(1, y=12.97, x=77.59)
        g2.add_node(2, y=12.98, x=77.60)
        g2.add_edge(1, 2)  # missing length
        with self.assertRaises(RoadNetworkError):
            BengaluruRoadNetwork(g2)


class TestRoadNetworkPersistenceAndCaching(unittest.TestCase):
    """Test OSMnx-compatible GraphML save/load, bbox fetch, and cache-first loading."""

    def test_save_and_load_graphml_roundtrip(self) -> None:
        net = BengaluruRoadNetwork.build_synthetic_grid(rows=2, cols=3)
        with tempfile.TemporaryDirectory() as tmp_dir:
            graphml_path = Path(tmp_dir) / "synthetic.graphml"
            net.save_graphml(graphml_path)
            self.assertTrue(graphml_path.exists())

            reloaded = BengaluruRoadNetwork.from_graphml(graphml_path)
            self.assertEqual(reloaded.summary().node_count, 6)
            self.assertEqual(reloaded.summary().edge_count, net.summary().edge_count)
            self.assertTrue(reloaded.is_simulated)

    def test_load_or_fetch_raises_when_missing_and_fetch_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_path = Path(tmp_dir) / "missing.graphml"
            with self.assertRaises(RoadNetworkError):
                BengaluruRoadNetwork.load_or_fetch(
                    cache_path=cache_path,
                    fetch_if_missing=False,
                )

    def test_load_or_fetch_uses_osmnx_bbox_api_and_reuses_cache(self) -> None:
        bbox = BoundingBox(north=13.00, south=12.95, east=77.65, west=77.55)
        sample_graph = _build_directed_test_graph()

        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_path = Path(tmp_dir) / "bengaluru_cache.graphml"
            with patch("osmnx.graph_from_bbox", return_value=sample_graph) as mock_fetch:
                first = BengaluruRoadNetwork.load_or_fetch(
                    cache_path=cache_path,
                    bbox=bbox,
                    network_type="drive",
                    fetch_if_missing=True,
                )
                mock_fetch.assert_called_once_with(
                    bbox=(bbox.west, bbox.south, bbox.east, bbox.north),
                    network_type="drive",
                    simplify=True,
                    retain_all=True,
                )
                self.assertTrue(cache_path.exists())
                # Disconnected node 4 is preserved.
                self.assertEqual(first.summary().node_count, 4)

                # Second call must reuse local cache without calling OSMnx again.
                second = BengaluruRoadNetwork.load_or_fetch(
                    cache_path=cache_path,
                    bbox=bbox,
                    fetch_if_missing=True,
                )
                mock_fetch.assert_called_once()
                self.assertEqual(second.summary().node_count, 4)
                self.assertFalse(second.is_simulated)


class TestSnappingDijkstraAndTravelTime(unittest.TestCase):
    """Test node snapping, Dijkstra shortest-path distance, and travel-time estimation."""

    def setUp(self) -> None:
        self.net = BengaluruRoadNetwork(
            graph=_build_directed_test_graph(),
            source="synthetic_directed_test",
            is_simulated=True,
        )

    def test_nearest_node_snapping(self) -> None:
        node_id, snap_m = self.net.nearest_node(12.9701, 77.5901, return_distance_m=True)
        self.assertEqual(node_id, 1)
        self.assertGreaterEqual(snap_m, 0.0)
        self.assertLess(snap_m, 50.0)

        with self.assertRaises(DataValidationError):
            self.net.nearest_node(95.0, 77.59)

    def test_dijkstra_shortest_path_uses_edge_lengths_and_direction(self) -> None:
        # 1 -> 2 -> 3 is 500 + 700 = 1200 m (shorter than direct edge 1 -> 3 of 2500 m).
        dist_m = self.net.shortest_path_distance_m(12.9700, 77.5900, 12.9800, 77.6000)
        self.assertAlmostEqual(dist_m, 1200.0, places=3)
        self.assertEqual(
            self.net.shortest_path_nodes(12.9700, 77.5900, 12.9800, 77.6000),
            [1, 2, 3],
        )

    def test_unreachable_oneway_or_disconnected_routes_raise(self) -> None:
        # Reverse 3 -> 1 has no directed path.
        with self.assertRaises(RoadNetworkError):
            self.net.shortest_path_distance_m(12.9800, 77.6000, 12.9700, 77.5900)

        # Disconnected component 1 -> 4 has no path.
        with self.assertRaises(RoadNetworkError):
            self.net.shortest_path_distance_m(12.9700, 77.5900, 12.9900, 77.6100)

    def test_road_network_travel_time_estimator_uses_dijkstra_not_haversine(self) -> None:
        estimator = RoadNetworkTravelTimeEstimator(self.net, average_speed_kmh=30.0)
        # 1.2 km at 30 km/h == 2.4 minutes exactly.
        minutes = estimator.estimate_minutes(12.9700, 77.5900, 12.9800, 77.6000)
        self.assertAlmostEqual(minutes, 2.4, places=4)

        haversine_est = HaversineTravelTimeEstimator(average_speed_kmh=30.0)
        haversine_minutes = haversine_est.estimate_minutes(12.9700, 77.5900, 12.9800, 77.6000)
        self.assertNotAlmostEqual(minutes, haversine_minutes, places=1)

        # Unreachable route must raise RoadNetworkError rather than falling back to Haversine.
        with self.assertRaises(RoadNetworkError):
            estimator.estimate_minutes(12.9800, 77.6000, 12.9700, 77.5900)

    def test_travel_time_estimator_input_validation(self) -> None:
        with self.assertRaises(DataValidationError):
            RoadNetworkTravelTimeEstimator(self.net, average_speed_kmh=0.0)

        estimator = RoadNetworkTravelTimeEstimator(self.net, average_speed_kmh=25.0)
        with self.assertRaises(DataValidationError):
            estimator.estimate_minutes(
                12.9700,
                77.5900,
                12.9800,
                77.6000,
                time_of_day_hour=24,
            )


if __name__ == "__main__":
    unittest.main()
