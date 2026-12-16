"""Unit tests for road-network caching, validation, snapping, and Dijkstra routing."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

import networkx as nx
import osmnx as ox

from src.config import BENGALURU_BBOX, BoundingBox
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

    def test_save_graphml_refuses_to_overwrite_existing_file(self) -> None:
        net = BengaluruRoadNetwork.build_synthetic_grid(rows=2, cols=2)
        with tempfile.TemporaryDirectory() as tmp_dir:
            graphml_path = Path(tmp_dir) / "existing.graphml"
            graphml_path.write_text("existing-sentinel", encoding="utf-8")
            with self.assertRaises(RoadNetworkError):
                net.save_graphml(graphml_path)
            self.assertEqual(graphml_path.read_text(encoding="utf-8"), "existing-sentinel")

    def test_from_graphml_supports_networkx_generated_graphml_fallback(self) -> None:
        nx_graph = nx.MultiDiGraph(crs="EPSG:4326", is_simulated=True, city="Bengaluru")
        nx_graph.add_node("A", y=12.9700, x=77.5900)
        nx_graph.add_node("B", y=12.9750, x=77.5950)
        # Parallel directed edges between A and B with distinct attributes.
        nx_graph.add_edge("A", "B", key=0, length=450.0, highway="primary")
        nx_graph.add_edge("A", "B", key=1, length=700.0, highway="service")

        with tempfile.TemporaryDirectory() as tmp_dir:
            graphml_path = Path(tmp_dir) / "networkx_graph.graphml"
            nx.write_graphml(nx_graph, graphml_path)

            with (
                patch("osmnx.load_graphml", wraps=ox.load_graphml) as mock_ox_load,
                patch("networkx.read_graphml", wraps=nx.read_graphml) as mock_nx_read,
            ):
                loaded = BengaluruRoadNetwork.from_graphml(graphml_path)

            self.assertGreaterEqual(mock_ox_load.call_count, 1)
            self.assertEqual(mock_nx_read.call_args.kwargs.get("force_multigraph"), True)
            self.assertTrue(loaded.is_simulated)
            self.assertEqual(loaded.source, "graphml:networkx_graph.graphml")
            assert loaded.graph is not None
            self.assertEqual(loaded.graph.graph.get("crs"), "EPSG:4326")
            self.assertEqual(loaded.graph.graph.get("city"), "Bengaluru")
            self.assertEqual(loaded.summary().node_count, 2)
            self.assertEqual(loaded.summary().edge_count, 2)
            self.assertEqual(loaded.graph.nodes["A"]["y"], 12.9700)
            self.assertEqual(loaded.graph.nodes["A"]["x"], 77.5900)
            self.assertEqual(loaded.graph.get_edge_data("A", "B")[0]["highway"], "primary")
            self.assertEqual(loaded.graph.get_edge_data("A", "B")[1]["highway"], "service")
            self.assertAlmostEqual(
                loaded.shortest_path_distance_m(12.9700, 77.5900, 12.9750, 77.5950),
                450.0,
                places=3,
            )
            # Directedness preserved: reverse B -> A has no path.
            with self.assertRaises(RoadNetworkError):
                loaded.shortest_path_distance_m(12.9750, 77.5950, 12.9700, 77.5900)

    def test_from_graphml_rejects_invalid_networkx_fallback_graphs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            # 1. Negative edge length in NetworkX GraphML
            bad_len_graph = nx.MultiDiGraph(crs="EPSG:4326")
            bad_len_graph.add_node("A", y=12.97, x=77.59)
            bad_len_graph.add_node("B", y=12.98, x=77.60)
            bad_len_graph.add_edge("A", "B", length=-25.0)
            bad_len_path = Path(tmp_dir) / "bad_len.graphml"
            nx.write_graphml(bad_len_graph, bad_len_path)
            with self.assertRaises(RoadNetworkError):
                BengaluruRoadNetwork.from_graphml(bad_len_path)

            # 2. Undirected MultiGraph in NetworkX GraphML
            undirected_graph = nx.MultiGraph(crs="EPSG:4326")
            undirected_graph.add_node("A", y=12.97, x=77.59)
            undirected_graph.add_node("B", y=12.98, x=77.60)
            undirected_graph.add_edge("A", "B", length=100.0)
            undirected_path = Path(tmp_dir) / "undirected.graphml"
            nx.write_graphml(undirected_graph, undirected_path)
            with self.assertRaises(RoadNetworkError):
                BengaluruRoadNetwork.from_graphml(undirected_path)

            # 3. Corrupted GraphML XML
            corrupt_path = Path(tmp_dir) / "corrupt.graphml"
            corrupt_path.write_text("<not-valid-graphml", encoding="utf-8")
            with self.assertRaises(RoadNetworkError):
                BengaluruRoadNetwork.from_graphml(corrupt_path)


class TestTileMergingRoadNetwork(unittest.TestCase):
    """Test reusable geographic tile downloading, merging, simplification, and errors."""

    def test_bounding_box_split_into_tiles(self) -> None:
        tiles = BENGALURU_BBOX.split_into_tiles(rows=2, cols=2)
        self.assertEqual(len(tiles), 4)
        self.assertAlmostEqual(min(t.south for t in tiles), BENGALURU_BBOX.south)
        self.assertAlmostEqual(max(t.north for t in tiles), BENGALURU_BBOX.north)
        self.assertAlmostEqual(min(t.west for t in tiles), BENGALURU_BBOX.west)
        self.assertAlmostEqual(max(t.east for t in tiles), BENGALURU_BBOX.east)

        with self.assertRaises(DataValidationError):
            BENGALURU_BBOX.split_into_tiles(rows=0, cols=2)
        with self.assertRaises(DataValidationError):
            BENGALURU_BBOX.split_into_tiles(rows=True, cols=2)  # type: ignore[arg-type]
        with self.assertRaises(DataValidationError):
            BENGALURU_BBOX.split_into_tiles(rows=2, cols=False)  # type: ignore[arg-type]
        with self.assertRaises(DataValidationError):
            BENGALURU_BBOX.split_into_tiles(rows=1.5, cols=2)  # type: ignore[arg-type]
        with self.assertRaises(DataValidationError):
            BENGALURU_BBOX.split_into_tiles(rows=2, cols=2.0)  # type: ignore[arg-type]
        with self.assertRaises(DataValidationError):
            BENGALURU_BBOX.split_into_tiles(rows=2, cols=2, overlap_deg=-0.01)
        with self.assertRaises(DataValidationError):
            BENGALURU_BBOX.split_into_tiles(rows=2, cols=2, overlap_deg=float("nan"))
        with self.assertRaises(DataValidationError):
            BENGALURU_BBOX.split_into_tiles(rows=2, cols=2, overlap_deg=float("inf"))
        with self.assertRaises(DataValidationError):
            BENGALURU_BBOX.split_into_tiles(rows=2, cols=2, overlap_deg=True)  # type: ignore[arg-type]

    def test_fetch_from_tiles_merges_duplicate_nodes_and_simplifies_once(self) -> None:
        tile1 = BoundingBox(north=12.975, south=12.968, east=77.593, west=77.588)
        tile2 = BoundingBox(north=12.978, south=12.970, east=77.598, west=77.591)

        g1 = nx.MultiDiGraph(crs="EPSG:4326")
        g1.add_node(10, osmid=10, y=12.970, x=77.590)
        g1.add_node(20, osmid=20, y=12.971, x=77.591)
        g1.add_node(30, osmid=30, y=12.972, x=77.592)
        g1.add_edge(10, 20, key=0, osmid=101, length=200.0)
        g1.add_edge(20, 30, key=0, osmid=101, length=250.0)

        # Tile 2 overlaps on nodes 20 & 30 and directed edge (20, 30, 0), plus continues to 50 and 60.
        g2 = nx.MultiDiGraph(crs="EPSG:4326")
        g2.add_node(20, osmid=20, y=12.971, x=77.591)
        g2.add_node(30, osmid=30, y=12.972, x=77.592)
        g2.add_node(40, osmid=40, y=12.973, x=77.593)
        g2.add_node(50, osmid=50, y=12.974, x=77.594)
        g2.add_node(60, osmid=60, y=12.972, x=77.595)
        g2.add_edge(20, 30, key=0, osmid=101, length=250.0)
        g2.add_edge(30, 40, key=0, osmid=102, length=300.0)
        g2.add_edge(40, 50, key=0, osmid=102, length=350.0)
        g2.add_edge(30, 60, key=0, osmid=103, length=400.0)

        with (
            patch("osmnx.graph_from_bbox", side_effect=[g1, g2]) as mock_fetch,
            patch(
                "osmnx.simplification.simplify_graph",
                wraps=ox.simplification.simplify_graph,
            ) as mock_simplify,
        ):
            merged = BengaluruRoadNetwork.fetch_from_tiles([tile1, tile2])

        self.assertEqual(
            mock_fetch.call_args_list,
            [
                call(
                    bbox=(tile1.west, tile1.south, tile1.east, tile1.north),
                    network_type="drive",
                    simplify=False,
                    retain_all=True,
                ),
                call(
                    bbox=(tile2.west, tile2.south, tile2.east, tile2.north),
                    network_type="drive",
                    simplify=False,
                    retain_all=True,
                ),
            ],
        )
        mock_simplify.assert_called_once()
        self.assertFalse(merged.is_simulated)
        self.assertTrue(merged.source.startswith("osm_tiles:2:"))

        # Interstitial nodes 20 and 40 are simplified away; endpoints {10, 30, 50, 60} remain.
        self.assertEqual(merged.summary().node_count, 4)
        self.assertEqual(merged.summary().edge_count, 3)
        self.assertAlmostEqual(
            merged.shortest_path_distance_m(12.970, 77.590, 12.974, 77.594),
            1100.0,
            places=3,
        )
        # Directionality preserved: reverse 50 -> 10 has no directed path.
        with self.assertRaises(RoadNetworkError):
            merged.shortest_path_distance_m(12.974, 77.594, 12.970, 77.590)

    def test_fetch_from_tiles_fails_clearly_on_tile_download_error(self) -> None:
        tiles = BENGALURU_BBOX.split_into_tiles(rows=1, cols=2)
        g1 = _build_directed_test_graph()

        with patch(
            "osmnx.graph_from_bbox",
            side_effect=[g1, RuntimeError("Overpass timeout")],
        ):
            with self.assertRaises(RoadNetworkError) as ctx:
                BengaluruRoadNetwork.fetch_from_tiles(tiles)

        self.assertIn("tile 2/2", str(ctx.exception))

    def test_fetch_from_tiles_validates_inputs_and_merged_graph(self) -> None:
        with self.assertRaises(RoadNetworkError):
            BengaluruRoadNetwork.fetch_from_tiles([])

        bad_tile = BoundingBox(north=12.90, south=13.00, east=77.60, west=77.50)
        with patch("osmnx.graph_from_bbox") as mock_fetch:
            with self.assertRaises(RoadNetworkError):
                BengaluruRoadNetwork.fetch_from_tiles([bad_tile])
            mock_fetch.assert_not_called()

        # Invalid edge length in downloaded tile must be rejected by validate_graph.
        tile = BoundingBox(north=12.98, south=12.96, east=77.60, west=77.58)
        invalid_graph = nx.MultiDiGraph(crs="EPSG:4326")
        invalid_graph.add_node(1, osmid=1, y=12.97, x=77.59)
        invalid_graph.add_node(2, osmid=2, y=12.98, x=77.60)
        invalid_graph.add_edge(1, 2, key=0, length=-5.0)

        with patch("osmnx.graph_from_bbox", return_value=invalid_graph):
            with self.assertRaises(RoadNetworkError):
                BengaluruRoadNetwork.fetch_from_tiles([tile], simplify_merged=False)

    def test_fetch_from_tiles_validates_each_tile_before_merge_with_tile_number(self) -> None:
        tiles = BENGALURU_BBOX.split_into_tiles(rows=1, cols=2)
        g1 = _build_directed_test_graph()
        g2_bad = nx.MultiDiGraph(crs="EPSG:4326")
        g2_bad.add_node(1, osmid=1, y=12.97, x=77.59)
        g2_bad.add_node(2, osmid=2, y=12.98, x=77.60)
        g2_bad.add_edge(1, 2, key=0, length=-1.0)

        with (
            patch("osmnx.graph_from_bbox", side_effect=[g1, g2_bad]),
            patch("networkx.compose") as mock_compose,
        ):
            with self.assertRaises(RoadNetworkError) as ctx:
                BengaluruRoadNetwork.fetch_from_tiles(tiles, simplify_merged=False)
            mock_compose.assert_not_called()

        self.assertIn("tile 2/2", str(ctx.exception))

    def test_fetch_from_tiles_enforces_crs_and_non_simulated_metadata(self) -> None:
        tiles = BENGALURU_BBOX.split_into_tiles(rows=1, cols=2)
        g1 = _build_directed_test_graph()
        g1.graph["crs"] = "epsg:4326"
        g1.graph["is_simulated"] = True

        g2 = _build_directed_test_graph()
        g2.graph.pop("crs", None)
        g2.graph["is_simulated"] = True

        with patch("osmnx.graph_from_bbox", side_effect=[g1, g2]):
            merged = BengaluruRoadNetwork.fetch_from_tiles(tiles, simplify_merged=False)

        assert merged.graph is not None
        self.assertEqual(merged.graph.graph["crs"], "EPSG:4326")
        self.assertFalse(merged.is_simulated)
        self.assertFalse(merged.graph.graph["is_simulated"])

        g_projected = _build_directed_test_graph()
        g_projected.graph["crs"] = "EPSG:32643"
        with patch("osmnx.graph_from_bbox", return_value=g_projected):
            with self.assertRaises(RoadNetworkError):
                BengaluruRoadNetwork.fetch_from_tiles([tiles[0]], simplify_merged=False)

    def test_fetch_from_tiles_wraps_final_validation_error_in_road_network_error(self) -> None:
        tile = BENGALURU_BBOX.split_into_tiles(rows=1, cols=1)[0]
        g1 = _build_directed_test_graph()

        with (
            patch("osmnx.graph_from_bbox", return_value=g1),
            patch.object(
                BengaluruRoadNetwork,
                "validate_graph",
                side_effect=[None, RuntimeError("unexpected validation error")],
            ),
        ):
            with self.assertRaises(RoadNetworkError):
                BengaluruRoadNetwork.fetch_from_tiles([tile], simplify_merged=False)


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
