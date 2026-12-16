"""Bengaluru road network representation, caching, and shortest-path routing.

Uses NetworkX / OSMnx rather than external proprietary routing APIs as the core
graph substrate for travel-time modeling and optimization.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Hashable, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
from sklearn.neighbors import BallTree

from src.config import BENGALURU_BBOX, DEFAULT_CONFIG, BoundingBox
from src.exceptions import RoadNetworkError
from src.geo import EARTH_RADIUS_M, haversine_m
from src.models import validate_coordinates


def _is_valid_number(value: Any) -> bool:
    """Return True if value is a finite real number (excluding bool)."""
    if isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric)


def _parse_bool_flag(value: Any, default: bool = False) -> bool:
    """Parse boolean or string-encoded boolean metadata safely."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    return default


@dataclass(frozen=True)
class RoadNetworkSummary:
    """Metadata summary of a loaded road network graph."""

    node_count: int
    edge_count: int
    source: str
    is_simulated: bool


class BengaluruRoadNetwork:
    """Container, loader, and router for Bengaluru drivable road network graphs."""

    def __init__(
        self,
        graph: Optional[nx.MultiDiGraph] = None,
        source: str = "uninitialized",
        is_simulated: bool = True,
    ) -> None:
        if graph is not None:
            self.validate_graph(graph)
        self.graph: Optional[nx.MultiDiGraph] = graph
        self.source: str = source
        self.is_simulated: bool = is_simulated
        self._node_ids: Optional[List[Hashable]] = None
        self._ball_tree: Optional[BallTree] = None

    @staticmethod
    def validate_graph(graph: nx.MultiDiGraph) -> None:
        """Validate graph type, node WGS84 coordinates, and non-negative edge lengths."""
        if not isinstance(graph, nx.MultiDiGraph):
            raise RoadNetworkError(
                f"Expected a networkx.MultiDiGraph, got {type(graph).__name__}."
            )
        if graph.number_of_nodes() == 0:
            raise RoadNetworkError("Road network graph cannot have zero nodes.")

        for node_id, data in graph.nodes(data=True):
            if "y" not in data or "x" not in data:
                raise RoadNetworkError(
                    f"Node {node_id!r} is missing required 'y' (lat) or 'x' (lon) attribute."
                )
            lat_val = data["y"]
            lon_val = data["x"]
            if not _is_valid_number(lat_val) or not _is_valid_number(lon_val):
                raise RoadNetworkError(
                    f"Node {node_id!r} has non-numeric or non-finite coordinates: "
                    f"y={lat_val!r}, x={lon_val!r}."
                )
            lat = float(lat_val)
            lon = float(lon_val)
            if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
                raise RoadNetworkError(
                    f"Node {node_id!r} coordinates out of WGS84 bounds: ({lat}, {lon})."
                )

        for u, v, key, data in graph.edges(keys=True, data=True):
            if "length" not in data:
                raise RoadNetworkError(
                    f"Edge ({u!r}, {v!r}, {key!r}) is missing required 'length' attribute."
                )
            length_val = data["length"]
            if not _is_valid_number(length_val):
                raise RoadNetworkError(
                    f"Edge ({u!r}, {v!r}, {key!r}) has invalid 'length': {length_val!r}."
                )
            if float(length_val) < 0.0:
                raise RoadNetworkError(
                    f"Edge ({u!r}, {v!r}, {key!r}) has negative 'length': {length_val!r}."
                )

    def _ensure_graph_loaded(self) -> nx.MultiDiGraph:
        """Return the loaded graph or raise RoadNetworkError."""
        if self.graph is None:
            raise RoadNetworkError("Road network graph has not been loaded.")
        return self.graph

    def _ensure_spatial_index(self) -> Tuple[List[Hashable], BallTree]:
        """Build or return cached BallTree index for fast haversine node snapping."""
        graph = self._ensure_graph_loaded()
        if self._ball_tree is None or self._node_ids is None:
            node_ids: List[Hashable] = []
            coords_deg: List[Tuple[float, float]] = []
            for node_id, data in graph.nodes(data=True):
                node_ids.append(node_id)
                coords_deg.append((float(data["y"]), float(data["x"])))
            coords_rad = np.deg2rad(np.asarray(coords_deg, dtype=float))
            self._node_ids = node_ids
            self._ball_tree = BallTree(coords_rad, metric="haversine")
        return self._node_ids, self._ball_tree

    def save_graphml(self, path: Union[str, Path]) -> Path:
        """Persist the road network in OSMnx-compatible GraphML format."""
        graph = self._ensure_graph_loaded()
        try:
            import osmnx as ox
        except ImportError as exc:
            raise RoadNetworkError("osmnx is required to save GraphML road networks.") from exc

        file_path = Path(path)
        try:
            graph_to_save = graph.copy()
            graph_to_save.graph["is_simulated"] = self.is_simulated
            ox.save_graphml(graph_to_save, filepath=file_path)
        except Exception as exc:
            raise RoadNetworkError(
                f"Failed to save GraphML road network to {file_path}: {exc}"
            ) from exc
        return file_path

    @classmethod
    def from_graphml(cls, path: Union[str, Path]) -> "BengaluruRoadNetwork":
        """Load a cached OSMnx-compatible GraphML road network from disk."""
        file_path = Path(path)
        if not file_path.exists():
            raise RoadNetworkError(f"Road network GraphML file not found: {file_path}")

        try:
            import osmnx as ox
        except ImportError as exc:
            raise RoadNetworkError("osmnx is required to load GraphML road networks.") from exc

        graph_dtypes = {"is_simulated": _parse_bool_flag}
        try:
            graph = ox.load_graphml(filepath=file_path, graph_dtypes=graph_dtypes)
        except ValueError:
            try:
                graph = ox.load_graphml(
                    filepath=file_path,
                    node_dtypes={"osmid": str},
                    graph_dtypes=graph_dtypes,
                )
            except Exception as exc:
                raise RoadNetworkError(
                    f"Failed to load GraphML road network from {file_path}: {exc}"
                ) from exc
        except Exception as exc:
            raise RoadNetworkError(
                f"Failed to load GraphML road network from {file_path}: {exc}"
            ) from exc

        is_simulated = _parse_bool_flag(graph.graph.get("is_simulated"), default=False)
        return cls(
            graph=graph,
            source=f"graphml:{file_path.name}",
            is_simulated=is_simulated,
        )

    @classmethod
    def fetch_from_bbox(
        cls,
        bbox: BoundingBox = BENGALURU_BBOX,
        network_type: str = "drive",
        simplify: bool = True,
        retain_all: bool = True,
    ) -> "BengaluruRoadNetwork":
        """Download public OpenStreetMap road geometry for a bounding box via OSMnx 2.x.

        Defaults to retain_all=True so the original directed road graph is preserved
        without discarding disconnected components automatically.
        """
        if bbox.south >= bbox.north or bbox.west >= bbox.east:
            raise RoadNetworkError(f"Invalid bounding box bounds: {bbox}")

        try:
            import osmnx as ox
        except ImportError as exc:
            raise RoadNetworkError("osmnx is required to fetch OpenStreetMap data.") from exc

        try:
            # OSMnx 2.x expects bbox as (left, bottom, right, top) == (west, south, east, north).
            graph = ox.graph_from_bbox(
                bbox=(bbox.west, bbox.south, bbox.east, bbox.north),
                network_type=network_type,
                simplify=simplify,
                retain_all=retain_all,
            )
        except Exception as exc:
            raise RoadNetworkError(
                f"Failed to fetch OSM road network for bbox {bbox}: {exc}"
            ) from exc

        return cls(
            graph=graph,
            source=f"osm_bbox:{bbox.west},{bbox.south},{bbox.east},{bbox.north}",
            is_simulated=False,
        )

    @classmethod
    def fetch_from_osm(
        cls,
        place_name: str = "Bengaluru, Karnataka, India",
        network_type: str = "drive",
        simplify: bool = True,
        retain_all: bool = True,
    ) -> "BengaluruRoadNetwork":
        """Download public OpenStreetMap road geometry by place name via OSMnx 2.x."""
        try:
            import osmnx as ox
        except ImportError as exc:
            raise RoadNetworkError("osmnx is required to fetch OpenStreetMap data.") from exc

        try:
            graph = ox.graph_from_place(
                place_name,
                network_type=network_type,
                simplify=simplify,
                retain_all=retain_all,
            )
        except Exception as exc:
            raise RoadNetworkError(
                f"Failed to fetch OSM road network for '{place_name}': {exc}"
            ) from exc

        return cls(
            graph=graph,
            source=f"osm:{place_name}",
            is_simulated=False,
        )

    @classmethod
    def load_or_fetch(
        cls,
        cache_path: Union[str, Path] = DEFAULT_CONFIG.default_road_network_path,
        bbox: BoundingBox = BENGALURU_BBOX,
        network_type: str = "drive",
        simplify: bool = True,
        retain_all: bool = True,
        fetch_if_missing: bool = False,
    ) -> "BengaluruRoadNetwork":
        """Load the cached GraphML road network first; optionally fetch & cache if absent."""
        file_path = Path(cache_path)
        if file_path.exists():
            return cls.from_graphml(file_path)

        if not fetch_if_missing:
            raise RoadNetworkError(
                f"Cached road network not found at {file_path}. "
                "Download it explicitly via download_bengaluru_road_network() or "
                "pass fetch_if_missing=True."
            )

        network = cls.fetch_from_bbox(
            bbox=bbox,
            network_type=network_type,
            simplify=simplify,
            retain_all=retain_all,
        )
        network.save_graphml(file_path)
        return network

    @classmethod
    def build_synthetic_grid(
        cls,
        rows: int = 4,
        cols: int = 4,
        bbox: BoundingBox = BENGALURU_BBOX,
    ) -> "BengaluruRoadNetwork":
        """Build a synthetic directed grid graph with coordinate-accurate edge lengths.

        This graph is strictly synthetic and does not represent real Bengaluru
        road geometry.
        """
        if rows < 2 or cols < 2:
            raise RoadNetworkError("Synthetic grid requires at least 2 rows and 2 cols.")
        if bbox.south >= bbox.north or bbox.west >= bbox.east:
            raise RoadNetworkError(f"Invalid bounding box bounds: {bbox}")

        graph = nx.MultiDiGraph(crs="EPSG:4326", is_simulated=True)
        lat_step = (bbox.north - bbox.south) / (rows - 1)
        lon_step = (bbox.east - bbox.west) / (cols - 1)

        coords: Dict[int, Tuple[float, float]] = {}
        for r in range(rows):
            for c in range(cols):
                node_id = r * cols + c
                lat = bbox.south + r * lat_step
                lon = bbox.west + c * lon_step
                coords[node_id] = (lat, lon)
                graph.add_node(node_id, osmid=node_id, y=lat, x=lon)

        for r in range(rows):
            for c in range(cols):
                src_id = r * cols + c
                src_lat, src_lon = coords[src_id]
                for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        dst_id = nr * cols + nc
                        dst_lat, dst_lon = coords[dst_id]
                        length_m = round(haversine_m(src_lat, src_lon, dst_lat, dst_lon), 3)
                        graph.add_edge(src_id, dst_id, length=length_m, is_simulated=True)

        return cls(
            graph=graph,
            source="synthetic_grid",
            is_simulated=True,
        )

    def nearest_node(
        self,
        lat: float,
        lon: float,
        return_distance_m: bool = False,
    ) -> Union[Hashable, Tuple[Hashable, float]]:
        """Snap a WGS84 coordinate (lat, lon) to the nearest road network node."""
        validate_coordinates(lat, lon)
        node_ids, tree = self._ensure_spatial_index()
        query_rad = np.deg2rad(np.asarray([[lat, lon]], dtype=float))
        distances_rad, indices = tree.query(query_rad, k=1)
        nearest_id = node_ids[int(indices[0, 0])]
        if return_distance_m:
            snap_distance_m = float(distances_rad[0, 0] * EARTH_RADIUS_M)
            return nearest_id, snap_distance_m
        return nearest_id

    def shortest_path_nodes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
    ) -> List[Hashable]:
        """Return the shortest directed path of node IDs using Dijkstra on edge 'length'."""
        graph = self._ensure_graph_loaded()
        orig_node = self.nearest_node(origin_lat, origin_lon)
        dest_node = self.nearest_node(dest_lat, dest_lon)

        if orig_node == dest_node:
            return [orig_node]

        try:
            return nx.shortest_path(
                graph,
                source=orig_node,
                target=dest_node,
                weight="length",
                method="dijkstra",
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound) as exc:
            raise RoadNetworkError(
                f"No directed road path found between snapped nodes "
                f"{orig_node!r} and {dest_node!r}."
            ) from exc

    def shortest_path_distance_m(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
    ) -> float:
        """Compute shortest-path directed road distance in meters using Dijkstra."""
        graph = self._ensure_graph_loaded()
        orig_node = self.nearest_node(origin_lat, origin_lon)
        dest_node = self.nearest_node(dest_lat, dest_lon)

        if orig_node == dest_node:
            return 0.0

        try:
            length_m = nx.shortest_path_length(
                graph,
                source=orig_node,
                target=dest_node,
                weight="length",
                method="dijkstra",
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound) as exc:
            raise RoadNetworkError(
                f"No directed road path found between snapped nodes "
                f"{orig_node!r} and {dest_node!r}."
            ) from exc

        return float(length_m)

    def shortest_path_distance_km(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
    ) -> float:
        """Compute shortest-path directed road distance in kilometers using Dijkstra."""
        return self.shortest_path_distance_m(origin_lat, origin_lon, dest_lat, dest_lon) / 1000.0

    def summary(self) -> RoadNetworkSummary:
        """Return node/edge statistics and data provenance."""
        graph = self._ensure_graph_loaded()
        return RoadNetworkSummary(
            node_count=graph.number_of_nodes(),
            edge_count=graph.number_of_edges(),
            source=self.source,
            is_simulated=self.is_simulated,
        )

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Serialize summary metadata for UI display or logging."""
        meta = self.summary()
        return {
            "node_count": meta.node_count,
            "edge_count": meta.edge_count,
            "source": meta.source,
            "is_simulated": meta.is_simulated,
        }


def download_bengaluru_road_network(
    cache_path: Union[str, Path] = DEFAULT_CONFIG.default_road_network_path,
    bbox: BoundingBox = BENGALURU_BBOX,
    network_type: str = "drive",
    force: bool = False,
) -> BengaluruRoadNetwork:
    """Explicitly download and cache the Bengaluru drivable road network."""
    file_path = Path(cache_path)
    if file_path.exists() and not force:
        return BengaluruRoadNetwork.from_graphml(file_path)

    network = BengaluruRoadNetwork.fetch_from_bbox(
        bbox=bbox,
        network_type=network_type,
        simplify=True,
        retain_all=True,
    )
    network.save_graphml(file_path)
    return network


if __name__ == "__main__":
    loaded = download_bengaluru_road_network()
    print(f"Road network ready at {DEFAULT_CONFIG.default_road_network_path}: {loaded.summary()}")
