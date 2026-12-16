"""Bengaluru road network representation and loader interfaces.

Uses NetworkX / OSMnx rather than external proprietary routing APIs as the core
graph substrate for travel-time modeling and optimization.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import networkx as nx

from src.config import BENGALURU_BBOX, BoundingBox
from src.exceptions import RoadNetworkError


@dataclass(frozen=True)
class RoadNetworkSummary:
    """Metadata summary of a loaded road network graph."""

    node_count: int
    edge_count: int
    source: str
    is_simulated: bool


class BengaluruRoadNetwork:
    """Container and loader for Bengaluru drivable road network graphs."""

    def __init__(
        self,
        graph: Optional[nx.MultiDiGraph] = None,
        source: str = "uninitialized",
        is_simulated: bool = True,
    ) -> None:
        self.graph: Optional[nx.MultiDiGraph] = graph
        self.source: str = source
        self.is_simulated: bool = is_simulated

    @classmethod
    def from_graphml(cls, path: Path) -> "BengaluruRoadNetwork":
        """Load a cached GraphML road network from disk."""
        file_path = Path(path)
        if not file_path.exists():
            raise RoadNetworkError(f"Road network GraphML file not found: {file_path}")
        try:
            graph = nx.read_graphml(file_path)
            if not isinstance(graph, nx.MultiDiGraph):
                graph = nx.MultiDiGraph(graph)
        except Exception as exc:
            raise RoadNetworkError(
                f"Failed to load GraphML road network from {file_path}: {exc}"
            ) from exc

        return cls(
            graph=graph,
            source=f"graphml:{file_path.name}",
            is_simulated=False,
        )

    @classmethod
    def fetch_from_osm(
        cls,
        place_name: str = "Bengaluru, Karnataka, India",
        network_type: str = "drive",
    ) -> "BengaluruRoadNetwork":
        """Fetch public OpenStreetMap road geometry via OSMnx when explicitly requested."""
        try:
            import osmnx as ox
        except ImportError as exc:
            raise RoadNetworkError("osmnx is required to fetch OpenStreetMap data.") from exc

        try:
            graph = ox.graph_from_place(place_name, network_type=network_type)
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
    def build_synthetic_grid(
        cls,
        rows: int = 4,
        cols: int = 4,
        bbox: BoundingBox = BENGALURU_BBOX,
    ) -> "BengaluruRoadNetwork":
        """Build a lightweight synthetic grid graph for offline testing and prototyping.

        This graph is strictly synthetic and does not represent real Bengaluru
        road geometry.
        """
        if rows < 2 or cols < 2:
            raise RoadNetworkError("Synthetic grid requires at least 2 rows and 2 cols.")

        graph = nx.MultiDiGraph()
        lat_step = (bbox.north - bbox.south) / (rows - 1)
        lon_step = (bbox.east - bbox.west) / (cols - 1)

        for r in range(rows):
            for c in range(cols):
                node_id = f"grid_{r}_{c}"
                lat = bbox.south + r * lat_step
                lon = bbox.west + c * lon_step
                graph.add_node(node_id, y=lat, x=lon)

        for r in range(rows):
            for c in range(cols):
                src_id = f"grid_{r}_{c}"
                for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        dst_id = f"grid_{nr}_{nc}"
                        graph.add_edge(src_id, dst_id, length=1000.0, is_simulated=True)

        return cls(
            graph=graph,
            source="synthetic_grid",
            is_simulated=True,
        )

    def summary(self) -> RoadNetworkSummary:
        """Return node/edge statistics and data provenance."""
        if self.graph is None:
            raise RoadNetworkError("Road network graph has not been loaded.")
        return RoadNetworkSummary(
            node_count=self.graph.number_of_nodes(),
            edge_count=self.graph.number_of_edges(),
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
