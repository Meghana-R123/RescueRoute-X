"""Central configuration for RescueRoute-X."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import List, Tuple

from src.exceptions import DataValidationError


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SIMULATED_DATA_NOTICE = (
    "Research Prototype Notice: RescueRoute-X uses synthetic or public reference "
    "data for research and simulation purposes only. It is NOT connected to real "
    "emergency services (such as 108/112), live ambulance GPS feeds, or hospital "
    "dispatch systems."
)


@dataclass(frozen=True)
class BoundingBox:
    """Geographic bounding box in WGS84 decimal degrees."""

    north: float
    south: float
    east: float
    west: float

    def contains(self, lat: float, lon: float) -> bool:
        """Return True if the coordinate falls inside the bounding box."""
        return self.south <= lat <= self.north and self.west <= lon <= self.east

    def split_into_tiles(
        self,
        rows: int = 2,
        cols: int = 2,
        overlap_deg: float = 0.0,
    ) -> List["BoundingBox"]:
        """Split this bounding box into a grid of rows x cols sub-tiles."""
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
            raise DataValidationError("rows must be a positive integer >= 1.")
        if isinstance(cols, bool) or not isinstance(cols, int) or cols < 1:
            raise DataValidationError("cols must be a positive integer >= 1.")
        if (
            isinstance(overlap_deg, bool)
            or not isinstance(overlap_deg, (int, float))
            or not math.isfinite(float(overlap_deg))
            or float(overlap_deg) < 0.0
        ):
            raise DataValidationError(
                "overlap_deg must be a finite non-negative number."
            )
        if self.south >= self.north or self.west >= self.east:
            raise DataValidationError(f"Invalid bounding box bounds: {self}")

        lat_step = (self.north - self.south) / rows
        lon_step = (self.east - self.west) / cols
        tiles: List[BoundingBox] = []

        for r in range(rows):
            south = max(self.south, self.south + r * lat_step - overlap_deg)
            north_base = self.north if r == rows - 1 else self.south + (r + 1) * lat_step
            north = min(self.north, north_base + overlap_deg)
            for c in range(cols):
                west = max(self.west, self.west + c * lon_step - overlap_deg)
                east_base = self.east if c == cols - 1 else self.west + (c + 1) * lon_step
                east = min(self.east, east_base + overlap_deg)
                tiles.append(BoundingBox(north=north, south=south, east=east, west=west))

        return tiles


# Approximate metropolitan bounding box for Bengaluru, Karnataka, India.
BENGALURU_BBOX = BoundingBox(
    north=13.18,
    south=12.78,
    east=77.78,
    west=77.42,
)

BENGALURU_CENTER: Tuple[float, float] = (12.9716, 77.5946)


@dataclass(frozen=True)
class ProjectConfig:
    """Application and experiment configuration."""

    project_name: str = "RescueRoute-X"
    city_name: str = "Bengaluru, Karnataka, India"
    center_lat: float = BENGALURU_CENTER[0]
    center_lon: float = BENGALURU_CENTER[1]
    bbox: BoundingBox = BENGALURU_BBOX
    default_fleet_size: int = 20
    response_target_minutes: float = 8.0
    random_seed: int = 42
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    simulated_data_dir: Path = PROJECT_ROOT / "data" / "simulated"
    default_road_network_path: Path = PROJECT_ROOT / "data" / "raw" / "bengaluru_drive.graphml"
    research_dir: Path = PROJECT_ROOT / "research"


DEFAULT_CONFIG = ProjectConfig()
