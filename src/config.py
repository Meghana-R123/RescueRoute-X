"""Central configuration for RescueRoute-X."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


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
