"""Hospital location data repository and validation."""

from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.exceptions import DataValidationError, HospitalDataError
from src.models import Hospital


REQUIRED_HOSPITAL_COLUMNS = {"hospital_id", "name", "zone", "lat", "lon"}

# Synthetic zone-level anchor coordinates inside Bengaluru for offline
# architectural prototyping only. Not a verified registry or live bed feed.
_SYNTHETIC_SAMPLE_RECORDS: List[Dict[str, object]] = [
    {
        "hospital_id": "SIM_HOSP_01",
        "name": "Central Zone Anchor (Simulated)",
        "zone": "Central",
        "lat": 12.9716,
        "lon": 77.5946,
        "emergency_beds": 20,
        "trauma_capable": True,
    },
    {
        "hospital_id": "SIM_HOSP_02",
        "name": "North Zone Anchor (Simulated)",
        "zone": "North",
        "lat": 13.0358,
        "lon": 77.5970,
        "emergency_beds": 15,
        "trauma_capable": True,
    },
    {
        "hospital_id": "SIM_HOSP_03",
        "name": "East Zone Anchor (Simulated)",
        "zone": "East",
        "lat": 12.9698,
        "lon": 77.7499,
        "emergency_beds": 18,
        "trauma_capable": True,
    },
    {
        "hospital_id": "SIM_HOSP_04",
        "name": "South Zone Anchor (Simulated)",
        "zone": "South",
        "lat": 12.9166,
        "lon": 77.6101,
        "emergency_beds": 16,
        "trauma_capable": True,
    },
    {
        "hospital_id": "SIM_HOSP_05",
        "name": "West Zone Anchor (Simulated)",
        "zone": "West",
        "lat": 12.9915,
        "lon": 77.5419,
        "emergency_beds": 14,
        "trauma_capable": False,
    },
]


class HospitalRepository:
    """Manages hospital location datasets with clear provenance tracking."""

    def __init__(self, hospitals: List[Hospital]) -> None:
        if not hospitals:
            raise HospitalDataError("HospitalRepository requires at least one hospital.")
        self._hospitals: List[Hospital] = list(hospitals)

    @property
    def hospitals(self) -> List[Hospital]:
        """Return a shallow copy of loaded hospital records."""
        return list(self._hospitals)

    @classmethod
    def from_csv(
        cls,
        csv_path: Path,
        data_source: str = "external_csv",
        is_simulated: bool = False,
    ) -> "HospitalRepository":
        """Load hospital locations from a validated CSV file."""
        path = Path(csv_path)
        if not path.exists():
            raise HospitalDataError(f"Hospital CSV file not found: {path}")

        try:
            df = pd.read_csv(path)
        except Exception as exc:
            raise HospitalDataError(f"Failed to read hospital CSV {path}: {exc}") from exc

        missing = REQUIRED_HOSPITAL_COLUMNS - set(df.columns)
        if missing:
            raise HospitalDataError(
                f"Hospital CSV missing required columns: {sorted(missing)}"
            )

        hospitals: List[Hospital] = []
        for idx, row in df.iterrows():
            try:
                hospitals.append(
                    Hospital(
                        hospital_id=str(row["hospital_id"]),
                        name=str(row["name"]),
                        zone=str(row["zone"]),
                        lat=float(row["lat"]),
                        lon=float(row["lon"]),
                        emergency_beds=int(row.get("emergency_beds", 0)),
                        trauma_capable=bool(row.get("trauma_capable", True)),
                        data_source=data_source,
                        is_simulated=is_simulated,
                    )
                )
            except (TypeError, ValueError, DataValidationError) as exc:
                raise HospitalDataError(
                    f"Invalid hospital record at row {idx}: {exc}"
                ) from exc

        return cls(hospitals)

    @classmethod
    def create_synthetic_sample(cls) -> "HospitalRepository":
        """Create a synthetic placeholder dataset for offline prototyping and tests."""
        hospitals = [
            Hospital(
                hospital_id=str(item["hospital_id"]),
                name=str(item["name"]),
                zone=str(item["zone"]),
                lat=float(item["lat"]),
                lon=float(item["lon"]),
                emergency_beds=int(item["emergency_beds"]),
                trauma_capable=bool(item["trauma_capable"]),
                data_source="synthetic_placeholder",
                is_simulated=True,
            )
            for item in _SYNTHETIC_SAMPLE_RECORDS
        ]
        return cls(hospitals)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert hospital records to a pandas DataFrame."""
        return pd.DataFrame(
            [
                {
                    "hospital_id": h.hospital_id,
                    "name": h.name,
                    "zone": h.zone,
                    "lat": h.lat,
                    "lon": h.lon,
                    "emergency_beds": h.emergency_beds,
                    "trauma_capable": h.trauma_capable,
                    "data_source": h.data_source,
                    "is_simulated": h.is_simulated,
                }
                for h in self._hospitals
            ]
        )
