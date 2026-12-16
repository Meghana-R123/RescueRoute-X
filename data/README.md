# Data Directory Conventions

RescueRoute-X strictly separates verified public reference datasets from synthetic simulation data:

- `raw/`: Unmodified public input datasets (e.g., cached OpenStreetMap GraphML extracts for Bengaluru, verified public hospital directories).
- `processed/`: Cleaned, schema-validated road-graph or spatial index artifacts generated from `raw/`.
- `simulated/`: Synthetic fleets, synthetic emergency request batches, and simulation experiment outputs.

## Important Policy

- Do **not** store fabricated GPS traces or synthetic call logs in `raw/` or present them as real emergency records.
- Every synthetic dataset or simulation output should carry `is_simulated=True` or equivalent explicit provenance metadata.
