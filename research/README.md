# Research Workspace

This folder holds experiment scripts, reproducible simulation configurations, methodology notes, and evaluation notebooks for **RescueRoute-X**.

## Research Integrity Guidelines

1. **Data Provenance**: Clearly document whether inputs are public OpenStreetMap road extracts, public facility directories, or synthetic demand/fleet scenarios.
2. **No Fabricated Records**: Never invent real ambulance GPS trajectories or emergency incident logs.
3. **Transparent Baselines**: Benchmark proposed graph-based travel-time predictors, OR-Tools dispatch formulations, and dynamic redeployment policies against reproducible baselines without inflating or fabricating metrics.
4. **No Proprietary Core Routing**: Core travel-time estimation and dispatch optimization operate on road-network graphs (`networkx` / `osmnx`) and mathematical/ML models rather than external proprietary routing APIs.

## Bengaluru Road Network — Initial Validation

### Data Source
OpenStreetMap (OSM), downloaded using OSMnx.

### Test Region
Central Bengaluru.

Bounding box:
- North: 12.99
- South: 12.95
- East: 77.62
- West: 77.57

### Download Results
- Nodes: 5,397
- Directed edges: 13,292
- Graph format: GraphML
- Data file: `data/raw/bengaluru_central_test.graphml`
- Data provenance: Real OpenStreetMap data, not simulated.

### Validation
- GraphML saving: Successful
- GraphML reloading: Successful
- Coordinate validation: Passed
- Edge-length validation: Passed
- Nearest-road-node snapping: Successful
- Directed Dijkstra routing: Successful

### Sample Road-Distance Test

Origin: (12.9716, 77.5946)

Destination: (12.9780, 77.6000)

Calculated road-network distance: 1.634 km.

The coordinates were snapped to their nearest road-network nodes before calculating the shortest path using NetworkX Dijkstra and edge lengths in metres.

### Limitations
- The test covers only a small central Bengaluru region.
- The complete Bengaluru road network has not yet been downloaded.
- Travel-time estimation currently uses a constant average speed.
- Snap distance from the original coordinates is not included in the reported road distance.
- This is a technical validation, not a real-world ambulance performance evaluation or research benchmark.