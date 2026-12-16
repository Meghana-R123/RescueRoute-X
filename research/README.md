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
- The initial OSMnx validation covers only a small central Bengaluru region.
- A complete, citywide Bengaluru road-network deployment has not yet been validated.
- Road-class operating speeds are provisional assumptions, not measured ambulance speeds.
- Hourly congestion factors are simulation assumptions, not calibrated using observed Bengaluru traffic data.
- The current hourly model applies one selected time-period factor to the entire route; it is not continuously time-dependent.
- No live traffic feed is currently integrated.
- OSM maximum-speed tags represent legal limits, not observed driving speeds.
- Snap distance from original coordinates is not included in reported road distances.
- This is a technical validation, not a real-world ambulance performance evaluation or research benchmark.