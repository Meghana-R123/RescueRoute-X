# Research Workspace

This folder holds experiment scripts, reproducible simulation configurations, methodology notes, and evaluation notebooks for **RescueRoute-X**.

## Research Integrity Guidelines

1. **Data Provenance**: Clearly document whether inputs are public OpenStreetMap road extracts, public facility directories, or synthetic demand/fleet scenarios.
2. **No Fabricated Records**: Never invent real ambulance GPS trajectories or emergency incident logs.
3. **Transparent Baselines**: Benchmark proposed graph-based travel-time predictors, OR-Tools dispatch formulations, and dynamic redeployment policies against reproducible baselines without inflating or fabricating metrics.
4. **No Proprietary Core Routing**: Core travel-time estimation and dispatch optimization operate on road-network graphs (`networkx` / `osmnx`) and mathematical/ML models rather than external proprietary routing APIs.
