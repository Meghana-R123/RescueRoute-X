# RescueRoute-X

**RescueRoute-X** is a modular, research-oriented software platform for studying **intelligent ambulance dispatch, travel-time estimation, and dynamic fleet redeployment** in **Bengaluru, Karnataka, India**.

> **Research & Simulation Notice:** RescueRoute-X is an academic/research prototype built for simulation and algorithmic evaluation. It is **not** connected to live emergency services (such as 108/112), real ambulance GPS feeds, or live hospital dispatch systems. All simulated entities carry explicit `is_simulated=True` provenance flags, and no real emergency incident records or GPS traces are fabricated.

---

## Project Objectives

1. Model urban emergency response across Bengaluru using open road-network graphs (`OSMnx` / `NetworkX`) rather than proprietary routing APIs as the core optimizer.
2. Separate **public reference datasets** (road networks, verified facility directories) from **synthetic simulation data** (simulated fleets, synthetic incident demand).
3. Provide clean, extensible Python interfaces for:
   - Road-graph travel-time estimation (baseline and future congestion-aware ML models)
   - Ambulance dispatch optimization (baseline and future `OR-Tools` / stochastic formulations)
   - Dynamic fleet redeployment across city zones
   - Coverage and inter-zone spatial fairness evaluation

---

## Repository Architecture

```text
RescueRoute-X/
├── app.py                          # Streamlit application entry point
├── requirements.txt                # Python dependencies
├── README.md
├── dashboard/
│   ├── __init__.py
│   └── home.py                     # Minimal working Streamlit homepage
├── src/
│   ├── __init__.py
│   ├── config.py                   # Bengaluru study area config & simulation notices
│   ├── exceptions.py               # Domain-specific exception hierarchy
│   ├── models.py                   # Typed dataclasses & coordinate/field validation
│   ├── data/
│   │   ├── road_network.py         # BengaluruRoadNetwork (GraphML, OSMnx, synthetic grid)
│   │   └── hospitals.py            # HospitalRepository (CSV loader & synthetic anchors)
│   ├── simulation/
│   │   ├── fleet.py                # AmbulanceFleetSimulator (synthetic fleet state)
│   │   └── emergencies.py          # EmergencyRequestSimulator (seeded synthetic requests)
│   ├── routing/
│   │   └── travel_time.py          # TravelTimeEstimator interfaces & baseline stub
│   ├── optimization/
│   │   ├── dispatch.py             # DispatchOptimizer interface & nearest-idle stub
│   │   └── redeployment.py         # FleetRedeploymentOptimizer interface & no-op stub
│   └── evaluation/
│       └── metrics.py              # Coverage rate & Jain spatial fairness index
├── data/
│   ├── README.md                   # Raw vs. processed vs. simulated data policy
│   ├── raw/
│   ├── processed/
│   └── simulated/
├── research/
│   └── README.md                   # Research integrity & experiment guidelines
└── tests/
    ├── __init__.py
    └── test_architecture.py        # Unit tests for models, validation, and stubs
```

---

## Current Scope (Initial Architecture)

This initial milestone establishes the modular package structure, domain validation, error handling, unit tests, and a minimal working Streamlit homepage (`app.py`) with a synthetic baseline smoke preview. Full road-graph shortest-path ML travel-time models, `OR-Tools` multi-objective dispatch solvers, and dynamic fleet redeployment algorithms will be implemented incrementally in subsequent phases.

---

## Getting Started

### 1. Activate the existing virtual environment (Windows PowerShell)

```powershell
.\venv\Scripts\Activate.ps1
```

*(If you are using `cmd.exe`, run `venv\Scripts\activate.bat`.)*

### 2. Run the Streamlit application

```powershell
streamlit run app.py
```

### 3. Run the unit tests

```powershell
python -m unittest discover -s tests -v
```

---

## Design Principles & Constraints

- **Explicit Data Provenance:** Simulated data (`is_simulated=True`) is strictly separated from public/external reference data (`data/raw/`, `data/processed/`).
- **Graph-Based Core Routing:** Routing and optimization operate on `NetworkX` / `OSMnx` graphs and mathematical optimization (`OR-Tools`), not Google Maps routing.
- **No Unverified Claims:** No fabricated research benchmarks, synthetic results presented as real outcomes, or claims of live emergency integration.
