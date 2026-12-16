"""Minimal working Streamlit homepage for RescueRoute-X."""

from typing import List

import pandas as pd
import streamlit as st

from src.config import DEFAULT_CONFIG, SIMULATED_DATA_NOTICE, ProjectConfig
from src.data.hospitals import HospitalRepository
from src.data.road_network import BengaluruRoadNetwork
from src.evaluation.metrics import CoverageFairnessEvaluator, ResponseObservation
from src.exceptions import RescueRouteError
from src.models import AmbulanceStatus
from src.optimization.dispatch import NearestAvailableDispatchStub
from src.optimization.redeployment import StaticCoverageRedeploymentStub
from src.routing.travel_time import HaversineTravelTimeEstimator
from src.simulation.emergencies import EmergencyRequestSimulator
from src.simulation.fleet import AmbulanceFleetSimulator, DEFAULT_BENGALURU_ZONES


def _render_architecture_status() -> None:
    """Display the current status of each architectural module."""
    modules = [
        ("Bengaluru Road Network", "src.data.road_network", "Interface + synthetic grid ready (OSMnx/GraphML supported)"),
        ("Hospital Locations", "src.data.hospitals", "CSV loader + synthetic zone anchors ready"),
        ("Ambulance Fleet Simulation", "src.simulation.fleet", "Synthetic fleet state simulator ready"),
        ("Emergency Request Simulation", "src.simulation.emergencies", "Seeded synthetic request generator ready"),
        ("Travel-Time Estimation", "src.routing.travel_time", "Baseline Haversine + graph estimator interface"),
        ("Dispatch Optimization", "src.optimization.dispatch", "Interface + baseline stub ready (OR-Tools planned)"),
        ("Dynamic Fleet Redeployment", "src.optimization.redeployment", "Interface + no-op stub ready (MIP/CP-SAT planned)"),
        ("Coverage & Fairness Evaluation", "src.evaluation.metrics", "Target coverage & Jain fairness index ready"),
    ]
    df = pd.DataFrame(modules, columns=["Component", "Module", "Initial Status"])
    st.dataframe(df, use_container_width=True, hide_index=True)


def _run_minimal_synthetic_preview(
    fleet_size: int,
    request_count: int,
    target_minutes: float,
    seed: int,
) -> None:
    """Run a small offline baseline smoke preview using strictly simulated data."""
    road_net = BengaluruRoadNetwork.build_synthetic_grid(rows=4, cols=4)
    hospital_repo = HospitalRepository.create_synthetic_sample()

    fleet_sim = AmbulanceFleetSimulator(seed=seed)
    fleet_sim.initialize_fleet(fleet_size=fleet_size)

    req_sim = EmergencyRequestSimulator(seed=seed)
    requests = req_sim.generate_batch(count=request_count)

    estimator = HaversineTravelTimeEstimator(average_speed_kmh=25.0)
    dispatcher = NearestAvailableDispatchStub(travel_time_estimator=estimator)
    redeployer = StaticCoverageRedeploymentStub()

    observations: List[ResponseObservation] = []
    assignments_rows = []

    for req in requests:
        if not fleet_sim.get_available_ambulances():
            break
        assignment = dispatcher.select_dispatch(
            request=req,
            fleet=fleet_sim.fleet,
            hospitals=hospital_repo.hospitals,
        )
        fleet_sim.update_status(
            assignment.ambulance_id,
            AmbulanceStatus.DISPATCHED,
            assigned_request_id=req.request_id,
        )
        observations.append(
            ResponseObservation(
                request_id=req.request_id,
                zone=req.zone,
                response_minutes=assignment.estimated_travel_minutes,
                is_simulated=True,
            )
        )
        assignments_rows.append(
            {
                "request_id": assignment.request_id,
                "zone": req.zone,
                "ambulance_id": assignment.ambulance_id,
                "target_hospital_id": assignment.target_hospital_id,
                "baseline_eta_min": assignment.estimated_travel_minutes,
                "simulated": assignment.is_simulated,
            }
        )

    plan = redeployer.compute_redeployment_plan(
        fleet=fleet_sim.fleet,
        zone_demand_weights={z: 1.0 for z in DEFAULT_BENGALURU_ZONES},
        zone_centers=DEFAULT_BENGALURU_ZONES,
    )

    st.caption(
        f"Road Graph Substrate: `{road_net.source}` "
        f"({road_net.summary().node_count} nodes, {road_net.summary().edge_count} edges, "
        f"simulated={road_net.is_simulated}) | Redeployment stub: `{plan.algorithm_name}`"
    )

    if observations:
        evaluator = CoverageFairnessEvaluator(response_target_minutes=target_minutes)
        metrics = evaluator.evaluate(observations)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Simulated Requests", metrics.total_requests)
        col2.metric(
            f"Coverage (<= {target_minutes:.0f} min)",
            f"{metrics.coverage_rate * 100:.1f}%",
        )
        col3.metric("Mean Baseline ETA", f"{metrics.mean_response_minutes:.2f} min")
        col4.metric("Jain Fairness Index", f"{metrics.jain_fairness_index:.3f}")

        st.dataframe(pd.DataFrame(assignments_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No simulated assignments generated.")


def render_homepage(config: ProjectConfig = DEFAULT_CONFIG) -> None:
    """Render the RescueRoute-X Streamlit homepage."""
    st.title(f"{config.project_name} — Urban Ambulance Dispatch Research")
    st.subheader(f"Target Study Region: {config.city_name}")

    st.warning(SIMULATED_DATA_NOTICE)

    with st.sidebar:
        st.header("Simulation Preview Controls")
        st.caption("Controls apply strictly to synthetic baseline previews.")
        fleet_size = st.slider("Simulated Fleet Size", min_value=5, max_value=50, value=config.default_fleet_size)
        request_count = st.slider("Simulated Requests", min_value=1, max_value=20, value=5)
        target_minutes = st.number_input(
            "Response Target (minutes)",
            min_value=2.0,
            max_value=30.0,
            value=config.response_target_minutes,
            step=1.0,
        )
        seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=config.random_seed, step=1)

    st.markdown(
        """
**RescueRoute-X** is a modular research platform for studying ambulance dispatch,
travel-time estimation, and dynamic fleet redeployment on Bengaluru road-network
graphs without relying on external proprietary routing APIs as the core optimizer.
        """.strip()
    )

    st.markdown("### Architecture & Module Status")
    _render_architecture_status()

    st.markdown("### Synthetic Baseline Smoke Preview")
    st.caption(
        "Demonstrates end-to-end wiring using synthetic zone anchors, synthetic "
        "requests, and baseline placeholder stubs (not optimization research results)."
    )
    try:
        _run_minimal_synthetic_preview(
            fleet_size=int(fleet_size),
            request_count=int(request_count),
            target_minutes=float(target_minutes),
            seed=int(seed),
        )
    except RescueRouteError as exc:
        st.error(f"Simulation preview error: {exc}")
