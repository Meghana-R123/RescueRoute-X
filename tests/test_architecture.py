"""Unit tests covering the initial RescueRoute-X architecture and error handling."""

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from src.config import BENGALURU_BBOX, DEFAULT_CONFIG
from src.data.hospitals import HospitalRepository
from src.data.road_network import BengaluruRoadNetwork
from src.evaluation.metrics import (
    CoverageFairnessEvaluator,
    ResponseObservation,
    jain_fairness_index,
)
from src.exceptions import (
    DataValidationError,
    EvaluationError,
    HospitalDataError,
    OptimizationError,
    RoadNetworkError,
    SimulationError,
)
from src.models import AmbulanceStatus, Hospital
from src.optimization.dispatch import NearestAvailableDispatchStub
from src.optimization.redeployment import StaticCoverageRedeploymentStub
from src.routing.travel_time import (
    HaversineTravelTimeEstimator,
    RoadNetworkTravelTimeEstimator,
    haversine_km,
)
from src.simulation.emergencies import EmergencyRequestSimulator
from src.simulation.fleet import AmbulanceFleetSimulator, DEFAULT_BENGALURU_ZONES


class TestCoreModelsAndValidation(unittest.TestCase):
    """Verify domain model validation and configuration defaults."""

    def test_bengaluru_center_inside_bbox(self) -> None:
        self.assertTrue(
            BENGALURU_BBOX.contains(DEFAULT_CONFIG.center_lat, DEFAULT_CONFIG.center_lon)
        )

    def test_invalid_hospital_coordinates_raise(self) -> None:
        with self.assertRaises(DataValidationError):
            Hospital(
                hospital_id="H1",
                name="Invalid Coord",
                zone="Central",
                lat=95.0,
                lon=77.5,
            )

    def test_negative_beds_raise(self) -> None:
        with self.assertRaises(DataValidationError):
            Hospital(
                hospital_id="H2",
                name="Negative Beds",
                zone="Central",
                lat=12.97,
                lon=77.59,
                emergency_beds=-3,
            )


class TestDataModules(unittest.TestCase):
    """Verify road network and hospital data modules."""

    def test_synthetic_road_network_grid(self) -> None:
        net = BengaluruRoadNetwork.build_synthetic_grid(rows=3, cols=4)
        summary = net.summary()
        self.assertEqual(summary.node_count, 12)
        self.assertTrue(summary.is_simulated)
        self.assertEqual(summary.source, "synthetic_grid")

    def test_road_network_missing_graphml_raises(self) -> None:
        with self.assertRaises(RoadNetworkError):
            BengaluruRoadNetwork.from_graphml(Path("non_existent_bengaluru.graphml"))

    def test_road_network_invalid_grid_raises(self) -> None:
        with self.assertRaises(RoadNetworkError):
            BengaluruRoadNetwork.build_synthetic_grid(rows=1, cols=2)

    def test_synthetic_hospital_repository(self) -> None:
        repo = HospitalRepository.create_synthetic_sample()
        self.assertGreaterEqual(len(repo.hospitals), 1)
        self.assertTrue(all(h.is_simulated for h in repo.hospitals))
        df = repo.to_dataframe()
        self.assertIn("hospital_id", df.columns)

    def test_hospital_csv_missing_columns_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "bad_hospitals.csv"
            csv_path.write_text("hospital_id,name\nH1,Sample\n", encoding="utf-8")
            with self.assertRaises(HospitalDataError):
                HospitalRepository.from_csv(csv_path)


class TestSimulationModules(unittest.TestCase):
    """Verify simulated ambulance fleet and emergency request generation."""

    def test_fleet_initialization_and_status_update(self) -> None:
        sim = AmbulanceFleetSimulator(seed=42)
        fleet = sim.initialize_fleet(fleet_size=6)
        self.assertEqual(len(fleet), 6)
        self.assertTrue(all(amb.is_simulated for amb in fleet))
        self.assertEqual(len(sim.get_available_ambulances()), 6)

        sim.update_status(fleet[0].ambulance_id, AmbulanceStatus.DISPATCHED, "SIM_REQ_0001")
        self.assertEqual(len(sim.get_available_ambulances()), 5)

    def test_fleet_invalid_size_raises(self) -> None:
        sim = AmbulanceFleetSimulator()
        with self.assertRaises(SimulationError):
            sim.initialize_fleet(fleet_size=0)

    def test_emergency_request_batch_is_ordered_and_simulated(self) -> None:
        req_sim = EmergencyRequestSimulator(seed=42)
        start = datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc)
        batch = req_sim.generate_batch(count=5, start_time=start)
        self.assertEqual(len(batch), 5)
        self.assertTrue(all(req.is_simulated for req in batch))
        timestamps = [req.created_at for req in batch]
        self.assertEqual(timestamps, sorted(timestamps))


class TestRoutingOptimizationAndEvaluation(unittest.TestCase):
    """Verify baseline travel-time, dispatch, redeployment, and evaluation modules."""

    def test_haversine_travel_time_positive(self) -> None:
        dist = haversine_km(12.9716, 77.5946, 13.0358, 77.5970)
        self.assertGreater(dist, 5.0)
        estimator = HaversineTravelTimeEstimator(average_speed_kmh=25.0)
        eta = estimator.estimate_minutes(12.9716, 77.5946, 13.0358, 77.5970)
        self.assertGreater(eta, 10.0)

    def test_road_network_estimator_requires_loaded_graph(self) -> None:
        empty_net = BengaluruRoadNetwork()
        with self.assertRaises(RoadNetworkError):
            RoadNetworkTravelTimeEstimator(empty_net)

    def test_dispatch_and_redeployment_stubs(self) -> None:
        fleet_sim = AmbulanceFleetSimulator(seed=7)
        fleet = fleet_sim.initialize_fleet(fleet_size=3)
        hospitals = HospitalRepository.create_synthetic_sample().hospitals
        requests = EmergencyRequestSimulator(seed=7).generate_batch(count=1)

        estimator = HaversineTravelTimeEstimator()
        dispatcher = NearestAvailableDispatchStub(estimator)
        assignment = dispatcher.select_dispatch(requests[0], fleet, hospitals)
        self.assertTrue(assignment.is_simulated)
        self.assertIsNotNone(assignment.target_hospital_id)

        redeployer = StaticCoverageRedeploymentStub()
        plan = redeployer.compute_redeployment_plan(
            fleet=fleet,
            zone_demand_weights={z: 1.0 for z in DEFAULT_BENGALURU_ZONES},
            zone_centers=DEFAULT_BENGALURU_ZONES,
        )
        self.assertEqual(plan.moves, ())

    def test_dispatch_with_no_idle_ambulances_raises(self) -> None:
        fleet_sim = AmbulanceFleetSimulator(seed=7)
        fleet = fleet_sim.initialize_fleet(fleet_size=1)
        fleet_sim.update_status(fleet[0].ambulance_id, AmbulanceStatus.OFFLINE)
        requests = EmergencyRequestSimulator(seed=7).generate_batch(count=1)

        dispatcher = NearestAvailableDispatchStub(HaversineTravelTimeEstimator())
        with self.assertRaises(OptimizationError):
            dispatcher.select_dispatch(requests[0], fleet)

    def test_coverage_and_fairness_evaluation(self) -> None:
        self.assertAlmostEqual(jain_fairness_index([5.0, 5.0, 5.0]), 1.0)
        observations = [
            ResponseObservation(request_id="R1", zone="Central", response_minutes=6.0),
            ResponseObservation(request_id="R2", zone="East", response_minutes=10.0),
        ]
        evaluator = CoverageFairnessEvaluator(response_target_minutes=8.0)
        metrics = evaluator.evaluate(observations)
        self.assertEqual(metrics.total_requests, 2)
        self.assertEqual(metrics.covered_within_target, 1)
        self.assertAlmostEqual(metrics.coverage_rate, 0.5)

    def test_empty_evaluation_raises(self) -> None:
        evaluator = CoverageFairnessEvaluator()
        with self.assertRaises(EvaluationError):
            evaluator.evaluate([])


if __name__ == "__main__":
    unittest.main()
