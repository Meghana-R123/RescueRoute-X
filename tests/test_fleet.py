
import math
import unittest

from src.config import BENGALURU_BBOX
from src.exceptions import SimulationError
from src.models import AmbulanceStatus
from src.simulation.fleet import AmbulanceFleetSimulator


class TestAmbulanceFleetSimulator(unittest.TestCase):

    def test_reproducible_fleet_generation(self):
        first = AmbulanceFleetSimulator(seed=42).initialize_fleet(10)
        second = AmbulanceFleetSimulator(seed=42).initialize_fleet(10)

        self.assertEqual(
            [(a.lat, a.lon, a.base_zone) for a in first],
            [(a.lat, a.lon, a.base_zone) for a in second],
        )

    def test_fleet_size_validation(self):
        for value in (0, -1, 1.5, True, False):
            with self.subTest(value=value):
                with self.assertRaises(SimulationError):
                    AmbulanceFleetSimulator().initialize_fleet(value)

    def test_jitter_validation(self):
        for value in (-0.1, math.nan, math.inf, -math.inf, True):
            with self.subTest(value=value):
                with self.assertRaises(SimulationError):
                    AmbulanceFleetSimulator().initialize_fleet(
                        2, jitter_degrees=value
                    )

    def test_invalid_zone_coordinates(self):
        invalid_zones = [
            {"Bad": (math.nan, 77.5)},
            {"Bad": (12.9, math.inf)},
            {"Bad": (95.0, 77.5)},
            {"Bad": (12.9, 200.0)},
            {"Bad": (12.9,)},
            {"": (12.9, 77.5)},
        ]

        for zones in invalid_zones:
            with self.subTest(zones=zones):
                with self.assertRaises(SimulationError):
                    AmbulanceFleetSimulator().initialize_fleet(
                        2, zone_centers=zones
                    )

    def test_generated_coordinates_stay_inside_bbox(self):
        fleet = AmbulanceFleetSimulator().initialize_fleet(30)

        self.assertTrue(
            all(
                BENGALURU_BBOX.contains(amb.lat, amb.lon)
                for amb in fleet
            )
        )

    def test_status_update_changes_availability(self):
        simulator = AmbulanceFleetSimulator()
        fleet = simulator.initialize_fleet(2)

        simulator.update_status(
            fleet[0].ambulance_id,
            AmbulanceStatus.DISPATCHED,
            "REQ_1",
        )

        self.assertEqual(len(simulator.get_available_ambulances()), 1)

    def test_invalid_status_update_raises(self):
        simulator = AmbulanceFleetSimulator()
        fleet = simulator.initialize_fleet(1)

        with self.assertRaises(SimulationError):
            simulator.update_status(fleet[0].ambulance_id, "dispatched")


if __name__ == "__main__":
    unittest.main()
