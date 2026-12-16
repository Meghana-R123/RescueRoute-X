
from datetime import datetime, timezone
import math
import unittest

from src.exceptions import SimulationError
from src.simulation.emergencies import EmergencyRequestSimulator


class TestEmergencyRequestSimulator(unittest.TestCase):

    def test_reproducible_request_generation(self):
        start = datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc)

        first = EmergencyRequestSimulator(seed=42).generate_batch(
            10, start_time=start
        )
        second = EmergencyRequestSimulator(seed=42).generate_batch(
            10, start_time=start
        )

        self.assertEqual(first, second)

    def test_generated_requests_are_ordered_and_simulated(self):
        requests = EmergencyRequestSimulator().generate_batch(20)

        timestamps = [request.created_at for request in requests]

        self.assertEqual(timestamps, sorted(timestamps))
        self.assertTrue(all(request.is_simulated for request in requests))

    def test_count_validation(self):
        for value in (0, -1, 1.5, True, False):
            with self.subTest(value=value):
                with self.assertRaises(SimulationError):
                    EmergencyRequestSimulator().generate_batch(value)

    def test_interarrival_validation(self):
        for value in (0, -1, math.nan, math.inf, -math.inf, True):
            with self.subTest(value=value):
                with self.assertRaises(SimulationError):
                    EmergencyRequestSimulator().generate_batch(
                        2, mean_interarrival_minutes=value
                    )

    def test_jitter_validation(self):
        for value in (-0.1, math.nan, math.inf, -math.inf, True):
            with self.subTest(value=value):
                with self.assertRaises(SimulationError):
                    EmergencyRequestSimulator().generate_batch(
                        2, jitter_degrees=value
                    )

    def test_timezone_naive_start_time_rejected(self):
        naive_time = datetime(2026, 1, 1, 8, 0)

        with self.assertRaises(SimulationError):
            EmergencyRequestSimulator().generate_batch(
                2, start_time=naive_time
            )

    def test_invalid_start_time_rejected(self):
        with self.assertRaises(SimulationError):
            EmergencyRequestSimulator().generate_batch(
                2, start_time="2026-01-01"
            )

    def test_invalid_zone_coordinates_rejected(self):
        with self.assertRaises(SimulationError):
            EmergencyRequestSimulator(
                zone_centers={"Bad": (math.nan, 77.5)}
            )


if __name__ == "__main__":
    unittest.main()
