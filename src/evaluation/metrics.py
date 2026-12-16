"""Coverage and spatial fairness evaluation metrics for dispatch experiments."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from src.exceptions import EvaluationError
from src.models import EvaluationMetrics


@dataclass(frozen=True)
class ResponseObservation:
    """Single simulated dispatch response observation for evaluation."""

    request_id: str
    zone: str
    response_minutes: float
    is_simulated: bool = True

    def __post_init__(self) -> None:
        if self.response_minutes < 0:
            raise EvaluationError("response_minutes cannot be negative.")


def jain_fairness_index(values: List[float]) -> float:
    """Compute Jain's fairness index in (0, 1] across non-negative zone values.

    Returns 1.0 when all zones have identical values (or when all values are 0).
    """
    if not values:
        raise EvaluationError("Cannot compute Jain fairness index on empty values.")
    if any(v < 0 for v in values):
        raise EvaluationError("Values for Jain fairness index must be non-negative.")

    arr = np.asarray(values, dtype=float)
    total_sq = float(np.sum(arr ** 2))
    if total_sq == 0.0:
        return 1.0
    n = len(values)
    return float((np.sum(arr) ** 2) / (n * total_sq))


class CoverageFairnessEvaluator:
    """Evaluates response-time target coverage and inter-zone spatial fairness."""

    def __init__(self, response_target_minutes: float = 8.0) -> None:
        if response_target_minutes <= 0:
            raise EvaluationError("response_target_minutes must be positive.")
        self.response_target_minutes = response_target_minutes

    def evaluate(self, observations: List[ResponseObservation]) -> EvaluationMetrics:
        """Compute summary coverage and fairness metrics from simulation results."""
        if not observations:
            raise EvaluationError("Cannot evaluate coverage with zero observations.")

        responses = np.asarray([obs.response_minutes for obs in observations], dtype=float)
        covered = int(np.sum(responses <= self.response_target_minutes))
        total = len(observations)

        by_zone: Dict[str, List[float]] = defaultdict(list)
        for obs in observations:
            by_zone[obs.zone].append(obs.response_minutes)

        zone_means = {
            zone: round(float(np.mean(vals)), 3) for zone, vals in sorted(by_zone.items())
        }
        fairness = jain_fairness_index(list(zone_means.values()))

        return EvaluationMetrics(
            total_requests=total,
            covered_within_target=covered,
            coverage_rate=round(covered / total, 4),
            mean_response_minutes=round(float(np.mean(responses)), 3),
            p90_response_minutes=round(float(np.percentile(responses, 90)), 3),
            jain_fairness_index=round(fairness, 4),
            zone_mean_response_minutes=zone_means,
            is_simulated=all(obs.is_simulated for obs in observations),
        )
