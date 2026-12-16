"""Dynamic fleet redeployment interfaces and baseline stub."""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

from src.exceptions import OptimizationError
from src.models import Ambulance, RedeploymentPlan


class FleetRedeploymentOptimizer(ABC):
    """Abstract interface for dynamic ambulance staging and relocation."""

    algorithm_name: str = "base_redeployment_optimizer"

    @abstractmethod
    def compute_redeployment_plan(
        self,
        fleet: List[Ambulance],
        zone_demand_weights: Dict[str, float],
        zone_centers: Dict[str, Tuple[float, float]],
    ) -> RedeploymentPlan:
        """Compute idle-fleet relocation recommendations across city zones."""


class StaticCoverageRedeploymentStub(FleetRedeploymentOptimizer):
    """Placeholder redeployment module returning a no-op plan.

    TODO: Implement maximal covering location / dynamic relocation optimization
    (e.g., via OR-Tools MIP/CP-SAT or rolling-horizon demand forecasts).
    """

    algorithm_name = "static_noop_stub"

    def compute_redeployment_plan(
        self,
        fleet: List[Ambulance],
        zone_demand_weights: Dict[str, float],
        zone_centers: Dict[str, Tuple[float, float]],
    ) -> RedeploymentPlan:
        if not fleet:
            raise OptimizationError("Cannot compute redeployment plan for an empty fleet.")
        if not zone_centers:
            raise OptimizationError("zone_centers cannot be empty.")
        _ = zone_demand_weights

        return RedeploymentPlan(
            algorithm_name=self.algorithm_name,
            moves=(),
            objective_score=None,
            is_simulated=all(amb.is_simulated for amb in fleet),
        )
