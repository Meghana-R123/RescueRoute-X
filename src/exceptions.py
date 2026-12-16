"""Custom domain exceptions for RescueRoute-X."""


class RescueRouteError(Exception):
    """Base exception for all RescueRoute-X errors."""


class DataValidationError(RescueRouteError):
    """Raised when input data fails schema, coordinate, or domain validation."""


class RoadNetworkError(RescueRouteError):
    """Raised when loading or querying the road network graph fails."""


class HospitalDataError(RescueRouteError):
    """Raised when loading or validating hospital location data fails."""


class SimulationError(RescueRouteError):
    """Raised when fleet or emergency simulation encounters invalid state."""


class OptimizationError(RescueRouteError):
    """Raised when dispatch or fleet redeployment optimization fails."""


class EvaluationError(RescueRouteError):
    """Raised when coverage or fairness metric computation receives invalid inputs."""
