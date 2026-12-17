
from datetime import datetime, timedelta, timezone

import pytest

from src.exceptions import SimulationError
from src.models import (
    Ambulance,
    AmbulanceStatus,
    DispatchAssignment,
    EmergencyRequest,
    Hospital,
)
from src.simulation.fleet import AmbulanceFleetSimulator
from src.simulation.lifecycle import AmbulanceLifecycleSimulator


START_TIME = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)


class FakeFleet:
    def __init__(self, ambulances):
        self.ambulances = {
            ambulance.ambulance_id: ambulance
            for ambulance in ambulances
        }

    def update_status(self, ambulance_id, status, assigned_request_id=None):
        ambulance = self.ambulances[ambulance_id]
        ambulance.status = status
        ambulance.assigned_request_id = assigned_request_id


class FakeTravelTimeEstimator:
    def __init__(self, minutes=5.0):
        self.minutes = minutes

    def estimate_minutes(self, origin_lat, origin_lon, dest_lat, dest_lon):
        return self.minutes


class FailingOnceTravelTimeEstimator:
    def __init__(self):
        self.calls = 0

    def estimate_minutes(self, origin_lat, origin_lon, dest_lat, dest_lon):
        self.calls += 1

        if self.calls == 1:
            raise RuntimeError("Temporary travel-time estimation failure")

        return 5.0


@pytest.fixture
def setup_simulator():
    ambulance = Ambulance(
        ambulance_id="AMB_01",
        base_zone="Central",
        lat=12.9716,
        lon=77.5946,
    )

    hospital = Hospital(
        hospital_id="HOSP_01",
        name="Test Hospital",
        zone="Central",
        lat=12.9800,
        lon=77.6000,
    )

    fleet = FakeFleet([ambulance])

    simulator = AmbulanceLifecycleSimulator(
        fleet=fleet,
        hospitals=[hospital],
        travel_time_estimator=FakeTravelTimeEstimator(5),
        start_time=START_TIME,
        treatment_minutes=20,
        turnaround_minutes=10,
    )

    request = EmergencyRequest(
        request_id="REQ_01",
        zone="Central",
        lat=12.9750,
        lon=77.5960,
        created_at=datetime(2026, 12, 16, 9, 59, tzinfo=timezone.utc),
    )

    assignment = DispatchAssignment(
        request_id="REQ_01",
        ambulance_id="AMB_01",
        target_hospital_id="HOSP_01",
        estimated_travel_minutes=10,
        algorithm_name="test",
    )

    return simulator, ambulance, request, assignment


def test_dispatch_sets_ambulance_dispatched(setup_simulator):
    simulator, ambulance, request, assignment = setup_simulator

    simulator.dispatch(request, assignment)

    assert ambulance.status == AmbulanceStatus.DISPATCHED
    assert ambulance.assigned_request_id == request.request_id
    assert simulator.active_requests == {"REQ_01": "AMB_01"}


def test_complete_lifecycle_returns_ambulance_to_idle(setup_simulator):
    simulator, ambulance, request, assignment = setup_simulator

    simulator.dispatch(request, assignment)

    simulator.advance_to(simulator.current_time + timedelta(minutes=10))
    assert ambulance.status == AmbulanceStatus.ON_SCENE

    simulator.advance_to(simulator.current_time + timedelta(minutes=20))
    assert ambulance.status == AmbulanceStatus.TRANSPORTING

    simulator.advance_to(simulator.current_time + timedelta(minutes=5))
    assert ambulance.status == AmbulanceStatus.TRANSPORTING
    assert ambulance.lat == pytest.approx(12.9800)
    assert ambulance.lon == pytest.approx(77.6000)

    simulator.advance_to(simulator.current_time + timedelta(minutes=10))

    assert ambulance.status == AmbulanceStatus.IDLE
    assert ambulance.assigned_request_id is None
    assert simulator.active_requests == {}
    assert simulator.completed_requests == {"REQ_01"}


def test_events_are_recorded_in_order(setup_simulator):
    simulator, _, request, assignment = setup_simulator

    simulator.dispatch(request, assignment)
    simulator.advance_to(simulator.current_time + timedelta(minutes=45))

    event_types = [event.event_type for event in simulator.history]

    assert event_types == [
        "DISPATCHED",
        "ON_SCENE",
        "TRANSPORTING",
        "HOSPITAL_ARRIVAL",
        "TURNAROUND_COMPLETE",
    ]


def test_rejects_assignment_for_different_request(setup_simulator):
    simulator, _, request, _ = setup_simulator

    wrong_assignment = DispatchAssignment(
        request_id="OTHER_REQ",
        ambulance_id="AMB_01",
        target_hospital_id="HOSP_01",
        estimated_travel_minutes=10,
        algorithm_name="test",
    )

    with pytest.raises(SimulationError):
        simulator.dispatch(request, wrong_assignment)


def test_rejects_unknown_hospital(setup_simulator):
    simulator, _, request, _ = setup_simulator

    wrong_assignment = DispatchAssignment(
        request_id=request.request_id,
        ambulance_id="AMB_01",
        target_hospital_id="UNKNOWN",
        estimated_travel_minutes=10,
        algorithm_name="test",
    )

    with pytest.raises(SimulationError):
        simulator.dispatch(request, wrong_assignment)


def test_rejects_second_dispatch_of_active_request(setup_simulator):
    simulator, _, request, assignment = setup_simulator

    simulator.dispatch(request, assignment)

    with pytest.raises(SimulationError):
        simulator.dispatch(request, assignment)


def test_rejects_non_idle_ambulance(setup_simulator):
    simulator, ambulance, request, assignment = setup_simulator

    ambulance.status = AmbulanceStatus.DISPATCHED

    with pytest.raises(SimulationError):
        simulator.dispatch(request, assignment)


def test_rejects_naive_start_time():
    ambulance = Ambulance(
        ambulance_id="AMB_01",
        base_zone="Central",
        lat=12.9716,
        lon=77.5946,
    )

    hospital = Hospital(
        hospital_id="HOSP_01",
        name="Test Hospital",
        zone="Central",
        lat=12.9800,
        lon=77.6000,
    )

    with pytest.raises(SimulationError):
        AmbulanceLifecycleSimulator(
            fleet=FakeFleet([ambulance]),
            hospitals=[hospital],
            travel_time_estimator=FakeTravelTimeEstimator(),
            start_time=datetime(2026, 12, 16, 10, 0),
        )


def test_rejects_backward_time(setup_simulator):
    simulator, _, _, _ = setup_simulator

    with pytest.raises(SimulationError):
        simulator.advance_to(
            simulator.current_time - timedelta(minutes=1)
        )


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf"), True],
)
def test_rejects_invalid_treatment_duration(duration, setup_simulator):
    _, ambulance, _, _ = setup_simulator

    hospital = Hospital(
        hospital_id="HOSP_01",
        name="Test Hospital",
        zone="Central",
        lat=12.9800,
        lon=77.6000,
    )

    with pytest.raises(SimulationError):
        AmbulanceLifecycleSimulator(
            fleet=FakeFleet([ambulance]),
            hospitals=[hospital],
            travel_time_estimator=FakeTravelTimeEstimator(),
            start_time=START_TIME,
            treatment_minutes=duration,
        )


def test_hospital_mapping_is_instance_specific(setup_simulator):
    simulator_one, _, request_one, assignment_one = setup_simulator

    hospital_two = Hospital(
        hospital_id="HOSP_02",
        name="Second Test Hospital",
        zone="North",
        lat=13.0358,
        lon=77.5970,
    )

    ambulance_two = Ambulance(
        ambulance_id="AMB_02",
        base_zone="North",
        lat=13.0358,
        lon=77.5970,
    )

    simulator_two = AmbulanceLifecycleSimulator(
        fleet=FakeFleet([ambulance_two]),
        hospitals=[hospital_two],
        travel_time_estimator=FakeTravelTimeEstimator(5),
        start_time=START_TIME,
        treatment_minutes=20,
        turnaround_minutes=10,
    )

    request_two = EmergencyRequest(
        request_id="REQ_01",
        zone="North",
        lat=13.0360,
        lon=77.5980,
        created_at=datetime(2026, 12, 16, 9, 59, tzinfo=timezone.utc),
    )

    assignment_two = DispatchAssignment(
        request_id="REQ_01",
        ambulance_id="AMB_02",
        target_hospital_id="HOSP_02",
        estimated_travel_minutes=10,
        algorithm_name="test",
    )

    simulator_one.dispatch(request_one, assignment_one)
    simulator_two.dispatch(request_two, assignment_two)

    assert simulator_one._request_hospitals is not simulator_two._request_hospitals
    assert simulator_one._request_hospitals == {"REQ_01": "HOSP_01"}
    assert simulator_two._request_hospitals == {"REQ_01": "HOSP_02"}


def test_works_with_actual_ambulance_fleet():
    fleet = AmbulanceFleetSimulator(seed=42)
    ambulances = fleet.initialize_fleet(fleet_size=5)

    hospital = Hospital(
        hospital_id="HOSP_01",
        name="Test Hospital",
        zone="Central",
        lat=12.9800,
        lon=77.6000,
    )

    simulator = AmbulanceLifecycleSimulator(
        fleet=fleet,
        hospitals=[hospital],
        travel_time_estimator=FakeTravelTimeEstimator(5),
        start_time=START_TIME,
        treatment_minutes=20,
        turnaround_minutes=10,
    )

    request = EmergencyRequest(
        request_id="REQ_REAL_FLEET",
        zone="Central",
        lat=12.9750,
        lon=77.5960,
        created_at=START_TIME,
    )

    assignment = DispatchAssignment(
        request_id=request.request_id,
        ambulance_id=ambulances[0].ambulance_id,
        target_hospital_id=hospital.hospital_id,
        estimated_travel_minutes=10,
        algorithm_name="test",
    )

    simulator.dispatch(request, assignment)

    assert ambulances[0].status == AmbulanceStatus.DISPATCHED
    assert ambulances[0].assigned_request_id == request.request_id

    simulator.advance_to(START_TIME + timedelta(minutes=45))

    assert ambulances[0].status == AmbulanceStatus.IDLE
    assert ambulances[0].assigned_request_id is None
    assert simulator.completed_requests == {request.request_id}


def test_failed_event_remains_pending_and_can_be_retried(setup_simulator):
    simulator, ambulance, request, assignment = setup_simulator
    estimator = FailingOnceTravelTimeEstimator()
    simulator.travel_time_estimator = estimator

    simulator.dispatch(request, assignment)

    simulator.advance_to(START_TIME + timedelta(minutes=10))
    assert ambulance.status == AmbulanceStatus.ON_SCENE

    treatment_complete_time = START_TIME + timedelta(minutes=30)

    with pytest.raises(RuntimeError, match="Temporary travel-time"):
        simulator.advance_to(treatment_complete_time)

    assert simulator.pending_event_count == 1
    assert ambulance.status == AmbulanceStatus.ON_SCENE
    assert simulator.active_requests == {"REQ_01": "AMB_01"}

    simulator.advance_to(treatment_complete_time)

    assert estimator.calls == 2
    assert simulator.pending_event_count == 1
    assert ambulance.status == AmbulanceStatus.TRANSPORTING


def test_rejects_dispatch_after_request_completed(setup_simulator):
    simulator, _, request, assignment = setup_simulator

    simulator.dispatch(request, assignment)
    simulator.advance_to(START_TIME + timedelta(minutes=45))

    with pytest.raises(SimulationError, match="already completed"):
        simulator.dispatch(request, assignment)
