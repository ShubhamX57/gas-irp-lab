"""The checker must catch every kind of broken plan."""

import math

from gas_irp_lab.generator import generate
from gas_irp_lab.instance import Customer, Fleet, Instance
from gas_irp_lab.solution import check_solution


def line_instance(shift=math.inf, n_trucks=None) -> Instance:
    # Depot at 0, customers at x = 1, 2, 3, 4 on a line. Demand 1 each.
    customers = [Customer(id=i, x=float(i), y=0.0, demand=1.0) for i in range(1, 5)]
    return Instance(
        name="line",
        depot=(0.0, 0.0),
        customers=customers,
        fleet=Fleet(capacity=2.0, n_trucks=n_trucks, max_shift_hours=shift),
    )


def test_good_solution_passes_and_cost_is_right():
    inst = line_instance()
    res = check_solution(inst, [[1, 2], [3, 4]])
    assert res.feasible, res.errors
    # route 1: 0-1-2-0 = 1+1+2 = 4; route 2: 0-3-4-0 = 3+1+4 = 8
    assert res.cost == 12


def test_capacity_violation():
    res = check_solution(line_instance(), [[1, 2, 3], [4]])
    assert not res.feasible
    assert any("carries" in e for e in res.errors)


def test_shift_violation():
    # speed 1, no service time: route 0-3-4-0 takes 8 hours
    res = check_solution(line_instance(shift=7.0), [[1, 2], [3, 4]])
    assert not res.feasible
    assert any("shift" in e for e in res.errors)


def test_missing_customer():
    res = check_solution(line_instance(), [[1, 2], [3]])
    assert not res.feasible
    assert any("not visited" in e for e in res.errors)


def test_customer_twice():
    res = check_solution(line_instance(), [[1, 2], [3, 1], [4]])
    assert not res.feasible
    assert any("visited 2 times" in e for e in res.errors)


def test_depot_inside_route():
    res = check_solution(line_instance(), [[1, 0, 2], [3, 4]])
    assert not res.feasible
    assert any("depot" in e for e in res.errors)


def test_unknown_customer():
    res = check_solution(line_instance(), [[1, 2], [3, 4], [9]])
    assert not res.feasible
    assert any("unknown customer 9" in e for e in res.errors)


def test_too_many_trucks():
    res = check_solution(line_instance(n_trucks=2), [[1], [2], [3, 4]])
    assert not res.feasible
    assert any("fleet has 2" in e for e in res.errors)


def test_partial_visit_list():
    inst = line_instance()
    assert check_solution(inst, [[1, 2]], customers=[1, 2]).feasible
    res = check_solution(inst, [[1, 2], [3]], customers=[1, 2])
    assert any("not required" in e for e in res.errors)


def test_service_time_counts_toward_shift():
    inst = generate(5, seed=0)
    r = [1, 2, 3]
    drive = sum(inst.dist[a, b] for a, b in zip([0, *r], [*r, 0])) / inst.fleet.speed_kmh
    assert math.isclose(inst.route_hours(r), drive + 3 * inst.fleet.service_time_hours)
