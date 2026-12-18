"""Every baseline solver must pass the checker on every benchmark instance."""

import pytest

from gas_irp_lab.cvrplib import load_all_bundled
from gas_irp_lab.generator import BENCHMARK_SETS, benchmark_instances, generate
from gas_irp_lab.heuristics.construction import clarke_wright, nearest_neighbour
from gas_irp_lab.heuristics.local_search import OPERATORS, local_search
from gas_irp_lab.heuristics.model import Model
from gas_irp_lab.solution import check_solution
from gas_irp_lab.solvers import solve

BASELINES = ["nn", "cw", "nn_ls", "cw_ls"]
ALL = [i for s in BENCHMARK_SETS for i in benchmark_instances(s)] + load_all_bundled()


@pytest.mark.parametrize("method", BASELINES)
@pytest.mark.parametrize("inst", ALL, ids=lambda i: i.name)
def test_solver_is_feasible(inst, method):
    res = solve(inst, method)
    assert res.feasible, res.errors
    if inst.best_known:
        assert res.cost >= inst.best_known - 1e-6  # nothing beats the optimum


@pytest.mark.parametrize("inst", ALL, ids=lambda i: i.name)
def test_local_search_never_makes_things_worse(inst):
    for method in ("nn", "cw"):
        before = solve(inst, method).cost
        after = solve(inst, method + "_ls").cost
        assert after <= before + 1e-6


@pytest.mark.parametrize("seed", range(15))
def test_all_operators_respect_tight_shifts(seed):
    # A short 6 hour shift makes the shift limit bite often.
    inst = generate(40, seed)
    inst.fleet.max_shift_hours = 6.0
    inst.fleet.n_trucks = None
    m = Model(inst)
    for start in (nearest_neighbour(m), clarke_wright(m)):
        assert check_solution(inst, start).feasible
        for op in OPERATORS:
            routes = local_search(m, start, operators=(op,))
            res = check_solution(inst, routes)
            assert res.feasible, (op, res.errors)
        routes = local_search(m, start, operators=tuple(OPERATORS))
        assert check_solution(inst, routes).feasible


def test_solvers_are_deterministic():
    inst = generate(50, seed=3)
    for method in BASELINES:
        assert solve(inst, method).routes == solve(inst, method).routes


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        solve(generate(5, seed=1), "magic")
