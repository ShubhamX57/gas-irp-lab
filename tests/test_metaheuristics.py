"""SA and ALNS: feasible, reproducible, and at least as good as their start."""

import pytest

from gas_irp_lab.cvrplib import load_bundled
from gas_irp_lab.generator import generate
from gas_irp_lab.heuristics.alns import Roulette, alns
from gas_irp_lab.heuristics.construction import clarke_wright
from gas_irp_lab.heuristics.model import Model
from gas_irp_lab.heuristics.ruin_recreate import DESTROY, REPAIR
from gas_irp_lab.seeding import make_rng
from gas_irp_lab.solution import check_solution
from gas_irp_lab.solvers import solve

FAST = {"sa": {"iterations": 20_000}, "alns": {"iterations": 300}}


@pytest.mark.parametrize("method", ["sa", "alns"])
@pytest.mark.parametrize("name", ["E-n13-k4", "P-n16-k8", "A-n32-k5"])
def test_feasible_on_cvrplib(method, name):
    inst = load_bundled(name)
    res = solve(inst, method, seed=1, **FAST[method])
    assert res.feasible, res.errors
    assert res.cost >= inst.best_known - 1e-6
    assert res.cost <= solve(inst, "cw").cost + 1e-6  # never worse than its start


@pytest.mark.parametrize("method", ["sa", "alns"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_feasible_with_tight_shift(method, seed):
    inst = generate(40, seed)
    inst.fleet.max_shift_hours = 6.0
    inst.fleet.n_trucks = None
    res = solve(inst, method, seed=seed, **FAST[method])
    assert res.feasible, res.errors


def test_alns_can_cut_a_truck_to_fit_the_fleet():
    # Clarke-Wright needs 5 trucks here. With only 4 trucks allowed, the
    # truck penalty pushes ALNS to find a 4-truck plan.
    inst = generate(40, 1)
    assert solve(inst, "cw").n_routes == 5
    inst.fleet.n_trucks = 4
    res = solve(inst, "alns", seed=0, iterations=300)
    assert res.feasible, res.errors
    assert res.n_routes == 4


@pytest.mark.parametrize("method", ["sa", "alns"])
def test_same_seed_same_answer(method):
    inst = generate(30, seed=5)
    a = solve(inst, method, seed=9, **FAST[method])
    b = solve(inst, method, seed=9, **FAST[method])
    assert a.routes == b.routes


def test_alns_beats_its_start_on_a_large_instance():
    inst = load_bundled("X-n101-k25")
    res = solve(inst, "alns", seed=1, iterations=500)
    assert res.cost < solve(inst, "cw_ls").cost


@pytest.mark.parametrize("d", list(DESTROY))
@pytest.mark.parametrize("r", list(REPAIR))
def test_every_destroy_repair_pair_gives_a_complete_feasible_plan(d, r):
    inst = generate(30, seed=4)
    m = Model(inst)
    rng = make_rng(0)
    partial, removed = DESTROY[d](m, clarke_wright(m), 8, rng)
    assert len(removed) >= 1
    assert sum(len(x) for x in partial) + len(removed) == inst.n
    routes = REPAIR[r](m, partial, removed, rng)
    assert routes is not None
    assert check_solution(inst, routes).feasible


def test_alns_with_one_operator_pair_works():
    inst = generate(25, seed=2)
    m = Model(inst)
    routes = alns(m, seed=0, iterations=100, destroy=("random",), repair=("greedy",))
    assert check_solution(inst, routes).feasible


def test_roulette_learns():
    wheel = Roulette(["good", "bad"])
    for _ in range(10):
        wheel.reward(0, 33)
        wheel.reward(1, 0)
        wheel.end_segment()
    assert wheel.w[0] > wheel.w[1] >= 0.05
