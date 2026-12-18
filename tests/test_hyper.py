import numpy as np
import pytest

from gas_irp_lab.cvrplib import load_bundled
from gas_irp_lab.generator import generate
from gas_irp_lab.heuristics.construction import clarke_wright
from gas_irp_lab.heuristics.hyper import LLHS, BanditSelector
from gas_irp_lab.heuristics.model import Model
from gas_irp_lab.seeding import make_rng
from gas_irp_lab.solution import check_solution
from gas_irp_lab.solvers import solve

HH = ["hh_rl", "hh_random", "hh_cycle"]


@pytest.mark.parametrize("method", HH)
@pytest.mark.parametrize("name", ["E-n13-k4", "A-n32-k5", "F-n72-k4"])
def test_feasible_and_no_worse_than_start(method, name):
    inst = load_bundled(name)
    res = solve(inst, method, seed=3, iterations=200)
    assert res.feasible, res.errors
    assert res.cost <= solve(inst, "cw").cost + 1e-6


@pytest.mark.parametrize("method", HH)
def test_tight_shift(method):
    inst = generate(40, 2)
    inst.fleet.max_shift_hours = 6.0
    inst.fleet.n_trucks = None
    assert solve(inst, method, seed=1, iterations=150).feasible


@pytest.mark.parametrize("method", HH)
def test_reproducible(method):
    inst = generate(30, 8)
    a = solve(inst, method, seed=4, iterations=150)
    b = solve(inst, method, seed=4, iterations=150)
    assert a.routes == b.routes
    assert a.meta["choices"] == b.meta["choices"]


@pytest.mark.parametrize("name", list(LLHS))
def test_each_llh_keeps_plans_feasible(name):
    inst = generate(30, 6)
    m = Model(inst)
    rng = make_rng(0)
    out = LLHS[name](m, clarke_wright(m), rng)
    assert out is not None
    assert check_solution(inst, out).feasible


def test_cycle_uses_every_llh_equally():
    res = solve(generate(20, 1), "hh_cycle", seed=1, iterations=80)
    assert set(res.meta["llh_counts"].values()) == {10}


def test_bandit_prefers_the_rewarding_arm():
    b = BanditSelector(3, alpha=0.2, epsilon=0.0)
    rng = make_rng(0)
    for _ in range(200):
        k = b.pick(rng)
        b.update(k, 1.0 if k == 2 else 0.0)
    assert int(np.argmax(b.q)) == 2
    assert b.pick(rng) == 2


def test_bad_selection_name():
    from gas_irp_lab.heuristics.hyper import hyper_heuristic

    with pytest.raises(ValueError):
        hyper_heuristic(Model(generate(10, 1)), selection="magic")
