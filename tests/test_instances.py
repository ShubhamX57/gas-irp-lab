import math

import numpy as np
import pytest

from gas_irp_lab.cvrplib import BUNDLED, BUNDLED_DIR, load_bundled, read_sol
from gas_irp_lab.generator import BENCHMARK_SETS, benchmark_instances, generate, usage_multiplier
from gas_irp_lab.instance import Instance


def test_generator_is_reproducible():
    a = generate(30, seed=7).to_dict()
    b = generate(30, seed=7).to_dict()
    assert a == b


def test_generator_changes_with_seed():
    assert generate(30, seed=7).to_dict() != generate(30, seed=8).to_dict()


def test_generated_tanks_make_sense():
    inst = generate(100, seed=3)
    for c in inst.customers:
        assert 0 < c.safety_level < c.level <= c.tank_capacity
        assert math.isclose(c.demand, c.tank_capacity - c.level, abs_tol=0.02)
        assert c.mean_usage > 0 and c.usage_std >= 0
        assert c.profile in {"steady", "weekday"}
    # every single demand must fit in one truck
    assert inst.demands.max() <= inst.fleet.capacity


def test_every_customer_reachable_within_a_shift():
    for set_name in BENCHMARK_SETS:
        for inst in benchmark_instances(set_name):
            for c in range(1, inst.n + 1):
                assert inst.route_hours([c]) <= inst.fleet.max_shift_hours


def test_json_round_trip(tmp_path):
    inst = generate(20, seed=11)
    p = tmp_path / "x.json"
    inst.save(p)
    back = Instance.load(p)
    assert back.to_dict() == inst.to_dict()
    assert np.allclose(back.dist, inst.dist)


def test_json_round_trip_keeps_infinite_shift(tmp_path):
    inst = load_bundled("A-n32-k5")
    inst.save(tmp_path / "a.json")
    back = Instance.load(tmp_path / "a.json")
    assert math.isinf(back.fleet.max_shift_hours)
    assert np.allclose(back.dist, inst.dist)


def test_subset_renumbers_customers():
    inst = generate(10, seed=1)
    sub = inst.subset([3, 7], [1.0, 2.0])
    assert sub.n == 2
    assert [c.id for c in sub.customers] == [1, 2]
    assert sub.meta["original_ids"] == [3, 7]
    assert sub.dist[1, 2] == pytest.approx(inst.dist[3, 7])


def test_weekend_usage():
    assert usage_multiplier("weekday", 5) < 1.0
    assert usage_multiplier("weekday", 2) == 1.0
    assert usage_multiplier("steady", 6) == 1.0


@pytest.mark.parametrize("name", BUNDLED)
def test_bundled_best_known_solution_matches_its_cost(name):
    """Our distance rules must reproduce the published cost exactly."""
    inst = load_bundled(name)
    routes, cost = read_sol(BUNDLED_DIR / f"{name}.sol")
    d = inst.dist
    total = sum(d[a, b] for r in routes for a, b in zip([0, *r], [*r, 0]))
    assert total == pytest.approx(cost)
    assert sorted(c for r in routes for c in r) == list(range(1, inst.n + 1))
    assert inst.best_known == cost
