"""Solutions, their cost, and the solution checker.

A solution is a list of routes. A route is the list of customers a truck
visits in order. The depot (node 0) is not written in the route: every
truck starts and ends there.

The checker is the referee. Every solver in this project must pass it.
It checks, for every route:

* the load is within the truck capacity,
* the shift (driving time plus time at stops) is within the limit,

and for the whole plan:

* every customer is visited exactly once (no one missed, no one twice),
* only real customer numbers appear, and the depot is never a stop,
* no more trucks are used than the fleet has (if the fleet is fixed).

The checker recomputes everything from scratch. It never trusts the cost
or load figures a solver reports.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from gas_irp_lab.instance import Instance

EPS = 1e-6

Routes = list[list[int]]


def route_distance(inst: Instance, route: list[int]) -> float:
    if not route:
        return 0.0
    d = inst.dist
    path = [0, *route, 0]
    return float(sum(d[a, b] for a, b in zip(path[:-1], path[1:])))


def total_distance(inst: Instance, routes: Routes) -> float:
    return float(sum(route_distance(inst, r) for r in routes))


def route_load(inst: Instance, route: list[int]) -> float:
    q = inst.demands
    return float(sum(q[c] for c in route))


@dataclass
class CheckResult:
    feasible: bool
    cost: float
    errors: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.feasible


def check_solution(
    inst: Instance, routes: Routes, customers: list[int] | None = None
) -> CheckResult:
    """Check a solution. Returns a result with a list of plain-English errors.

    By default every customer 1..n must be visited. Pass `customers` to
    say that only some must be visited (used when a day's plan only
    serves some sites).
    """
    errors: list[str] = []
    must_visit = set(range(1, inst.n + 1)) if customers is None else set(customers)
    routes = [list(r) for r in routes if len(r) > 0]

    counts = Counter(c for r in routes for c in r)
    for c, k in sorted(counts.items()):
        if c == 0:
            errors.append("the depot (node 0) appears inside a route")
        elif not 1 <= c <= inst.n:
            errors.append(f"unknown customer {c}")
        elif k > 1:
            errors.append(f"customer {c} is visited {k} times")
    missing = sorted(must_visit - set(counts))
    if missing:
        errors.append(f"customers not visited: {missing}")
    extra = sorted(set(counts) - must_visit - {0})
    extra = [c for c in extra if 1 <= c <= inst.n]
    if extra:
        errors.append(f"customers visited but not required: {extra}")

    valid = all(1 <= c <= inst.n for r in routes for c in r)
    if valid:
        for k, r in enumerate(routes):
            load = route_load(inst, r)
            if load > inst.fleet.capacity + EPS:
                errors.append(f"route {k} carries {load:.2f}, capacity {inst.fleet.capacity}")
            hours = inst.route_hours(r)
            if hours > inst.fleet.max_shift_hours + EPS:
                errors.append(
                    f"route {k} takes {hours:.2f} h, shift limit {inst.fleet.max_shift_hours} h"
                )
    if inst.fleet.n_trucks is not None and len(routes) > inst.fleet.n_trucks:
        errors.append(f"uses {len(routes)} trucks, fleet has {inst.fleet.n_trucks}")

    cost = total_distance(inst, routes) if valid else float("inf")
    return CheckResult(feasible=not errors, cost=cost, errors=errors)
