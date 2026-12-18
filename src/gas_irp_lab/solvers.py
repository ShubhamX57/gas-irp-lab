"""One entry point for every solver.

`solve(instance, method, seed, time_limit)` runs a method, times it, and
passes the answer through the solution checker. The result always says
whether the plan is feasible. Nothing is reported without being checked.

New methods are added to SOLVERS as later stages are built.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from gas_irp_lab.heuristics.alns import alns
from gas_irp_lab.heuristics.construction import clarke_wright, nearest_neighbour
from gas_irp_lab.heuristics.hyper import hyper_heuristic
from gas_irp_lab.heuristics.local_search import local_search
from gas_irp_lab.heuristics.model import Model
from gas_irp_lab.heuristics.sa import simulated_annealing
from gas_irp_lab.instance import Instance
from gas_irp_lab.solution import check_solution

Routes = list[list[int]]
SolverFn = Callable[..., Routes]


@dataclass
class SolveResult:
    method: str
    instance: str
    routes: Routes
    cost: float
    feasible: bool
    runtime_s: float
    seed: int | None = None
    errors: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def n_routes(self) -> int:
        return len([r for r in self.routes if r])

    def gap_pct(self, reference: float | None) -> float | None:
        """Percent above a reference cost (best known or optimal)."""
        if not reference:
            return None
        return 100.0 * (self.cost - reference) / reference


def _nn(m: Model, **_) -> Routes:
    return nearest_neighbour(m)


def _cw(m: Model, **_) -> Routes:
    return clarke_wright(m)


def _nn_ls(m: Model, **_) -> Routes:
    return local_search(m, nearest_neighbour(m))


def _cw_ls(m: Model, **_) -> Routes:
    return local_search(m, clarke_wright(m))


def _sa(m: Model, seed: int = 42, time_limit: float = 60.0, meta=None, **kw) -> Routes:
    return simulated_annealing(m, seed=seed, time_limit=time_limit, meta=meta, **kw)


def _alns(m: Model, seed: int = 42, time_limit: float = 60.0, meta=None, **kw) -> Routes:
    return alns(m, seed=seed, time_limit=time_limit, meta=meta, **kw)


def _hh(selection: str) -> SolverFn:
    def run(m: Model, seed: int = 42, time_limit: float = 60.0, meta=None, **kw) -> Routes:
        return hyper_heuristic(
            m, seed=seed, time_limit=time_limit, selection=selection, meta=meta, **kw
        )

    return run


SOLVERS: dict[str, SolverFn] = {
    "nn": _nn,
    "cw": _cw,
    "nn_ls": _nn_ls,
    "cw_ls": _cw_ls,
    "sa": _sa,
    "alns": _alns,
    "hh_rl": _hh("rl"),
    "hh_random": _hh("random"),
    "hh_cycle": _hh("cycle"),
}

DESCRIPTIONS = {
    "nn": "Nearest neighbour construction",
    "cw": "Clarke-Wright savings",
    "nn_ls": "Nearest neighbour + 2-opt and relocate",
    "cw_ls": "Clarke-Wright + 2-opt and relocate",
    "sa": "Simulated annealing (from Clarke-Wright)",
    "alns": "Adaptive large neighbourhood search (from Clarke-Wright)",
    "hh_rl": "Hyper-heuristic, bandit (reinforcement learning) selection",
    "hh_random": "Hyper-heuristic, uniform random selection (fixed)",
    "hh_cycle": "Hyper-heuristic, fixed round-robin selection",
}


def solve(
    inst: Instance,
    method: str,
    seed: int = 42,
    time_limit: float = 10.0,
    **kwargs,
) -> SolveResult:
    if method not in SOLVERS:
        raise ValueError(f"unknown method {method!r}. Choose from {sorted(SOLVERS)}")
    m = Model(inst)
    t0 = time.perf_counter()
    meta: dict = {}
    routes = SOLVERS[method](m, seed=seed, time_limit=time_limit, meta=meta, **kwargs)
    runtime = time.perf_counter() - t0
    routes = [list(map(int, r)) for r in routes if r]
    check = check_solution(inst, routes)
    return SolveResult(
        method=method,
        instance=inst.name,
        routes=routes,
        cost=check.cost,
        feasible=check.feasible,
        runtime_s=runtime,
        seed=seed,
        errors=check.errors,
        meta=meta,
    )
