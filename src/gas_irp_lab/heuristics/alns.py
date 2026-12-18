"""Adaptive large neighbourhood search (ALNS).

In plain words: ALNS repeats one simple step many times.

1. Destroy: remove some customers from the current plan.
2. Repair: put them back as well as we can.
3. Decide whether to keep the new plan (same rule as simulated
   annealing: always keep it if it is better, sometimes keep it if it
   is a bit worse).

There are several destroy and repair operators (see ruin_recreate.py).
The "adaptive" part is how ALNS picks which ones to use. Each operator
has a weight. Operators that recently led to good plans earn points and
their weight grows, so they get picked more often. Weak operators fade
but never reach zero, so they still get a chance.

Points per step (from Ropke and Pisinger, 2006):

* 33 if the step found a new best plan,
* 9 if it improved on the current plan,
* 13 if it was worse but still accepted (it helps the search move on),
* 0 if it was rejected.

Every `segment` steps the weights are updated:
new weight = (1 - r) * old weight + r * (points earned / times used).

Like simulated annealing, ALNS stops after a fixed number of steps so the
same seed gives the same plan on any computer. A time limit is a safety
cap. New best plans are polished with a quick 2-opt.
"""

from __future__ import annotations

import math
import time

import numpy as np

from gas_irp_lab.heuristics.construction import clarke_wright
from gas_irp_lab.heuristics.local_search import OPERATORS, State, local_search, two_opt
from gas_irp_lab.heuristics.model import Model
from gas_irp_lab.heuristics.ruin_recreate import DESTROY, REPAIR
from gas_irp_lab.seeding import make_rng

Routes = list[list[int]]

SIGMA_BEST, SIGMA_BETTER, SIGMA_ACCEPTED = 33.0, 9.0, 13.0


class Roulette:
    """Pick an option with probability proportional to its weight."""

    def __init__(self, names: list[str], reaction: float = 0.1):
        self.names = list(names)
        self.w = np.ones(len(names))
        self.score = np.zeros(len(names))
        self.used = np.zeros(len(names))
        self.reaction = reaction
        self.history: list[list[float]] = []

    def pick(self, rng: np.random.Generator) -> int:
        return int(rng.choice(len(self.w), p=self.w / self.w.sum()))

    def reward(self, k: int, points: float) -> None:
        self.score[k] += points
        self.used[k] += 1

    def end_segment(self) -> None:
        for k in range(len(self.w)):
            if self.used[k] > 0:
                avg = self.score[k] / self.used[k]
                self.w[k] = (1 - self.reaction) * self.w[k] + self.reaction * avg
            self.w[k] = max(self.w[k], 0.05)  # never let an operator vanish
        self.score[:] = 0
        self.used[:] = 0
        self.history.append(self.w.tolist())


def removal_size(n: int, rng: np.random.Generator) -> int:
    """How many customers to remove: between 10% and 30% of them, at least 2."""
    lo = max(2, int(0.1 * n))
    hi = max(lo + 1, int(0.3 * n))
    return int(rng.integers(lo, min(hi, 40) + 1)) if n > 2 else 1


def alns(
    m: Model,
    seed: int = 42,
    iterations: int | None = None,
    time_limit: float = 60.0,
    start: Routes | None = None,
    destroy: tuple[str, ...] = tuple(DESTROY),
    repair: tuple[str, ...] = tuple(REPAIR),
    segment: int = 50,
    p_worse_start: float = 0.5,
    worse_by: float = 0.01,
    t_end_ratio: float = 1e-3,
    adaptive: bool = True,
    polish: bool = True,
    meta: dict | None = None,
) -> Routes:
    rng = make_rng(seed)
    if iterations is None:
        iterations = 50 * m.n
    current = [list(r) for r in (start or clarke_wright(m))]
    cur_cost = m.objective(current)
    best, best_cost = [list(r) for r in current], cur_cost

    # Start temperature: a plan 1% worse is accepted with probability 0.5.
    # (Chosen by scripts/pilot_parameters.py on two pilot instances that
    # are not part of any benchmark set.)
    t0 = -(worse_by * m.cost(current)) / math.log(p_worse_start)
    alpha = t_end_ratio ** (1.0 / max(1, iterations))
    temp = t0

    d_wheel = Roulette(list(destroy))
    r_wheel = Roulette(list(repair))
    d_ops = [DESTROY[x] for x in destroy]
    r_ops = [REPAIR[x] for x in repair]
    history = []
    start_time = time.perf_counter()
    it = 0
    for it in range(iterations):
        if time.perf_counter() - start_time > time_limit:
            break
        temp *= alpha
        di = d_wheel.pick(rng) if adaptive else int(rng.integers(len(d_ops)))
        ri = r_wheel.pick(rng) if adaptive else int(rng.integers(len(r_ops)))
        k = removal_size(m.n, rng)
        partial, removed = d_ops[di](m, current, k, rng)
        cand = r_ops[ri](m, partial, removed, rng)
        points = 0.0
        if cand is not None:
            cand_cost = m.objective(cand)
            if cand_cost < best_cost - 1e-9:
                # Quick polish of new best plans.
                s = State(m, cand)
                while two_opt(s):
                    pass
                cand = s.copy_routes()
                cand_cost = m.objective(cand)
                best, best_cost = [list(r) for r in cand], cand_cost
                current, cur_cost = cand, cand_cost
                points = SIGMA_BEST
            elif cand_cost < cur_cost - 1e-9:
                current, cur_cost = cand, cand_cost
                points = SIGMA_BETTER
            elif rng.random() < math.exp(-(cand_cost - cur_cost) / temp):
                current, cur_cost = cand, cand_cost
                points = SIGMA_ACCEPTED
        d_wheel.reward(di, points)
        r_wheel.reward(ri, points)
        if (it + 1) % segment == 0:
            d_wheel.end_segment()
            r_wheel.end_segment()
        if it % max(1, iterations // 100) == 0:
            history.append((it, best_cost))

    if polish:
        best = local_search(m, best, operators=tuple(OPERATORS))
    if meta is not None:
        meta.update(
            iterations=it + 1,
            t0=t0,
            history=history,
            cost_before_polish=m.cost(best),
            destroy_weights=dict(zip(destroy, d_wheel.w.round(3).tolist())),
            repair_weights=dict(zip(repair, r_wheel.w.round(3).tolist())),
            destroy_weight_history=d_wheel.history,
            repair_weight_history=r_wheel.history,
        )
    return best
