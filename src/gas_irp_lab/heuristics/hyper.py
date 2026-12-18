"""A simple selection hyper-heuristic.

In plain words: we have a toolbox of small methods, called low-level
heuristics (LLHs). Some make big jumps (ruin and recreate), some polish
(2-opt, relocate, swap, 2-opt*). A hyper-heuristic does not solve the
routing problem itself. It only decides WHICH tool to use next, and it
learns that choice while it runs.

Each step:

1. Pick an LLH (this is the part we compare).
2. Apply it to the current plan to get a candidate plan.
3. Decide whether to keep the candidate. We use the same simulated
   annealing rule as ALNS, so the only thing that changes between the
   variants below is how the LLH is picked.

Ways to pick the LLH:

* "random": pick any LLH with equal chance every time. This is the
  "fixed operator choice" baseline. It never learns.
* "cycle": use the LLHs in a fixed order, round and round. Also fixed.
* "rl": a simple reinforcement learning rule (a multi-armed bandit).
  We keep a score Q for each LLH: our running estimate of how much it
  helps. After using LLH h we get a reward r and update
      Q[h] = Q[h] + alpha * (r - Q[h])
  which is an average that forgets old results slowly, so it can follow
  a search that changes over time. Most of the time (1 - epsilon) we
  pick the LLH with the highest Q. Sometimes (epsilon) we pick at
  random, so we keep testing tools that looked weak earlier.

The reward for one step is simple, like the ALNS points:
1.0 for a new best plan, 0.5 for improving the current plan, 0.1 for a
worse plan that was still accepted (it helps the search move on), and 0
otherwise. A tool that changes nothing earns 0. This matters because a
polishing tool applied twice in a row does nothing the second time, and
the learner should notice that.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np

from gas_irp_lab.heuristics.alns import removal_size
from gas_irp_lab.heuristics.construction import clarke_wright
from gas_irp_lab.heuristics.local_search import (
    OPERATORS,
    State,
    local_search,
    relocate,
    swap,
    two_opt,
    two_opt_star,
)
from gas_irp_lab.heuristics.model import Model
from gas_irp_lab.heuristics.ruin_recreate import DESTROY, REPAIR
from gas_irp_lab.seeding import make_rng

Routes = list[list[int]]
LLH = Callable[[Model, Routes, np.random.Generator], Routes | None]


def _ruin_recreate(destroy: str, repair: str) -> LLH:
    def llh(m: Model, routes: Routes, rng: np.random.Generator) -> Routes | None:
        partial, removed = DESTROY[destroy](m, routes, removal_size(m.n, rng), rng)
        return REPAIR[repair](m, partial, removed, rng)

    llh.__name__ = f"{destroy}+{repair}"
    return llh


def _descent(op) -> LLH:
    """Apply one local search operator until it stops improving."""

    def llh(m: Model, routes: Routes, rng: np.random.Generator) -> Routes | None:
        s = State(m, routes)
        steps = 0
        while op(s) and steps < 500:
            steps += 1
        return s.copy_routes()

    llh.__name__ = op.__name__
    return llh


LLHS: dict[str, LLH] = {
    "random+greedy": _ruin_recreate("random", "greedy"),
    "worst+regret2": _ruin_recreate("worst", "regret2"),
    "related+greedy": _ruin_recreate("related", "greedy"),
    "route+regret2": _ruin_recreate("route", "regret2"),
    "two_opt": _descent(two_opt),
    "relocate": _descent(relocate),
    "swap": _descent(swap),
    "two_opt_star": _descent(two_opt_star),
}

R_BEST, R_BETTER, R_ACCEPTED = 1.0, 0.5, 0.1


class BanditSelector:
    """Epsilon-greedy bandit with a forgetting average (step size alpha)."""

    def __init__(self, k: int, alpha: float = 0.1, epsilon: float = 0.1, q0: float = 0.5):
        # q0 > 0 is "optimistic": every tool looks good until tried, so
        # each one gets tested early.
        self.q = np.full(k, q0)
        self.alpha = alpha
        self.epsilon = epsilon

    def pick(self, rng: np.random.Generator) -> int:
        if rng.random() < self.epsilon:
            return int(rng.integers(len(self.q)))
        best = np.flatnonzero(self.q == self.q.max())
        return int(best[0]) if len(best) == 1 else int(rng.choice(best))

    def update(self, k: int, reward: float) -> None:
        self.q[k] += self.alpha * (reward - self.q[k])


def hyper_heuristic(
    m: Model,
    seed: int = 42,
    iterations: int | None = None,
    time_limit: float = 60.0,
    selection: str = "rl",
    llhs: tuple[str, ...] = tuple(LLHS),
    alpha: float = 0.1,
    epsilon: float = 0.1,
    p_worse_start: float = 0.5,
    worse_by: float = 0.01,
    t_end_ratio: float = 1e-3,
    start: Routes | None = None,
    polish: bool = True,
    meta: dict | None = None,
) -> Routes:
    if selection not in ("rl", "random", "cycle"):
        raise ValueError("selection must be 'rl', 'random' or 'cycle'")
    rng = make_rng(seed)
    if iterations is None:
        iterations = 50 * m.n
    tools = [LLHS[name] for name in llhs]
    current = [list(r) for r in (start or clarke_wright(m))]
    cur = m.objective(current)
    best, best_cost = [list(r) for r in current], cur

    t0 = -(worse_by * m.cost(current)) / math.log(p_worse_start)
    alpha_t = t_end_ratio ** (1.0 / max(1, iterations))
    temp = t0
    bandit = BanditSelector(len(tools), alpha=alpha, epsilon=epsilon)
    counts = np.zeros(len(tools), dtype=int)
    choices: list[int] = []
    history = []
    t_start = time.perf_counter()
    it = 0
    for it in range(iterations):
        if time.perf_counter() - t_start > time_limit:
            break
        temp *= alpha_t
        if selection == "rl":
            k = bandit.pick(rng)
        elif selection == "random":
            k = int(rng.integers(len(tools)))
        else:
            k = it % len(tools)
        counts[k] += 1
        choices.append(k)

        cand = tools[k](m, current, rng)
        reward = 0.0
        if cand is not None:
            c = m.objective(cand)
            if c < best_cost - 1e-9:
                best, best_cost = [list(r) for r in cand], c
                reward = R_BEST
                current, cur = cand, c
            elif c < cur - 1e-9:
                reward = R_BETTER
                current, cur = cand, c
            elif c > cur + 1e-9 and rng.random() < math.exp(-(c - cur) / temp):
                reward = R_ACCEPTED
                current, cur = cand, c
        bandit.update(k, reward)
        if it % max(1, iterations // 100) == 0:
            history.append((it, best_cost))

    if polish:
        best = local_search(m, best, operators=tuple(OPERATORS))
    if meta is not None:
        meta.update(
            iterations=it + 1,
            selection=selection,
            history=history,
            llh_names=list(llhs),
            llh_counts=dict(zip(llhs, counts.tolist())),
            q_values=dict(zip(llhs, bandit.q.round(4).tolist())),
            choices=choices,
            cost_before_polish=m.cost(best),
        )
    return best
