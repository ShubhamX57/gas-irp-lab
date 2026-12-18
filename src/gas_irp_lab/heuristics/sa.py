"""Simulated annealing (SA).

In plain words: local search stops at the first dead end, where no small
change helps. Simulated annealing sometimes accepts a change that makes
the plan worse, so it can climb out of dead ends.

How often it accepts a worse plan is controlled by a "temperature" T.
A change that adds `delta` km is accepted with probability exp(-delta / T).

* At the start T is high, so the search wanders freely.
* T drops a little after every step (geometric cooling).
* At the end T is near zero, so only improvements are accepted and the
  search settles into a good plan.

The name comes from metal work: cooling metal slowly lets its atoms
settle into a low energy state.

Each step makes one random small change (relocate, swap, 2-opt inside a
route, or 2-opt* between routes). The change always tries to put a
customer next to one of its 10 nearest neighbours. Purely random changes
are almost always bad on a map, so this saves a lot of wasted steps.
Changes that break capacity or shift limits are never accepted, so the
plan stays feasible the whole time.

We stop after a fixed number of steps, not after a fixed time. That way
the same seed gives the same answer on any computer. A time limit is
still there as a safety cap. At the end we run a normal local search to
polish the best plan found.
"""

from __future__ import annotations

import math
import time

import numpy as np

from gas_irp_lab.heuristics.construction import clarke_wright
from gas_irp_lab.heuristics.local_search import OPERATORS, local_search
from gas_irp_lab.heuristics.model import Model
from gas_irp_lab.seeding import make_rng

Routes = list[list[int]]


def build_loc(routes: Routes) -> dict[int, tuple[int, int]]:
    """Where each customer sits: customer -> (route index, position)."""
    return {c: (k, i) for k, r in enumerate(routes) for i, c in enumerate(r)}


def random_neighbour(
    m: Model,
    routes: Routes,
    km: list[float],
    loc: dict[int, tuple[int, int]],
    rng: np.random.Generator,
    nb: list[list[int]],
):
    """Propose one random small change.

    To avoid wasting time on silly moves (like sending a customer to the
    other side of the map), each move picks a random customer u and one of
    its 10 nearest neighbours v, then tries to make u and v adjacent:

    * relocate: move u to just before or after v,
    * swap: exchange u with the customer that follows v,
    * 2-opt / 2-opt*: reverse a stretch (same route) or swap route tails
      (different routes) so that u is followed by v.

    With a small chance, relocate sends u to a new truck instead.

    Returns (delta, changes) with changes = [(route index, new route, km)].
    Index len(routes) means "a new route". Returns None if infeasible.
    """
    R = routes
    nr = len(R)
    u = int(rng.integers(1, m.n + 1))
    v = nb[u][int(rng.integers(len(nb[u])))]
    ka, i = loc[u]
    kb, j = loc[v]
    a, b = R[ka], R[kb]
    kind = int(rng.integers(3))

    if kind == 0:  # relocate u next to v
        allow_new = m.n_trucks is None or nr < m.n_trucks
        if allow_new and len(a) > 1 and rng.random() < 0.05:
            return _evaluate(m, km, [(ka, a[:i] + a[i + 1 :]), (nr, [u])])
        after = rng.random() < 0.5
        if ka == kb:
            rest = a[:i] + a[i + 1 :]
            jj = rest.index(v) + (1 if after else 0)
            return _evaluate(m, km, [(ka, rest[:jj] + [u] + rest[jj:])])
        jj = j + (1 if after else 0)
        return _evaluate(m, km, [(ka, a[:i] + a[i + 1 :]), (kb, b[:jj] + [u] + b[jj:])])

    if kind == 1:  # swap u with the successor (or predecessor) of v
        if ka == kb:
            return None
        jj = j + 1 if j + 1 < len(b) else j - 1
        if jj < 0:
            return None
        na, nb_ = list(a), list(b)
        na[i], nb_[jj] = nb_[jj], na[i]
        return _evaluate(m, km, [(ka, na), (kb, nb_)])

    # make u followed directly by v
    if ka == kb:
        lo, hi = (i, j) if i < j else (j, i)
        new_a = a[: lo + 1] + a[lo + 1 : hi + 1][::-1] + a[hi + 1 :]
        return _evaluate(m, km, [(ka, new_a)])
    return _evaluate(m, km, [(ka, a[: i + 1] + b[j:]), (kb, b[:j] + a[i + 1 :])])


def _evaluate(m: Model, km: list[float], changes):
    """Delta of the objective (distance plus truck penalty) for a change."""
    delta = 0.0
    out = []
    n_routes = len(km)
    new_routes = sum(1 for k, r in changes if r and k >= len(km))
    emptied = sum(1 for k, r in changes if not r and k < len(km))
    after = n_routes + new_routes - emptied
    delta += m.truck_penalty * (m.excess_trucks(after) - m.excess_trucks(n_routes))
    for k, r in changes:
        new_km = m.route_km(r)
        if r and (m.route_load(r) > m.cap + 1e-9 or not m.shift_ok(new_km, len(r))):
            return None
        old = km[k] if k < len(km) else 0.0
        delta += new_km - old
        out.append((k, r, new_km))
    return delta, out


def _apply(routes: Routes, km: list[float], loc: dict, changes) -> None:
    for k, r, new_km in changes:
        if k == len(routes):
            routes.append(r)
            km.append(new_km)
        else:
            routes[k] = r
            km[k] = new_km
    # Remove routes that became empty, then update the position map.
    keep = [k for k, r in enumerate(routes) if r]
    if len(keep) != len(routes):
        routes[:] = [routes[k] for k in keep]
        km[:] = [km[k] for k in keep]
        loc.clear()
        loc.update(build_loc(routes))
    else:
        for k, r, _ in changes:
            for i, c in enumerate(r):
                loc[c] = (k, i)


def initial_temperature(m: Model, routes: Routes, rng: np.random.Generator, p0: float = 0.3):
    """Pick T so that an average worsening move is accepted with chance p0."""
    km = [m.route_km(r) for r in routes]
    loc, nb = build_loc(routes), m.neighbours(10)
    ups = []
    for _ in range(300):
        res = random_neighbour(m, routes, km, loc, rng, nb)
        if res and 0 < res[0] < m.truck_penalty:
            ups.append(res[0])
    mean_up = float(np.mean(ups)) if ups else 1.0
    return -mean_up / math.log(p0)


def simulated_annealing(
    m: Model,
    seed: int = 42,
    iterations: int | None = None,
    time_limit: float = 60.0,
    start: Routes | None = None,
    t_end_ratio: float = 1e-3,
    polish: bool = True,
    meta: dict | None = None,
) -> Routes:
    rng = make_rng(seed)
    if m.n < 2:
        return [list(r) for r in (start or clarke_wright(m))]
    if iterations is None:
        iterations = 10_000 * m.n
    routes = [list(r) for r in (start or clarke_wright(m))]
    km = [m.route_km(r) for r in routes]
    loc, nb = build_loc(routes), m.neighbours(10)
    cost = m.objective(routes)
    best, best_cost = [list(r) for r in routes], cost

    t0 = initial_temperature(m, routes, rng)
    t_end = t0 * t_end_ratio
    alpha = (t_end / t0) ** (1.0 / max(1, iterations))
    temp = t0
    accepted = 0
    history = []
    start_time = time.perf_counter()

    for it in range(iterations):
        if it % 1000 == 0 and time.perf_counter() - start_time > time_limit:
            break
        temp *= alpha
        res = random_neighbour(m, routes, km, loc, rng, nb)
        if res is None:
            continue
        delta, changes = res
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            _apply(routes, km, loc, changes)
            cost += delta
            accepted += 1
            if cost < best_cost - 1e-9:
                best_cost = cost
                best = [list(r) for r in routes]
        if it % max(1, iterations // 100) == 0:
            history.append((it, best_cost))

    if polish:
        best = local_search(m, best, operators=tuple(OPERATORS))
    if meta is not None:
        meta.update(
            iterations=it + 1,
            accepted=accepted,
            t0=t0,
            history=history,
            cost_before_polish=m.cost(best),
        )
    return best
