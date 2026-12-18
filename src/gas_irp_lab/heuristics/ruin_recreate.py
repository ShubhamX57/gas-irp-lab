"""Destroy and repair operators ("ruin and recreate").

These are the building blocks of ALNS (stage 4) and some of the
low-level heuristics of the hyper-heuristic (stage 5).

The idea: take a good plan, remove a handful of customers from it
(destroy), then put them back in the best places we can find (repair).
Removing several customers at once lets the search make bigger jumps
than a single relocate move can.

Destroy operators decide WHICH customers to remove:

* random: any customers, chosen at random.
* worst: customers whose removal saves the most distance. These are the
  ones that look badly placed.
* related (Shaw): one random customer plus the customers closest to it.
  Removing neighbours together lets the repair step rebuild that area.
* route: empty one whole route (good for getting rid of a truck).

Repair operators decide WHERE to put them back:

* greedy: repeatedly insert the customer whose cheapest insertion is
  cheapest overall.
* regret-2: insert first the customer we would "regret" most if we
  waited, meaning the one whose best spot is much better than its second
  best spot. This avoids leaving awkward customers to the end.
* greedy with noise: greedy, but with random noise on the insertion
  costs, which adds variety.

Every insertion checks capacity and shift. If a customer fits nowhere, a
new route is opened (if the fleet allows). If it still cannot be placed,
the repair reports failure and the caller throws the attempt away.
"""

from __future__ import annotations

import numpy as np

from gas_irp_lab.heuristics.model import Model

Routes = list[list[int]]
INF = float("inf")


# ----------------------------------------------------------------------
# Destroy
# ----------------------------------------------------------------------
def _remove(routes: Routes, victims: list[int]) -> tuple[Routes, list[int]]:
    vs = set(victims)
    new = [[c for c in r if c not in vs] for r in routes]
    return [r for r in new if r], list(victims)


def random_removal(m: Model, routes: Routes, k: int, rng: np.random.Generator):
    custs = [c for r in routes for c in r]
    victims = rng.choice(custs, size=min(k, len(custs)), replace=False).tolist()
    return _remove(routes, victims)


def worst_removal(m: Model, routes: Routes, k: int, rng: np.random.Generator, p: float = 3.0):
    """Remove customers with the largest detour, with some randomness.

    The randomness (parameter p) follows Ropke and Pisinger (2006): we sort
    by detour and pick position floor(len * u**p), so the worst ones are
    likely but not certain to be picked.
    """
    d = m.d
    current = [list(r) for r in routes]
    removed: list[int] = []
    for _ in range(min(k, sum(len(r) for r in current))):
        gains = []
        for r in current:
            p_ = [0, *r, 0]
            for i in range(1, len(p_) - 1):
                a, u, b = p_[i - 1], p_[i], p_[i + 1]
                gains.append((d[a][u] + d[u][b] - d[a][b], u))
        gains.sort(key=lambda t: (-t[0], t[1]))
        idx = int(len(gains) * rng.random() ** p)
        u = gains[idx][1]
        removed.append(u)
        current = [[c for c in r if c != u] for r in current]
        current = [r for r in current if r]
    return current, removed


def related_removal(m: Model, routes: Routes, k: int, rng: np.random.Generator):
    """Shaw removal by distance: a seed customer and its nearest neighbours."""
    d = m.d
    custs = [c for r in routes for c in r]
    seed = int(rng.choice(custs))
    near = sorted(custs, key=lambda c: (d[seed][c], c))
    return _remove(routes, near[: min(k, len(near))])


def route_removal(m: Model, routes: Routes, k: int, rng: np.random.Generator):
    """Empty one random route (k is ignored)."""
    if len(routes) <= 1:
        return random_removal(m, routes, k, rng)
    j = int(rng.integers(len(routes)))
    return _remove(routes, list(routes[j]))


DESTROY = {
    "random": random_removal,
    "worst": worst_removal,
    "related": related_removal,
    "route": route_removal,
}


# ----------------------------------------------------------------------
# Repair
# ----------------------------------------------------------------------
def _best_in_route(m: Model, r: list[int], km: float, load: float, u: int) -> tuple[float, int]:
    """Cheapest feasible position for u in route r. Returns (extra km, position)."""
    if load + m.q[u] > m.cap + 1e-9:
        return INF, -1
    d = m.d
    best, pos = INF, -1
    prev = 0
    for j in range(len(r) + 1):
        nxt = r[j] if j < len(r) else 0
        ins = d[prev][u] + d[u][nxt] - d[prev][nxt]
        if ins < best and m.shift_ok(km + ins, len(r) + 1):
            best, pos = ins, j
        prev = nxt
    return best, pos


def _insert(
    m: Model,
    routes: Routes,
    pending: list[int],
    rng: np.random.Generator,
    regret: bool = False,
    noise: float = 0.0,
) -> Routes | None:
    routes = [list(r) for r in routes]
    km = [m.route_km(r) for r in routes]
    load = [m.route_load(r) for r in routes]
    pending = list(pending)
    max_routes = m.n_trucks if m.n_trucks is not None else 10**9
    # cache[u][k] = (extra km, position) for customer u in route k
    cache = {
        u: [_best_in_route(m, r, km[k], load[k], u) for k, r in enumerate(routes)] for u in pending
    }
    scale = noise * max(max(row) for row in m.d) if noise else 0.0

    while pending:
        choice = None  # (key, u, route index, position)
        for u in pending:
            options = cache[u]
            if noise:
                costs = [c + scale * rng.uniform(-1, 1) if c < INF else INF for c, _ in options]
            else:
                costs = [c for c, _ in options]
            order = sorted(range(len(options)), key=lambda k: costs[k])
            if not order or costs[order[0]] == INF:
                # No feasible spot. Price a brand new route if one is allowed.
                if len(routes) < max_routes:
                    solo = m.d[0][u] + m.d[u][0]
                    if m.shift_ok(solo, 1) and m.q[u] <= m.cap + 1e-9:
                        key = (-INF,) if regret else (solo,)
                        cand = (key, u, -1, 0)
                        if choice is None or cand[0] < choice[0]:
                            choice = cand
                        continue
                return None
            best_k = order[0]
            if regret:
                second = costs[order[1]] if len(order) > 1 else INF
                r = second - costs[best_k]
                # Larger regret first; INF regret (only one option) is most urgent.
                key = (-r if r < INF else -1e18, costs[best_k])
            else:
                key = (costs[best_k],)
            cand = (key, u, best_k, options[best_k][1])
            if choice is None or cand[0] < choice[0]:
                choice = cand
        _, u, k, pos = choice
        pending.remove(u)
        del cache[u]
        if k == -1:
            routes.append([u])
            km.append(m.d[0][u] + m.d[u][0])
            load.append(m.q[u])
            for v in pending:
                cache[v].append(_best_in_route(m, routes[-1], km[-1], load[-1], v))
        else:
            routes[k].insert(pos, u)
            km[k] = m.route_km(routes[k])
            load[k] += m.q[u]
            for v in pending:
                cache[v][k] = _best_in_route(m, routes[k], km[k], load[k], v)
    return routes


def greedy_repair(m: Model, routes: Routes, pending: list[int], rng: np.random.Generator):
    return _insert(m, routes, pending, rng)


def regret_repair(m: Model, routes: Routes, pending: list[int], rng: np.random.Generator):
    return _insert(m, routes, pending, rng, regret=True)


def noisy_greedy_repair(m: Model, routes: Routes, pending: list[int], rng: np.random.Generator):
    return _insert(m, routes, pending, rng, noise=0.025)


REPAIR = {
    "greedy": greedy_repair,
    "regret2": regret_repair,
    "greedy_noise": noisy_greedy_repair,
}
