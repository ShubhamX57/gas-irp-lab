"""Construction heuristics: build a first plan from nothing.

Both methods are greedy. They make the choice that looks best right now
and never go back. They are fast and give a decent starting point. Later
methods (local search, simulated annealing, ALNS) improve on them.
"""

from __future__ import annotations

from gas_irp_lab.heuristics.model import Model


def nearest_neighbour(m: Model, customers: list[int] | None = None) -> list[list[int]]:
    """Nearest neighbour.

    In plain words: a truck leaves the depot and always drives to the
    closest customer it can still serve. "Can still serve" means the
    customer's demand fits in what is left on the truck, and the truck can
    still get back to the depot before its shift ends. When no customer
    fits, the truck goes home and a new truck starts.

    It is quick but short sighted. It often leaves far-away customers to
    the end, which then need long trips.
    """
    d, q = m.d, m.q
    todo = set(range(1, m.n + 1) if customers is None else customers)
    routes: list[list[int]] = []
    while todo:
        route: list[int] = []
        load, km, here = 0.0, 0.0, 0
        while True:
            best, best_d = None, float("inf")
            for c in todo:
                if load + q[c] > m.cap + 1e-9:
                    continue
                new_km = km + d[here][c] + d[c][0]
                if not m.shift_ok(new_km, len(route) + 1):
                    continue
                # Ties are broken by the lower customer number, so runs repeat.
                if d[here][c] < best_d or (d[here][c] == best_d and c < best):
                    best, best_d = c, d[here][c]
            if best is None:
                break
            route.append(best)
            todo.remove(best)
            load += q[best]
            km += d[here][best]
            here = best
        if not route:
            # A customer that cannot be served even alone. The checker
            # will flag it; we still give it its own truck.
            c = min(todo)
            route = [c]
            todo.remove(c)
        routes.append(route)
    return routes


def clarke_wright(
    m: Model, customers: list[int] | None = None, lam: float = 1.0
) -> list[list[int]]:
    """Clarke-Wright savings (1964), parallel version.

    In plain words: start with one truck per customer (depot, customer,
    depot). That is wasteful. Now look at every pair of customers i and j.
    If one truck served both, going depot, i, j, depot, we would save
    d(0,i) + d(0,j) - d(i,j) compared with two separate trips. This is the
    "saving". Sort all pairs from biggest saving to smallest and join
    routes in that order, as long as:

    * i is at the end of one route and j at the start of another,
    * the joined route still fits in one truck,
    * the joined route still fits in one shift.

    `lam` (lambda) is a common tweak. Values above 1 make the method care
    more about how close i and j are to each other.
    """
    d, q = m.d, m.q
    nodes = sorted(range(1, m.n + 1) if customers is None else customers)
    route_of: dict[int, int] = {}
    routes: dict[int, list[int]] = {}
    load: dict[int, float] = {}
    km: dict[int, float] = {}
    for c in nodes:
        routes[c] = [c]
        route_of[c] = c
        load[c] = q[c]
        km[c] = d[0][c] + d[c][0]

    savings = []
    for a, i in enumerate(nodes):
        for j in nodes[a + 1 :]:
            s = d[0][i] + d[0][j] - lam * d[i][j]
            if s > 0:
                savings.append((s, i, j))
    # Biggest saving first. Ties broken by customer numbers so runs repeat.
    savings.sort(key=lambda t: (-t[0], t[1], t[2]))

    for _, i, j in savings:
        ri, rj = route_of[i], route_of[j]
        if ri == rj:
            continue
        a, b = routes[ri], routes[rj]
        # Orient both routes so that i is the last stop of a and j the first of b.
        if a[-1] == i:
            pass
        elif a[0] == i:
            a = a[::-1]
        else:
            continue
        if b[0] == j:
            pass
        elif b[-1] == j:
            b = b[::-1]
        else:
            continue
        new_load = load[ri] + load[rj]
        if new_load > m.cap + 1e-9:
            continue
        new_km = km[ri] + km[rj] - d[i][0] - d[0][j] + d[i][j]
        if not m.shift_ok(new_km, len(a) + len(b)):
            continue
        merged = a + b
        routes[ri] = merged
        load[ri] = new_load
        km[ri] = new_km
        del routes[rj], load[rj], km[rj]
        for c in b:
            route_of[c] = ri

    return [routes[k] for k in sorted(routes)]
