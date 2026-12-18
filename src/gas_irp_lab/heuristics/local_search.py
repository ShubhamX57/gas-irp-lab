"""Local search: improve a plan with small changes.

Local search takes a plan and tries small edits ("moves"). If an edit
makes the plan shorter and keeps it feasible, we keep it. We repeat until
no edit helps. The result is a "local optimum": no single small edit can
improve it, even though a very different plan might be better.

Moves in this file:

* 2-opt (inside one route): take a stretch of the route and drive it in
  reverse. This removes places where the route crosses itself.
* relocate: take one customer out of its route and put it somewhere
  else, in the same route or another one.
* swap: exchange two customers that are on different routes.
* 2-opt* (between two routes): cut two routes in two and swap their
  tails. Good for untangling routes that cross each other.

The baseline in stage 3 uses 2-opt and relocate. Swap and 2-opt* are
used by the metaheuristics and the hyper-heuristic later.

Every move checks capacity and shift length before it is accepted, so
local search never turns a feasible plan into an infeasible one.
"""

from __future__ import annotations

from collections.abc import Callable

from gas_irp_lab.heuristics.model import Model

IMPROVE = -1e-7  # a move must save at least this much to count


class State:
    """Routes plus cached distance and load for each route."""

    def __init__(self, m: Model, routes: list[list[int]]):
        self.m = m
        self.routes = [list(r) for r in routes if r]
        self.km = [m.route_km(r) for r in self.routes]
        self.load = [m.route_load(r) for r in self.routes]

    @property
    def cost(self) -> float:
        return sum(self.km)

    def refresh(self, k: int) -> None:
        self.km[k] = self.m.route_km(self.routes[k])
        self.load[k] = self.m.route_load(self.routes[k])

    def drop_empty(self) -> None:
        keep = [k for k, r in enumerate(self.routes) if r]
        self.routes = [self.routes[k] for k in keep]
        self.km = [self.km[k] for k in keep]
        self.load = [self.load[k] for k in keep]

    def copy_routes(self) -> list[list[int]]:
        return [list(r) for r in self.routes]


# ----------------------------------------------------------------------
# 2-opt inside each route
# ----------------------------------------------------------------------
def two_opt(s: State) -> bool:
    """Apply the best 2-opt move in each route. True if anything improved."""
    d = s.m.d
    improved = False
    for k, r in enumerate(s.routes):
        if len(r) < 3:
            continue
        p = [0, *r, 0]
        best, bi, bj = IMPROVE, -1, -1
        for i in range(1, len(p) - 2):
            a, b = p[i - 1], p[i]
            dab = d[a][b]
            for j in range(i + 1, len(p) - 1):
                c, e = p[j], p[j + 1]
                delta = d[a][c] + d[b][e] - dab - d[c][e]
                if delta < best:
                    best, bi, bj = delta, i, j
        if bi > 0:
            p[bi : bj + 1] = p[bi : bj + 1][::-1]
            s.routes[k] = p[1:-1]
            s.km[k] += best
            improved = True
    return improved


# ----------------------------------------------------------------------
# relocate one customer
# ----------------------------------------------------------------------
def relocate(s: State) -> bool:
    """Find the best single relocate move and apply it."""
    m, d, q = s.m, s.m.d, s.m.q
    best = IMPROVE
    move = None
    for ka, ra in enumerate(s.routes):
        pa = [0, *ra, 0]
        for i in range(1, len(pa) - 1):
            u, prev, nxt = pa[i], pa[i - 1], pa[i + 1]
            gain = d[prev][u] + d[u][nxt] - d[prev][nxt]
            for kb, rb in enumerate(s.routes):
                if kb == ka:
                    pb = pa[:i] + pa[i + 1 :]
                    stops = len(ra)
                    base_km = s.km[ka] - gain
                else:
                    if s.load[kb] + q[u] > m.cap + 1e-9:
                        continue
                    pb = [0, *rb, 0]
                    stops = len(rb) + 1
                    base_km = s.km[kb]
                for j in range(len(pb) - 1):
                    x, y = pb[j], pb[j + 1]
                    if kb == ka and j == i - 1:
                        continue  # same place it came from
                    ins = d[x][u] + d[u][y] - d[x][y]
                    delta = ins - gain
                    if delta >= best:
                        continue
                    if not m.shift_ok(base_km + ins, stops):
                        continue
                    best, move = delta, (ka, i - 1, kb, j)
    if move is None:
        return False
    ka, i, kb, j = move
    u = s.routes[ka].pop(i)
    s.routes[kb].insert(j, u)
    s.refresh(ka)
    if kb != ka:
        s.refresh(kb)
    s.drop_empty()
    return True


# ----------------------------------------------------------------------
# swap two customers on different routes
# ----------------------------------------------------------------------
def swap(s: State) -> bool:
    m, d, q = s.m, s.m.d, s.m.q
    best, move = IMPROVE, None
    R = s.routes
    for ka in range(len(R)):
        pa = [0, *R[ka], 0]
        for kb in range(ka + 1, len(R)):
            pb = [0, *R[kb], 0]
            for i in range(1, len(pa) - 1):
                u, ua, ub = pa[i], pa[i - 1], pa[i + 1]
                du = d[ua][u] + d[u][ub]
                for j in range(1, len(pb) - 1):
                    v, va, vb = pb[j], pb[j - 1], pb[j + 1]
                    la = s.load[ka] - q[u] + q[v]
                    lb = s.load[kb] - q[v] + q[u]
                    if la > m.cap + 1e-9 or lb > m.cap + 1e-9:
                        continue
                    da = d[ua][v] + d[v][ub] - du
                    db = d[va][u] + d[u][vb] - d[va][v] - d[v][vb]
                    delta = da + db
                    if delta >= best:
                        continue
                    if not (
                        m.shift_ok(s.km[ka] + da, len(R[ka]))
                        and m.shift_ok(s.km[kb] + db, len(R[kb]))
                    ):
                        continue
                    best, move = delta, (ka, i - 1, kb, j - 1)
    if move is None:
        return False
    ka, i, kb, j = move
    R[ka][i], R[kb][j] = R[kb][j], R[ka][i]
    s.refresh(ka)
    s.refresh(kb)
    return True


# ----------------------------------------------------------------------
# 2-opt*: exchange the tails of two routes
# ----------------------------------------------------------------------
def two_opt_star(s: State) -> bool:
    m, d, q = s.m, s.m.d, s.m.q
    best, move = IMPROVE, None
    R = s.routes
    for ka in range(len(R)):
        a = R[ka]
        pre_a = [0.0]
        for c in a:
            pre_a.append(pre_a[-1] + q[c])
        # prefix distance from depot along a
        da_pre = [0.0]
        prev = 0
        for c in a:
            da_pre.append(da_pre[-1] + d[prev][c])
            prev = c
        for kb in range(ka + 1, len(R)):
            b = R[kb]
            pre_b = [0.0]
            for c in b:
                pre_b.append(pre_b[-1] + q[c])
            db_pre = [0.0]
            prev = 0
            for c in b:
                db_pre.append(db_pre[-1] + d[prev][c])
                prev = c
            # cut a after position i (keep a[:i]), b after j (keep b[:j])
            for i in range(len(a) + 1):
                x = a[i - 1] if i > 0 else 0
                x2 = a[i] if i < len(a) else 0
                for j in range(len(b) + 1):
                    if (i == 0 and j == 0) or (i == len(a) and j == len(b)):
                        continue
                    y = b[j - 1] if j > 0 else 0
                    y2 = b[j] if j < len(b) else 0
                    delta = d[x][y2] + d[y][x2] - d[x][x2] - d[y][y2]
                    if delta >= best:
                        continue
                    la = pre_a[i] + (s.load[kb] - pre_b[j])
                    lb = pre_b[j] + (s.load[ka] - pre_a[i])
                    if la > m.cap + 1e-9 or lb > m.cap + 1e-9:
                        continue
                    # new route A = a[:i] + b[j:]
                    tail_b = s.km[kb] - db_pre[j] - d[y][y2]
                    tail_a = s.km[ka] - da_pre[i] - d[x][x2]
                    km_a = da_pre[i] + d[x][y2] + tail_b
                    km_b = db_pre[j] + d[y][x2] + tail_a
                    if not (m.shift_ok(km_a, i + len(b) - j) and m.shift_ok(km_b, j + len(a) - i)):
                        continue
                    best, move = delta, (ka, i, kb, j)
    if move is None:
        return False
    ka, i, kb, j = move
    a, b = R[ka], R[kb]
    R[ka], R[kb] = a[:i] + b[j:], b[:j] + a[i:]
    s.refresh(ka)
    s.refresh(kb)
    s.drop_empty()
    return True


OPERATORS: dict[str, Callable[[State], bool]] = {
    "two_opt": two_opt,
    "relocate": relocate,
    "swap": swap,
    "two_opt_star": two_opt_star,
}


def local_search(
    m: Model,
    routes: list[list[int]],
    operators: tuple[str, ...] = ("two_opt", "relocate"),
    max_rounds: int = 10_000,
) -> list[list[int]]:
    """Apply the operators in turn until none of them can improve the plan.

    This is "variable neighbourhood descent": when one operator gets
    stuck, try the next one. Whenever any operator improves, go back to
    the first one.
    """
    s = State(m, routes)
    ops = [OPERATORS[o] for o in operators]
    k = 0
    rounds = 0
    while k < len(ops) and rounds < max_rounds:
        rounds += 1
        if ops[k](s):
            k = 0
        else:
            k += 1
    return s.copy_routes()
