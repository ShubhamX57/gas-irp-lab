"""A fast, flat view of an instance for the inner loops of the solvers.

Looking up numpy arrays one number at a time is slow in pure Python.
So we copy the distance matrix into plain Python lists once, and keep the
truck limits as plain floats. Every heuristic works on this object.
"""

from __future__ import annotations

import math

from gas_irp_lab.instance import Instance

EPS = 1e-9


class Model:
    def __init__(self, inst: Instance):
        self.inst = inst
        self.n = inst.n
        self.d: list[list[float]] = inst.dist.tolist()
        self.q: list[float] = inst.demands.tolist()
        self.cap = float(inst.fleet.capacity)
        self.speed = float(inst.fleet.speed_kmh)
        self.service = float(inst.fleet.service_time_hours)
        self.shift = float(inst.fleet.max_shift_hours)
        self.has_shift = not math.isinf(self.shift)
        self.n_trucks = inst.fleet.n_trucks

    # --- route measures ----------------------------------------------------
    def route_km(self, r: list[int]) -> float:
        if not r:
            return 0.0
        d = self.d
        km = d[0][r[0]] + d[r[-1]][0]
        for a, b in zip(r[:-1], r[1:]):
            km += d[a][b]
        return km

    def route_load(self, r: list[int]) -> float:
        q = self.q
        return sum(q[c] for c in r)

    def hours(self, km: float, stops: int) -> float:
        return km / self.speed + stops * self.service

    def shift_ok(self, km: float, stops: int) -> bool:
        return (not self.has_shift) or self.hours(km, stops) <= self.shift + 1e-6

    def cost(self, routes: list[list[int]]) -> float:
        return sum(self.route_km(r) for r in routes)

    def route_feasible(self, r: list[int]) -> bool:
        return self.route_load(r) <= self.cap + 1e-6 and self.shift_ok(self.route_km(r), len(r))
