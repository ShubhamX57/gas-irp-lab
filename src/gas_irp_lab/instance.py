"""The data model for one problem instance.

An instance is a depot, a list of customers and a fleet of trucks.

The same class covers two cases:

* A gas network (our synthetic data). Each customer has a tank with a
  capacity, a current level, a mean daily usage, a usage spread and a
  safety level. The "demand" field is how much we plan to deliver today.
* A classic CVRP benchmark (from CVRPLIB). Customers only have a demand.
  The tank fields are left empty.

Node 0 is always the depot. Customers are nodes 1..n. All solvers work on
the distance matrix and the demand array, so they do not care which case
they are solving.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np


@dataclass
class Customer:
    id: int
    x: float
    y: float
    demand: float = 0.0
    # Tank fields. None for plain CVRP instances.
    tank_capacity: float | None = None
    level: float | None = None
    mean_usage: float | None = None
    usage_std: float | None = None
    safety_level: float | None = None
    profile: str | None = None  # "steady" or "weekday"


@dataclass
class Fleet:
    capacity: float
    n_trucks: int | None = None  # None means "as many as needed"
    max_shift_hours: float = math.inf
    speed_kmh: float = 1.0
    service_time_hours: float = 0.0


@dataclass
class Instance:
    name: str
    depot: tuple[float, float]
    customers: list[Customer]
    fleet: Fleet
    kind: str = "gas"  # "gas" or "cvrp"
    round_distances: bool = False
    seed: int | None = None
    best_known: float | None = None
    # Only for CVRPLIB files that give a matrix instead of coordinates.
    explicit_dist: list[list[float]] | None = None
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Arrays used by the solvers
    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        """Number of customers (the depot is not counted)."""
        return len(self.customers)

    @property
    def coords(self) -> np.ndarray:
        pts = [self.depot] + [(c.x, c.y) for c in self.customers]
        return np.asarray(pts, dtype=float)

    @property
    def demands(self) -> np.ndarray:
        return np.asarray([0.0] + [c.demand for c in self.customers], dtype=float)

    @property
    def dist(self) -> np.ndarray:
        """Distance matrix, cached after the first call."""
        cached = self.__dict__.get("_dist")
        if cached is not None:
            return cached
        if self.explicit_dist is not None:
            d = np.asarray(self.explicit_dist, dtype=float)
        else:
            xy = self.coords
            diff = xy[:, None, :] - xy[None, :, :]
            d = np.sqrt((diff**2).sum(axis=2))
            if self.round_distances:
                # TSPLIB rule: round to the nearest whole number.
                d = np.floor(d + 0.5)
        self.__dict__["_dist"] = d
        return d

    def route_hours(self, route: list[int]) -> float:
        """Shift length of one route: driving time plus time at each stop."""
        if not route:
            return 0.0
        d = self.dist
        path = [0, *route, 0]
        km = sum(d[a, b] for a, b in zip(path[:-1], path[1:], strict=True))
        return km / self.fleet.speed_kmh + len(route) * self.fleet.service_time_hours

    # ------------------------------------------------------------------
    # Helpers for building daily problems
    # ------------------------------------------------------------------
    def subset(self, ids: list[int], quantities: list[float], name: str | None = None) -> Instance:
        """A new instance with only some customers and new demands.

        The digital twin uses this. Each day it picks who to refill and
        how much, then hands the smaller problem to a routing solver.
        Customer ids are renumbered 1..k in the new instance. The original
        ids are kept in meta["original_ids"].
        """
        by_id = {c.id: c for c in self.customers}
        new_customers = []
        for k, (cid, q) in enumerate(zip(ids, quantities, strict=True), start=1):
            new_customers.append(replace(by_id[cid], id=k, demand=float(q)))
        explicit = None
        if self.explicit_dist is not None:
            keep = [0, *ids]
            full = np.asarray(self.explicit_dist)
            explicit = full[np.ix_(keep, keep)].tolist()
        return Instance(
            name=name or f"{self.name}-subset",
            depot=self.depot,
            customers=new_customers,
            fleet=replace(self.fleet),
            kind=self.kind,
            round_distances=self.round_distances,
            seed=self.seed,
            explicit_dist=explicit,
            meta={"original_ids": list(ids)},
        )

    # ------------------------------------------------------------------
    # JSON
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "kind": self.kind,
            "seed": self.seed,
            "round_distances": self.round_distances,
            "best_known": self.best_known,
            "depot": {"x": self.depot[0], "y": self.depot[1]},
            "fleet": _fleet_to_dict(self.fleet),
            "customers": [asdict(c) for c in self.customers],
            "meta": self.meta,
        }
        if self.explicit_dist is not None:
            d["explicit_dist"] = self.explicit_dist
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Instance:
        fleet = dict(d["fleet"])
        if fleet.get("max_shift_hours") is None:
            fleet["max_shift_hours"] = math.inf
        return cls(
            name=d["name"],
            kind=d.get("kind", "gas"),
            seed=d.get("seed"),
            round_distances=d.get("round_distances", False),
            best_known=d.get("best_known"),
            depot=(d["depot"]["x"], d["depot"]["y"]),
            fleet=Fleet(**fleet),
            customers=[Customer(**c) for c in d["customers"]],
            explicit_dist=d.get("explicit_dist"),
            meta=d.get("meta", {}),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> Instance:
        return cls.from_dict(json.loads(Path(path).read_text()))


def _fleet_to_dict(f: Fleet) -> dict:
    d = asdict(f)
    # JSON has no infinity, so "no limit" is stored as null.
    if math.isinf(d["max_shift_hours"]):
        d["max_shift_hours"] = None
    return d
