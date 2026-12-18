"""Synthetic gas network generator.

We cannot use real customer data, so we make our own. The goal is data
that looks like a bulk gas round, not data that is "realistic" in every
detail. Everything is driven by one seed, so the same seed always gives
the same network.

The choices, in plain words:

* Map: a 150 km by 150 km square with the depot in the middle. Most
  customers sit in a few clusters (think industrial estates or towns).
  The rest are spread out at random (farms, hospitals, remote sites).
* Tanks: a few standard sizes between 2 and 12 tonnes. Small tanks are
  more common.
* Usage: each site uses between 4% and 12% of its tank per day on average,
  so a full tank lasts roughly 8 to 25 days. Day to day usage varies
  around that mean (normal noise, never below zero).
* Profiles: "steady" sites use gas every day. "weekday" sites (like a
  factory that shuts at weekends) use only 30% of their normal amount on
  Saturday and Sunday.
* Safety level: 15% of the tank. Falling to it counts as a stockout.
* Fleet: tankers that carry 20 tonnes, drive at 60 km/h, spend 30 minutes
  at each stop and may work at most a 10 hour shift.

For the plain daily routing problem (CVRP) we set each customer's demand
to "fill the tank to full from today's level". The multi-day problem
(stage 7) decides demands itself.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from gas_irp_lab.instance import Customer, Fleet, Instance
from gas_irp_lab.seeding import make_rng

MAP_SIZE_KM = 150.0
TANK_SIZES_T = np.array([2.0, 3.0, 5.0, 8.0, 12.0])
TANK_PROBS = np.array([0.25, 0.25, 0.25, 0.15, 0.10])
SAFETY_FRACTION = 0.15
WEEKEND_FACTOR = 0.3

TRUCK_CAPACITY_T = 20.0
TRUCK_SPEED_KMH = 60.0
SERVICE_TIME_H = 0.5
MAX_SHIFT_H = 10.0


def generate(n_customers: int, seed: int, name: str | None = None) -> Instance:
    """Make one synthetic gas network with n_customers sites."""
    if n_customers < 1:
        raise ValueError("need at least one customer")
    rng = make_rng(seed)
    depot = (MAP_SIZE_KM / 2, MAP_SIZE_KM / 2)

    # --- Locations: clusters plus scattered sites -----------------------
    n_clusters = int(rng.integers(3, 6))
    centres = rng.uniform(15, MAP_SIZE_KM - 15, size=(n_clusters, 2))
    in_cluster = rng.random(n_customers) < 0.6
    which = rng.integers(0, n_clusters, size=n_customers)
    clustered = centres[which] + rng.normal(0, 8.0, size=(n_customers, 2))
    scattered = rng.uniform(0, MAP_SIZE_KM, size=(n_customers, 2))
    xy = np.where(in_cluster[:, None], clustered, scattered)
    xy = np.clip(xy, 0, MAP_SIZE_KM)

    # --- Tanks and usage ------------------------------------------------
    caps = rng.choice(TANK_SIZES_T, size=n_customers, p=TANK_PROBS)
    usage_frac = rng.uniform(0.04, 0.12, size=n_customers)
    cv = rng.uniform(0.10, 0.35, size=n_customers)  # spread as a share of the mean
    weekday = rng.random(n_customers) < 0.3
    start_frac = rng.uniform(0.25, 0.90, size=n_customers)

    customers = []
    for i in range(n_customers):
        cap = float(caps[i])
        mean = round(cap * usage_frac[i], 3)
        level = round(cap * start_frac[i], 2)
        customers.append(
            Customer(
                id=i + 1,
                x=round(float(xy[i, 0]), 2),
                y=round(float(xy[i, 1]), 2),
                demand=round(cap - level, 2),
                tank_capacity=cap,
                level=level,
                mean_usage=mean,
                usage_std=round(mean * cv[i], 3),
                safety_level=round(cap * SAFETY_FRACTION, 2),
                profile="weekday" if weekday[i] else "steady",
            )
        )

    # Enough trucks to deliver everything on one day, with some slack.
    total = sum(c.demand for c in customers)
    n_trucks = math.ceil(1.5 * total / TRUCK_CAPACITY_T) + 1
    fleet = Fleet(
        capacity=TRUCK_CAPACITY_T,
        n_trucks=n_trucks,
        max_shift_hours=MAX_SHIFT_H,
        speed_kmh=TRUCK_SPEED_KMH,
        service_time_hours=SERVICE_TIME_H,
    )
    return Instance(
        name=name or f"gas-n{n_customers}-s{seed}",
        depot=depot,
        customers=customers,
        fleet=fleet,
        kind="gas",
        round_distances=False,
        seed=seed,
        meta={"generator": "gas_irp_lab.generator", "weekend_factor": WEEKEND_FACTOR},
    )


def usage_multiplier(profile: str | None, day: int) -> float:
    """How much of the normal daily usage a site uses on a given day.

    Day 0 is a Monday, so days 5 and 6 of each week are the weekend.
    """
    if profile == "weekday" and day % 7 in (5, 6):
        return WEEKEND_FACTOR
    return 1.0


# ----------------------------------------------------------------------
# Benchmark sets
# ----------------------------------------------------------------------
# Each set has a fixed list of seeds, so the files are always the same.
BENCHMARK_SETS: dict[str, dict] = {
    "tiny": {"n": 8, "seeds": [801, 802, 803]},  # small enough for the exact MILP
    "small": {"n": 20, "seeds": [2001, 2002, 2003]},
    "medium": {"n": 50, "seeds": [5001, 5002, 5003]},
    "large": {"n": 100, "seeds": [10001, 10002, 10003]},
}


def benchmark_instances(set_name: str) -> list[Instance]:
    spec = BENCHMARK_SETS[set_name]
    return [
        generate(spec["n"], seed, name=f"gas-{set_name}-n{spec['n']}-{k:02d}")
        for k, seed in enumerate(spec["seeds"], start=1)
    ]


def write_benchmarks(out_dir: str | Path) -> list[Path]:
    """Write every benchmark set to out_dir as JSON. Returns the paths."""
    out = Path(out_dir)
    paths = []
    for set_name in BENCHMARK_SETS:
        for inst in benchmark_instances(set_name):
            p = out / set_name / f"{inst.name}.json"
            inst.save(p)
            paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic gas networks.")
    ap.add_argument("--out", default="data/generated", help="output folder")
    ap.add_argument("--n", type=int, help="make one instance with this many customers")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.n:
        inst = generate(args.n, args.seed)
        path = Path(args.out) / f"{inst.name}.json"
        inst.save(path)
        print(f"wrote {path}")
    else:
        for p in write_benchmarks(args.out):
            print(f"wrote {p}")


if __name__ == "__main__":
    main()
