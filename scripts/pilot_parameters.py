"""Small pilot study used to pick the SA and ALNS start temperatures.

Run:  python scripts/pilot_parameters.py      (about 4 minutes)
Writes results/pilot_parameters.csv

To keep the main experiment fair, the pilot uses two extra instances
(seeds 77 and 78) that are NOT in any benchmark set, and seeds 11 to 13,
which the main experiment does not use.

What we saw and chose (honestly, a judgement call):
* ALNS: colder was better on both pilots. 0.002 had the lowest mean, but
  it was within 0.4% of 0.01. We chose 0.01, the middle value, because a
  very cold search can get stuck near its start on small instances.
* SA: the results were mixed (p0 = 0.1 won on one pilot, 0.3 on the
  other), so we kept the starting value p0 = 0.3.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from gas_irp_lab.generator import generate
from gas_irp_lab.heuristics import sa as sa_module
from gas_irp_lab.solvers import solve

SEEDS = [11, 12, 13]


def main() -> None:
    insts = [generate(100, 77, "pilot-a"), generate(60, 78, "pilot-b")]
    rows = []
    original = sa_module.initial_temperature
    for inst in insts:
        for worse_by in (0.05, 0.01, 0.002):
            costs = [solve(inst, "alns", seed=s, worse_by=worse_by).cost for s in SEEDS]
            rows.append(_row(inst.name, "alns", f"worse_by={worse_by}", costs))
        for p0 in (0.3, 0.1, 0.03):
            sa_module.initial_temperature = lambda m, r, g, p0=p0: original(m, r, g, p0=p0)
            try:
                costs = [solve(inst, "sa", seed=s).cost for s in SEEDS]
            finally:
                sa_module.initial_temperature = original
            rows.append(_row(inst.name, "sa", f"p0={p0}", costs))
    Path("results").mkdir(exist_ok=True)
    with open("results/pilot_parameters.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _row(name: str, method: str, setting: str, costs: list[float]) -> dict:
    print(f"{name:<8} {method:<5} {setting:<16} mean {np.mean(costs):.1f}", flush=True)
    return {
        "instance": name,
        "method": method,
        "setting": setting,
        "mean_cost": round(float(np.mean(costs)), 2),
        "costs": " ".join(f"{c:.2f}" for c in costs),
    }


if __name__ == "__main__":
    main()
