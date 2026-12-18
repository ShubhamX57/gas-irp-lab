"""Print a summary of every benchmark instance and draw a map of a few.

Run:  python scripts/describe_instances.py
Writes results/instances_summary.csv and results/figures/instance_maps.png
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gas_irp_lab.cvrplib import load_all_bundled  # noqa: E402
from gas_irp_lab.generator import BENCHMARK_SETS, benchmark_instances  # noqa: E402

OUT = Path("results")


def main() -> None:
    rows = []
    gas = [i for s in BENCHMARK_SETS for i in benchmark_instances(s)]
    for inst in gas + load_all_bundled():
        total = float(inst.demands.sum())
        rows.append(
            {
                "name": inst.name,
                "kind": inst.kind,
                "customers": inst.n,
                "truck_capacity": inst.fleet.capacity,
                "total_demand": round(total, 1),
                "min_trucks_by_load": math.ceil(total / inst.fleet.capacity),
                "fleet_size": inst.fleet.n_trucks if inst.fleet.n_trucks else "",
                "best_known": inst.best_known if inst.best_known else "",
            }
        )
    OUT.mkdir(exist_ok=True)
    with open(OUT / "instances_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    width = max(len(r["name"]) for r in rows)
    print(f"{'name':<{width}}  {'n':>4}  {'demand':>9}  {'cap':>7}  {'LB trucks':>9}  best_known")
    for r in rows:
        print(
            f"{r['name']:<{width}}  {r['customers']:>4}  {r['total_demand']:>9}  "
            f"{r['truck_capacity']:>7}  {r['min_trucks_by_load']:>9}  {r['best_known']}"
        )

    # Maps of one gas instance per size.
    picks = [benchmark_instances(s)[0] for s in ("small", "medium", "large")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
    for ax, inst in zip(axes, picks):
        xy = inst.coords
        size = [c.tank_capacity * 8 for c in inst.customers]
        ax.scatter(xy[1:, 0], xy[1:, 1], s=size, c="#3b7dd8", alpha=0.7, label="customer")
        ax.scatter(*xy[0], marker="s", s=90, c="#d8453b", label="depot")
        ax.set_title(f"{inst.name} ({inst.n} customers)")
        ax.set_xlabel("km")
        ax.set_aspect("equal")
    axes[0].set_ylabel("km")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Synthetic gas networks (marker size = tank size)")
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "instance_maps.png", dpi=120)
    print(f"wrote {OUT / 'instances_summary.csv'} and {OUT / 'figures' / 'instance_maps.png'}")


if __name__ == "__main__":
    main()
