"""Run the stage 3 baseline heuristics on every benchmark instance.

Run:  python scripts/run_baselines.py
Writes results/baselines.csv. These methods have no randomness, so one
run per instance is enough. The full experiment with many seeds is in
stage 8.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

from gas_irp_lab.cvrplib import load_all_bundled
from gas_irp_lab.generator import BENCHMARK_SETS, benchmark_instances
from gas_irp_lab.plotting import plot_routes
from gas_irp_lab.solvers import solve

METHODS = ["nn", "cw", "nn_ls", "cw_ls"]


def main() -> None:
    insts = [i for s in BENCHMARK_SETS for i in benchmark_instances(s)] + load_all_bundled()
    rows = []
    for inst in insts:
        for method in METHODS:
            r = solve(inst, method)
            gap = r.gap_pct(inst.best_known)
            rows.append(
                {
                    "instance": inst.name,
                    "method": method,
                    "cost": round(r.cost, 2),
                    "feasible": r.feasible,
                    "routes": r.n_routes,
                    "gap_pct": "" if gap is None else round(gap, 2),
                    "runtime_s": round(r.runtime_s, 4),
                }
            )
    out = Path("results")
    out.mkdir(exist_ok=True)
    with open(out / "baselines.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'instance':<20}" + "".join(f"{m:>16}" for m in METHODS))
    for inst in insts:
        cells = []
        for m in METHODS:
            r = next(x for x in rows if x["instance"] == inst.name and x["method"] == m)
            text = f"{r['cost']:.0f}"
            if r["gap_pct"] != "":
                text += f" ({r['gap_pct']:.1f}%)"
            cells.append(f"{text:>16}")
        print(f"{inst.name:<20}" + "".join(cells))
    print("(percent = gap to best known solution, CVRPLIB instances only)")
    print(f"all feasible: {all(r['feasible'] for r in rows)}")
    print(f"wrote {out / 'baselines.csv'}")

    # Side by side maps: nearest neighbour vs Clarke-Wright + local search.
    inst = benchmark_instances("medium")[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax, method in zip(axes, ("nn", "cw_ls")):
        r = solve(inst, method)
        plot_routes(inst, r.routes, ax, f"{method}: {r.cost:.0f} km, {r.n_routes} trucks")
    fig.suptitle(inst.name)
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "baseline_routes.png", dpi=110)
    print(f"wrote {out / 'figures' / 'baseline_routes.png'}")


if __name__ == "__main__":
    main()
