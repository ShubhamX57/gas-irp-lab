"""Stage 4 demo: simulated annealing and ALNS on a few instances.

Run:  python scripts/run_metaheuristics.py
Takes about a minute. Writes results/metaheuristics_demo.csv and two plots:
  results/figures/convergence.png    best cost found so far vs. step
  results/figures/alns_weights.png   how ALNS learned its operator weights

This is a quick look with 3 seeds. The full study with 20 seeds and
statistical tests is stage 8 (scripts/run_experiments.py).
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gas_irp_lab.cvrplib import load_bundled
from gas_irp_lab.generator import benchmark_instances
from gas_irp_lab.solvers import solve

SEEDS = [1, 2, 3]
OUT = Path("results")


def main() -> None:
    insts = [
        load_bundled("A-n32-k5"),
        load_bundled("M-n101-k10"),
        load_bundled("X-n101-k25"),
        benchmark_instances("large")[0],
    ]
    rows, runs = [], {}
    for inst in insts:
        cw = solve(inst, "cw_ls")
        rows.append(_row(inst, cw))
        for method in ("sa", "alns"):
            for seed in SEEDS:
                r = solve(inst, method, seed=seed, time_limit=600)
                rows.append(_row(inst, r))
                runs[(inst.name, method, seed)] = r
                print(f"{inst.name:<20} {method:<5} seed {seed}: {r.cost:10.1f} {r.runtime_s:.1f}s")

    OUT.mkdir(exist_ok=True)
    with open(OUT / "metaheuristics_demo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Convergence: x axis is the share of the run, since SA takes far more
    # (cheaper) steps than ALNS.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, name in zip(axes, ("X-n101-k25", "gas-large-n100-01")):
        for method, colour in (("sa", "#3b7dd8"), ("alns", "#d8453b")):
            for seed in SEEDS:
                hist = np.array(runs[(name, method, seed)].meta["history"])
                ax.plot(
                    hist[:, 0] / hist[-1, 0],
                    hist[:, 1],
                    color=colour,
                    alpha=0.8,
                    label=method if seed == SEEDS[0] else None,
                )
        inst = next(i for i in insts if i.name == name)
        if inst.best_known:
            ax.axhline(inst.best_known, color="k", ls="--", lw=1, label="best known")
        ax.set_title(name)
        ax.set_xlabel("share of the run")
        ax.set_ylabel("best distance so far")
        ax.legend()
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "convergence.png", dpi=110)

    # ALNS operator weights over time, one run.
    meta = runs[("gas-large-n100-01", "alns", SEEDS[0])].meta
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, names in (
        (axes[0], "destroy_weight_history", list(meta["destroy_weights"])),
        (axes[1], "repair_weight_history", list(meta["repair_weights"])),
    ):
        h = np.array(meta[key])
        for k, nm in enumerate(names):
            ax.plot(np.arange(1, len(h) + 1) * 50, h[:, k], label=nm)
        ax.set_xlabel("ALNS step")
        ax.set_ylabel("weight")
        ax.set_title(key.split("_")[0] + " operators")
        ax.legend()
    fig.suptitle("ALNS operator weights, gas-large-n100-01, seed 1")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "alns_weights.png", dpi=110)
    print("wrote results/metaheuristics_demo.csv and two figures")


def _row(inst, r) -> dict:
    gap = r.gap_pct(inst.best_known)
    return {
        "instance": inst.name,
        "method": r.method,
        "seed": r.seed,
        "cost": round(r.cost, 2),
        "feasible": r.feasible,
        "trucks": r.n_routes,
        "gap_pct": "" if gap is None else round(gap, 2),
        "runtime_s": round(r.runtime_s, 2),
    }


if __name__ == "__main__":
    main()
