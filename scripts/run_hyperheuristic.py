"""Stage 5: learned operator choice vs. fixed operator choice.

Run:  python scripts/run_hyperheuristic.py     (about 4 minutes)
Writes results/hyperheuristic_demo.csv and results/figures/hh_choices.png

Three versions of the same hyper-heuristic. They share the same tools,
the same acceptance rule and the same number of steps. Only the way the
next tool is picked differs:
  hh_rl      learns (epsilon-greedy bandit)
  hh_random  picks uniformly at random (fixed)
  hh_cycle   fixed round-robin order
5 seeds per instance here. Stage 8 repeats this with 20 seeds and tests.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gas_irp_lab.cvrplib import load_bundled
from gas_irp_lab.generator import benchmark_instances
from gas_irp_lab.solvers import solve

METHODS = ["hh_rl", "hh_random", "hh_cycle"]
SEEDS = [1, 2, 3, 4, 5]
OUT = Path("results")


def main() -> None:
    insts = [
        benchmark_instances("medium")[0],
        benchmark_instances("large")[0],
        load_bundled("M-n101-k10"),
        load_bundled("X-n101-k25"),
    ]
    rows, keep = [], {}
    for inst in insts:
        for method in METHODS:
            costs = []
            for seed in SEEDS:
                r = solve(inst, method, seed=seed, time_limit=600)
                costs.append(r.cost)
                keep[(inst.name, method, seed)] = r
                gap = r.gap_pct(inst.best_known)
                rows.append(
                    {
                        "instance": inst.name,
                        "method": method,
                        "seed": seed,
                        "cost": round(r.cost, 2),
                        "feasible": r.feasible,
                        "gap_pct": "" if gap is None else round(gap, 2),
                        "runtime_s": round(r.runtime_s, 2),
                    }
                )
            print(
                f"{inst.name:<20} {method:<10} mean {np.mean(costs):10.1f}"
                f"  min {min(costs):10.1f}  max {max(costs):10.1f}",
                flush=True,
            )
    OUT.mkdir(exist_ok=True)
    with open(OUT / "hyperheuristic_demo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Which tool did the learner pick, over time? Share per block of 200 steps.
    r = keep[("gas-large-n100-01", "hh_rl", 1)]
    names = r.meta["llh_names"]
    ch = np.array(r.meta["choices"])
    block = 200
    nb = len(ch) // block
    share = np.array(
        [
            [np.mean(ch[b * block : (b + 1) * block] == k) for k in range(len(names))]
            for b in range(nb)
        ]
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.stackplot(np.arange(nb) * block, share.T, labels=names, alpha=0.85)
    ax.set_xlabel("step")
    ax.set_ylabel("share of picks in each block of 200 steps")
    ax.set_title("hh_rl on gas-large-n100-01 (seed 1): which tool it chose")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_xlim(0, (nb - 1) * block)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "hh_choices.png", dpi=110)
    print("wrote results/hyperheuristic_demo.csv and results/figures/hh_choices.png")


if __name__ == "__main__":
    main()
