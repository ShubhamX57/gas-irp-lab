# gas-irp-lab

Inventory routing and logistics decision support, inspired by industrial gas delivery.

> Work in progress. This README is a skeleton. Sections are filled in as each stage is built.

## The problem

A depot sends trucks to refill gas tanks at customer sites. Each tank has a capacity,
a current level, a daily usage that varies, and a safety level it must never fall to.
Each day a planner decides who to refill, how much, and the truck routes. The goal is
short total distance and no stockouts.

## Data

Two kinds of instances:

* **Synthetic gas networks** made by `gas_irp_lab.generator`. A depot in the middle of a
  150 km square, customers in clusters plus some scattered sites, tanks of 2 to 12 tonnes,
  daily usage with random noise, a safety level at 15% of each tank, and 20 tonne trucks
  with a 10 hour shift. Four benchmark sets (tiny 8, small 20, medium 50, large 100
  customers, three instances each) are saved as JSON in `data/generated/`.
* **Standard CVRP benchmarks** from CVRPLIB in `data/cvrplib/`, with best known solutions.
  A test checks that our distance code reproduces each published cost exactly.

```bash
python -m gas_irp_lab.generator          # rebuild data/generated/
python scripts/describe_instances.py     # summary table and maps
```

![instance maps](results/figures/instance_maps.png)

## Methods

### Solution checker

`gas_irp_lab.solution.check_solution` is the referee. It recomputes the cost from scratch
and checks truck capacity, shift length, fleet size, and that every customer is visited
exactly once. Every solver result goes through it.

### Baseline heuristics (written from scratch)

* **Nearest neighbour.** A truck always drives to the closest customer it can still serve.
  Fast but short sighted.
* **Clarke-Wright savings.** Start with one truck per customer, then join routes in order of
  how much distance each join saves.
* **Local search.** Small edits that are kept only if they shorten the plan: 2-opt (reverse
  part of a route) and relocate (move one customer). Swap and 2-opt* (exchange route tails)
  are also written for later stages.

```bash
python scripts/run_baselines.py   # results/baselines.csv and a route map
```

![baseline routes](results/figures/baseline_routes.png)

## Results

To be written. Every number here will come from a script you can re-run.

## Limitations

To be written.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Reproducibility

All randomness goes through `gas_irp_lab.seeding`. The default seed is 42.
