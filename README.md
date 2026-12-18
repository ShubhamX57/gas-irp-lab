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

### Metaheuristics (written from scratch)

* **Simulated annealing (SA).** Make one random small change at a time. Always keep
  improvements. Sometimes keep a worse plan, with a chance that shrinks as the
  "temperature" falls. This lets the search escape dead ends early on and settle later.
  Moves try to put a customer next to one of its 10 nearest neighbours.
* **Adaptive large neighbourhood search (ALNS).** Remove a group of customers (random,
  worst placed, close together, or a whole route) and put them back (greedy, regret-2,
  or greedy with noise). Operators that lead to good plans earn points and get picked
  more often.
* Both stop after a fixed number of steps, so a seed gives the same answer on any
  computer. Both add a large penalty for using more trucks than the fleet has.
* Start temperatures were picked in a small pilot (`scripts/pilot_parameters.py`) on two
  extra instances that are not in any benchmark set.

```bash
python scripts/run_metaheuristics.py   # quick 3-seed look, convergence and weight plots
```

![convergence](results/figures/convergence.png)
![alns weights](results/figures/alns_weights.png)

### Selection hyper-heuristic

A hyper-heuristic does not route trucks itself. It picks which tool (low-level heuristic)
to use next from a toolbox of 8: four ruin-and-recreate pairs and four local search
moves. Three versions share the same tools, acceptance rule and step budget:

* `hh_rl` learns with a simple bandit rule: keep a score per tool, update it after each
  use (`Q = Q + 0.1 * (reward - Q)`), usually pick the best scored tool, and pick at random
  10% of the time.
* `hh_random` picks a tool at random every time (fixed choice).
* `hh_cycle` uses the tools in a fixed order (fixed choice).

```bash
python scripts/run_hyperheuristic.py
```

![hh choices](results/figures/hh_choices.png)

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
