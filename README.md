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

To be written.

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
