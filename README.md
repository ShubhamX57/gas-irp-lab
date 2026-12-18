# gas-irp-lab

Inventory routing and logistics decision support, inspired by industrial gas delivery.

> Work in progress. This README is a skeleton. Sections are filled in as each stage is built.

## The problem

A depot sends trucks to refill gas tanks at customer sites. Each tank has a capacity,
a current level, a daily usage that varies, and a safety level it must never fall to.
Each day a planner decides who to refill, how much, and the truck routes. The goal is
short total distance and no stockouts.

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
