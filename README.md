# Agent-Based Dynamic Tariff Optimization for EV Charging Networks — v2.0.0

A research simulation for forecasting charge-point utilization and comparing
time-of-use tariff scenarios. The four original notebooks, PDF report, plots,
metrics and large Git LFS assets remain intact.

## What changed
The original notebooks preprocess historical charging-network data, train RF and
XGBoost, apply a ₹12 / ₹15 / ₹18 rule to stored utilization forecasts, and simulate
demand response with assumed price elasticity. They are retained as the original
research artifacts, not executed automatically.

The new standard-library evaluator `evaluate_v2.py`:

- checks the original stored forecast at timestamp t against **observed** utilization
  at the next timestamp of the same grid;
- compares stored forecast MAE/RMSE to a simple persistence baseline;
- refuses unsorted or duplicate data, skips mismatched targets and time gaps;
- evaluates elasticity assumptions of 0, -0.2, -0.4, -0.8, caps implied occupancy at
  physical capacity, and reports revenue, congestion and waiting-time **proxies**;
- performs no live billing, station control, data uploads, training or API calls.

The old pricing notebook applied next-step predictions to current-step volume in
its simulation. The new evaluator pairs both forecast and downstream simulation
with the next observed row. It is still a counterfactual simulation, not an
estimate of cause and effect.

## Run
Requires Python 3.10+ (standard library only).

```sh
python -m unittest discover -s tests -v
python evaluate_v2.py --demo
git lfs install
git lfs pull --include="predictions.csv"
python evaluate_v2.py --input predictions.csv --output local-evaluation.json
```

Expected input schema: integer `timestamp`, `grid_id`, positive charger `count`,
nonnegative `volume`, `utilization_rate`, `predicted_utilization_t1` and
`target_utilization_t1` (0–100). Ordered by timestamp and grid; the default
unit step represents one original 5-minute sample index. The original notebook
preprocessing still requires its separate raw inputs; v2 does not invent these.
Model training/evaluation data provenance and a fresh holdout remain necessary.

## Measured v2 re-evaluation

The original LFS predictions CSV was retrieved and read locally. This branch
does not reproduce or add raw source data, trained model binaries, or credentials.
Ten synthetic automated tests passed. The historical run evaluated **412,243
aligned next-step pairs** across **247 grids** from 412,490 rows (one terminal
observation per grid has no following row; no timestamp gaps or target mismatches
among evaluated pairs). See [evaluation-v2.json](evaluation-v2.json) for all
aggregate results.

| Method | MAE (percentage points) | RMSE (percentage points) |
|---|---:|---:|
| Stored notebook forecasts | 0.6792 | 1.5228 |
| Persistence (current utilization) | 0.4718 | 1.4982 |

The simple baseline outperformed the stored forecast on this particular
historical subset. This is an honest comparison, not retraining, independent
holdout certification, or a reason to claim XGBoost superiority.

With elasticity -0.4, the time-aligned scenario showed a **-2.43% revenue proxy
change**, 41.39% fewer congestion events and 86.68% lower waiting proxy. No
actual station behavior, customer response, revenue or waiting times were
measured, and the underlying volume unit cannot be assumed to be kWh.
Metrics depend on price/elasticity assumptions; the policy is not deployed.
For real implementation, confirm dataset licensing/unit provenance, run fresh
time-split validation against baseline, estimate actual price elasticity, and
review consumer and operational constraints before any live pricing decisions.
