# capital-overrun-predictor

Ranks open capital projects by the risk that they finish more than 5 percent over budget.

It reads one CSV file that you prepare. It does not connect to any system. Standard library only.

## What it computes

- Estimate at completion (EAC) = spend to date / percent complete. Below 10 percent complete the ratio is too noisy, so EAC falls back to the larger of budget and spend, and the row says so.
- Schedule slip ratio = share of planned months used / share of work done. 1.0 means on pace, above 1.0 means behind.
- A logistic regression written from scratch and trained by gradient descent on completed projects. Label: final cost > budget x 1.05. Features: EAC / budget, slip ratio, change orders. Features are standardised before training.
- Training accuracy, and accuracy on held-out completed projects that the check model did not see. The holdout split is repeated 20 times (change with `--repeats`) and the average, lowest and highest accuracy are shown, because one split of a small file moves a lot with the seed: on one file of 40 completed projects, single splits gave 70 to 100 percent.
- Two simpler checks scored on the same held-out projects: always guessing the more common outcome, and the rule "EAC is above budget by more than the tolerance". The summary says whether the model is more accurate than both. In a test on synthetic portfolios the model ranked open projects no better than the EAC ratio until there were about 80 completed projects.
- For each open project: risk score, EAC overrun in money and percent, and the top reasons (the features pushing the score up most).

## Install

```
pip install -e .
```

## Use

```
capexrisk examples/projects.csv --out out
```

Writes `out/risk_ranking.csv` and `out/summary.md`, and prints the top five.

Options: `--tolerance 0.05` (overrun threshold), `--min-pct 10` (EAC guard), `--holdout 0.25`, `--seed 42`.

## Input file

Columns: `project, budget, spend_to_date, percent_complete, months_elapsed, planned_months, change_orders, final_cost`

- `percent_complete` is 0 to 100.
- `final_cost` is blank for open projects.
- For completed projects, the other columns are a mid-project snapshot and `final_cost` is filled in later. Training on the final spend itself would leak the answer.

The file in `examples/` is invented sample data (40 completed and 10 open projects).

## Tests

```
pip install pytest
pytest -q
```

## Limits

- Three features and a small sample. The score ranks projects for review; it is not a forecast of cost.
- The model needs at least 4 completed projects with both outcomes. With few rows, holdout accuracy swings a lot.
- Spend over percent complete assumes the rest of the work costs the same per unit as the work so far.
- Projects much earlier or later than the training snapshots are outside what the model has seen.

## License

Copyright (c) 2026 Krishna Singh. All rights reserved.

You may read this code and run it for your own learning and evaluation. You may not redistribute it, sell it or reuse it in other software without written permission. See [LICENSE](LICENSE).
