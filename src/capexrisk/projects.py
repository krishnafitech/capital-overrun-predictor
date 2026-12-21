"""Read the projects CSV and compute estimate at completion and schedule slip."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

COLUMNS = ["project", "budget", "spend_to_date", "percent_complete", "months_elapsed",
           "planned_months", "change_orders", "final_cost"]
FEATURES = ["eac_ratio", "slip_ratio", "change_orders"]
LABELS = {
    "eac_ratio": "spend is running ahead of progress",
    "slip_ratio": "schedule is slipping",
    "change_orders": "many change orders",
}


@dataclass
class Project:
    name: str
    budget: float
    spend: float
    pct: float
    months: float
    planned: float
    change_orders: int
    final_cost: float | None
    eac: float = 0.0
    eac_note: str = ""
    slip_ratio: float = 1.0

    @property
    def is_open(self) -> bool:
        return self.final_cost is None

    def features(self) -> list[float]:
        return [self.eac / self.budget, self.slip_ratio, float(self.change_orders)]


def estimate_at_completion(budget: float, spend: float, pct: float, min_pct: float = 10.0) -> tuple[float, str]:
    """Spend divided by percent complete. Below min_pct the ratio is too noisy,
    so fall back to the larger of budget and spend so far."""
    if pct >= min_pct:
        return spend / (pct / 100.0), ""
    return max(budget, spend), f"under {min_pct:g}% complete, EAC uses budget"


def slip_ratio(months: float, planned: float, pct: float, min_pct: float = 10.0) -> float:
    """Share of planned time used divided by share of work done. 1.0 means on pace."""
    if planned <= 0:
        return 1.0
    time_used = months / planned
    if pct < min_pct:
        return max(1.0, time_used / (min_pct / 100.0))
    return time_used / (pct / 100.0)


def parse_rows(rows: list[dict], min_pct: float = 10.0) -> tuple[list[Project], list[str]]:
    projects: list[Project] = []
    errors: list[str] = []
    if rows:
        missing = [c for c in COLUMNS if c not in rows[0]]
        if missing:
            return [], [f"missing columns: {', '.join(missing)}"]
    for n, r in enumerate(rows, start=2):
        name = (r.get("project") or "").strip() or f"row {n}"
        try:
            budget = float(r["budget"])
            spend = float(r["spend_to_date"])
            pct = float(r["percent_complete"])
            months = float(r["months_elapsed"])
            planned = float(r["planned_months"])
            co = int(float(r["change_orders"] or 0))
            final = (r.get("final_cost") or "").strip()
            final_cost = float(final) if final else None
        except (ValueError, KeyError) as e:
            errors.append(f"line {n} ({name}): bad number ({e})")
            continue
        if budget <= 0 or not 0 <= pct <= 100 or spend < 0:
            errors.append(f"line {n} ({name}): budget must be > 0, spend >= 0, percent 0-100")
            continue
        p = Project(name, budget, spend, pct, months, planned, co, final_cost)
        p.eac, p.eac_note = estimate_at_completion(budget, spend, pct, min_pct)
        p.slip_ratio = slip_ratio(months, planned, pct, min_pct)
        projects.append(p)
    return projects, errors


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
