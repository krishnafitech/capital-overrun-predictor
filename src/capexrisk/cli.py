"""Rank open capital projects by overrun risk."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .projects import parse_rows, read_csv
from .rank import run


VERDICT = {
    True: "The model is more accurate than both simpler checks on held-out projects.",
    False: "The model is not more accurate than the simpler checks on held-out projects. "
           "Rank by EAC overrun until there are more completed projects.",
}


def to_markdown(res) -> str:
    lines = ["# Capital overrun risk", "",
             f"Completed projects used for training: {res.n_train} ({res.n_overrun} overran)",
             f"Training accuracy: {res.train_accuracy:.0%}",
             f"Holdout accuracy: {res.holdout_accuracy:.0%} on average over {res.holdout_repeats} splits of "
             f"{res.n_holdout} projects (lowest {res.holdout_min:.0%}, highest {res.holdout_max:.0%})",
             f"Same holdouts, always guessing the more common outcome: {res.base_accuracy:.0%}",
             f"Same holdouts, simple rule (EAC above budget by more than the tolerance): {res.eac_rule_accuracy:.0%}",
             VERDICT[res.model_beats_simple_checks],
             f"Weights on standardised features: {res.weights}", "",
             "| Project | Risk | Budget | EAC | EAC overrun | Reasons |",
             "|---|---|---|---|---|---|"]
    for r in res.ranking:
        lines.append(f"| {r['project']} | {r['risk']:.0%} | {r['budget']:,} | {r['eac']:,} | "
                     f"{r['eac_overrun']:,} ({r['eac_overrun_pct']}%) | {r['reasons']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="capexrisk", description=__doc__)
    p.add_argument("projects", help="projects CSV")
    p.add_argument("--out", default="out")
    p.add_argument("--tolerance", type=float, default=0.05, help="overrun threshold over budget (default 0.05)")
    p.add_argument("--min-pct", type=float, default=10.0, help="below this percent complete, EAC uses budget")
    p.add_argument("--holdout", type=float, default=0.25, help="share of completed projects held out")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=20, help="number of holdout splits to average (default 20)")
    a = p.parse_args(argv)

    projects, errors = parse_rows(read_csv(a.projects), a.min_pct)
    for e in errors:
        print(f"ERROR {e}", file=sys.stderr)
    if errors and not projects:
        return 1
    try:
        res = run(projects, a.tolerance, a.holdout, a.seed, repeats=a.repeats)
    except ValueError as e:
        print(f"ERROR {e}", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["project", "risk", "budget", "eac", "eac_overrun", "eac_overrun_pct", "slip_ratio", "change_orders", "reasons"]
    with open(out / "risk_ranking.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(res.ranking)
    (out / "summary.md").write_text(to_markdown(res), encoding="utf-8")
    print(f"trained on {res.n_train} completed projects, training accuracy {res.train_accuracy:.0%}, "
          f"holdout accuracy {res.holdout_accuracy:.0%} over {res.holdout_repeats} splits "
          f"({res.holdout_min:.0%} to {res.holdout_max:.0%}), common outcome {res.base_accuracy:.0%}, "
          f"EAC rule {res.eac_rule_accuracy:.0%}")
    print(VERDICT[res.model_beats_simple_checks])
    for r in res.ranking[:5]:
        print(f"{r['risk']:.0%}  {r['project']}  EAC overrun {r['eac_overrun']:,}  ({r['reasons']})")
    print(f"{len(res.ranking)} open projects ranked -> {out}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
