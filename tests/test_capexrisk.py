import csv
from pathlib import Path

import pytest

from capexrisk.cli import main
from capexrisk.model import LogisticModel, sigmoid, split_holdout
from capexrisk.projects import estimate_at_completion, parse_rows, slip_ratio
from capexrisk.rank import run

EX = Path(__file__).resolve().parents[1] / "examples"


def rec(name, budget, spend, pct, months, planned, co, final=""):
    return {"project": name, "budget": str(budget), "spend_to_date": str(spend), "percent_complete": str(pct),
            "months_elapsed": str(months), "planned_months": str(planned), "change_orders": str(co),
            "final_cost": str(final)}


def test_eac_and_low_percent_guard():
    assert estimate_at_completion(1000, 300, 25) == (1200, "")
    eac, note = estimate_at_completion(1000, 50, 2)
    assert eac == 1000 and "EAC uses budget" in note
    eac, _ = estimate_at_completion(1000, 1500, 5)
    assert eac == 1500


def test_slip_ratio():
    assert slip_ratio(6, 12, 50) == pytest.approx(1.0)
    assert slip_ratio(9, 12, 50) == pytest.approx(1.5)
    assert slip_ratio(1, 12, 0) >= 1.0
    assert slip_ratio(3, 0, 50) == 1.0


def test_sigmoid_is_stable_for_large_inputs():
    assert sigmoid(1000) == pytest.approx(1.0)
    assert sigmoid(-1000) == pytest.approx(0.0)


def test_logistic_learns_separable_data():
    X = [[x] for x in range(-10, 11) if x != 0]
    y = [int(x[0] > 0) for x in X]
    m = LogisticModel().fit(X, y, epochs=500)
    assert m.accuracy(X, y) == 1.0
    assert m.weights[0] > 0


def test_constant_feature_does_not_divide_by_zero():
    X = [[1.0, float(i)] for i in range(10)]
    y = [int(i >= 5) for i in range(10)]
    m = LogisticModel().fit(X, y)
    assert m.scaler.stds[0] == 1.0
    assert m.accuracy(X, y) >= 0.9


def test_holdout_split_is_seeded():
    assert split_holdout(20, 0.25, 1) == split_holdout(20, 0.25, 1)
    tr, ho = split_holdout(20, 0.25, 1)
    assert len(ho) == 5 and not set(tr) & set(ho)


def _portfolio(n, seed):
    import random
    rng = random.Random(seed)
    rows = []
    for k in range(n):
        f = 1 + rng.gauss(0, 0.12)
        rows.append({"project": f"P{k}", "budget": "1000000", "spend_to_date": str(round(500000 * f * (1 + rng.gauss(0, 0.1)))),
                     "percent_complete": "50", "months_elapsed": "6", "planned_months": "12",
                     "change_orders": str(rng.randint(0, 5)), "final_cost": str(round(1000000 * f))})
    return parse_rows(rows)[0]


def test_holdout_is_repeated_and_reports_the_range_and_simple_checks():
    res = run(_portfolio(40, 3), repeats=8)
    assert res.holdout_repeats == 8 and res.n_holdout == 10
    assert res.holdout_min <= res.holdout_accuracy <= res.holdout_max
    assert res.holdout_max > res.holdout_min          # a single split would hide this spread
    assert 0 <= res.base_accuracy <= 1 and 0 <= res.eac_rule_accuracy <= 1
    assert res.model_beats_simple_checks == (res.holdout_accuracy > max(res.base_accuracy, res.eac_rule_accuracy))


def test_repeats_must_be_positive():
    with pytest.raises(ValueError):
        run(_portfolio(12, 1), repeats=0)


def test_bad_rows_and_missing_columns():
    projects, errors = parse_rows([rec("A", "x", 1, 10, 1, 2, 0)])
    assert not projects and "bad number" in errors[0]
    _, errors = parse_rows([{"project": "A"}])
    assert "missing columns" in errors[0]


def test_needs_both_classes():
    rows = [rec(f"C{i}", 100, 50, 50, 3, 6, 0, 100) for i in range(5)] + [rec("O", 100, 50, 50, 3, 6, 0)]
    projects, _ = parse_rows(rows)
    with pytest.raises(ValueError):
        run(projects)


def test_example_end_to_end(tmp_path):
    assert main([str(EX / "projects.csv"), "--out", str(tmp_path)]) == 0
    rows = list(csv.DictReader(open(tmp_path / "risk_ranking.csv")))
    assert len(rows) == 10
    risks = [float(r["risk"]) for r in rows]
    assert risks == sorted(risks, reverse=True)
    text = (tmp_path / "summary.md").read_text()
    assert "Holdout accuracy" in text and "Training accuracy" in text
