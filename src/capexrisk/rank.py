"""Train on completed projects and rank open ones."""
from __future__ import annotations

from dataclasses import dataclass

from .model import LogisticModel, split_holdout
from .projects import FEATURES, LABELS, Project


@dataclass
class Result:
    ranking: list[dict]
    train_accuracy: float
    holdout_accuracy: float
    n_train: int
    n_holdout: int
    n_overrun: int
    weights: dict
    holdout_min: float = float("nan")
    holdout_max: float = float("nan")
    holdout_repeats: int = 0
    base_accuracy: float = float("nan")
    eac_rule_accuracy: float = float("nan")

    @property
    def model_beats_simple_checks(self) -> bool:
        """True when the model is more accurate on held-out projects than both simpler checks."""
        return self.holdout_accuracy > max(self.base_accuracy, self.eac_rule_accuracy)


def label(p: Project, tolerance: float = 0.05) -> int:
    assert p.final_cost is not None
    return int(p.final_cost > p.budget * (1 + tolerance))


def check_on_holdouts(X: list[list[float]], y: list[int], tolerance: float, holdout: float, seed: int,
                      repeats: int) -> tuple[list[float], list[float], list[float], int]:
    """Repeat the holdout split and score three things on the same held-out projects.

    Returns (model accuracies, always-the-common-outcome accuracies, EAC rule accuracies, holdout size).
    One split of a small file gives an accuracy that moves a lot with the seed, so the
    split is repeated. The two simpler checks show whether the model earns its place.
    """
    model_acc, base_acc, rule_acc, n_ho = [], [], [], 0
    # The more common outcome over all completed projects. Taking it from each training
    # part would make this check look worse than it is when the two outcomes are near 50/50.
    common = int(sum(y) * 2 > len(y))
    for k in range(repeats):
        tr, ho = split_holdout(len(X), holdout, seed + k)
        y_tr, y_ho = [y[i] for i in tr], [y[i] for i in ho]
        if len(set(y_tr)) < 2 or not ho:
            continue
        n_ho = len(ho)
        check = LogisticModel().fit([X[i] for i in tr], y_tr)
        model_acc.append(check.accuracy([X[i] for i in ho], y_ho))
        base_acc.append(sum(t == common for t in y_ho) / len(y_ho))
        rule_acc.append(sum(int(X[i][0] > 1 + tolerance) == y[i] for i in ho) / len(ho))
    return model_acc, base_acc, rule_acc, n_ho


def run(projects: list[Project], tolerance: float = 0.05, holdout: float = 0.25, seed: int = 42,
        top_reasons: int = 2, min_contribution: float = 0.1, repeats: int = 20) -> Result:
    done = [p for p in projects if not p.is_open]
    open_ = [p for p in projects if p.is_open]
    if len(done) < 4:
        raise ValueError("need at least 4 completed projects to train")
    X = [p.features() for p in done]
    y = [label(p, tolerance) for p in done]
    if len(set(y)) < 2:
        raise ValueError("completed projects must include both overrun and on-budget cases")

    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    accs, base, rule, n_ho = check_on_holdouts(X, y, tolerance, holdout, seed, repeats)
    if not accs:
        raise ValueError("no holdout split left both outcomes in the training part; add completed projects")
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    holdout_acc = mean(accs)

    model = LogisticModel().fit(X, y)
    train_acc = model.accuracy(X, y)

    ranking = []
    for p in open_:
        f = p.features()
        prob = model.predict_proba(f)
        contrib = model.contributions(f)
        order = sorted(range(len(FEATURES)), key=lambda j: contrib[j], reverse=True)
        skip = {"eac_ratio"} if p.eac_note else set()
        reasons = [LABELS[FEATURES[j]] for j in order
                   if contrib[j] > min_contribution and FEATURES[j] not in skip][:top_reasons]
        if p.eac_note:
            reasons.append(p.eac_note)
        ranking.append({
            "project": p.name,
            "risk": round(prob, 3),
            "budget": round(p.budget),
            "eac": round(p.eac),
            "eac_overrun": round(p.eac - p.budget),
            "eac_overrun_pct": round(100 * (p.eac / p.budget - 1), 1),
            "slip_ratio": round(p.slip_ratio, 2),
            "change_orders": p.change_orders,
            "reasons": "; ".join(reasons) or "no strong driver",
        })
    ranking.sort(key=lambda r: (-r["risk"], -r["eac_overrun"]))
    return Result(ranking, train_acc, holdout_acc, len(done), n_ho, sum(y),
                  {n: round(w, 3) for n, w in zip(FEATURES, model.weights)},
                  min(accs), max(accs), len(accs), mean(base), mean(rule))
