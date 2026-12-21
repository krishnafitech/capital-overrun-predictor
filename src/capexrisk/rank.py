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


def label(p: Project, tolerance: float = 0.05) -> int:
    assert p.final_cost is not None
    return int(p.final_cost > p.budget * (1 + tolerance))


def run(projects: list[Project], tolerance: float = 0.05, holdout: float = 0.25, seed: int = 42,
        top_reasons: int = 2, min_contribution: float = 0.1) -> Result:
    done = [p for p in projects if not p.is_open]
    open_ = [p for p in projects if p.is_open]
    if len(done) < 4:
        raise ValueError("need at least 4 completed projects to train")
    X = [p.features() for p in done]
    y = [label(p, tolerance) for p in done]
    if len(set(y)) < 2:
        raise ValueError("completed projects must include both overrun and on-budget cases")

    tr, ho = split_holdout(len(done), holdout, seed)
    check = LogisticModel().fit([X[i] for i in tr], [y[i] for i in tr])
    holdout_acc = check.accuracy([X[i] for i in ho], [y[i] for i in ho])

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
    return Result(ranking, train_acc, holdout_acc, len(done), len(ho), sum(y),
                  {n: round(w, 3) for n, w in zip(FEATURES, model.weights)})
