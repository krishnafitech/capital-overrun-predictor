"""Logistic regression trained from scratch by batch gradient descent."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass
class Scaler:
    means: list[float] = field(default_factory=list)
    stds: list[float] = field(default_factory=list)

    def fit(self, X: list[list[float]]) -> "Scaler":
        k = len(X[0])
        n = len(X)
        self.means = [sum(r[j] for r in X) / n for j in range(k)]
        self.stds = []
        for j in range(k):
            var = sum((r[j] - self.means[j]) ** 2 for r in X) / n
            self.stds.append(math.sqrt(var) or 1.0)
        return self

    def transform(self, row: list[float]) -> list[float]:
        return [(v - m) / s for v, m, s in zip(row, self.means, self.stds)]


@dataclass
class LogisticModel:
    weights: list[float] = field(default_factory=list)
    bias: float = 0.0
    scaler: Scaler = field(default_factory=Scaler)

    def fit(self, X: list[list[float]], y: list[int], lr: float = 0.1,
            epochs: int = 2000, l2: float = 0.01) -> "LogisticModel":
        if not X:
            raise ValueError("no training rows")
        self.scaler = Scaler().fit(X)
        Z = [self.scaler.transform(r) for r in X]
        k, n = len(Z[0]), len(Z)
        self.weights = [0.0] * k
        self.bias = 0.0
        for _ in range(epochs):
            gw = [0.0] * k
            gb = 0.0
            for row, label in zip(Z, y):
                err = sigmoid(self.bias + sum(w * v for w, v in zip(self.weights, row))) - label
                gb += err
                for j in range(k):
                    gw[j] += err * row[j]
            self.bias -= lr * gb / n
            self.weights = [w - lr * (g / n + l2 * w) for w, g in zip(self.weights, gw)]
        return self

    def contributions(self, row: list[float]) -> list[float]:
        z = self.scaler.transform(row)
        return [w * v for w, v in zip(self.weights, z)]

    def predict_proba(self, row: list[float]) -> float:
        return sigmoid(self.bias + sum(self.contributions(row)))

    def accuracy(self, X: list[list[float]], y: list[int]) -> float:
        if not X:
            return float("nan")
        hits = sum(int(self.predict_proba(r) >= 0.5) == t for r, t in zip(X, y))
        return hits / len(X)


def split_holdout(n: int, share: float, seed: int) -> tuple[list[int], list[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    k = max(1, round(n * share)) if n > 1 else 0
    return sorted(idx[k:]), sorted(idx[:k])
