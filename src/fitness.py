from __future__ import annotations

import math
from typing import Iterable, List, Sequence

from src.trees import Node


def mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be the same length")
    if not y_true:
        raise ValueError("y_true and y_pred must be non-empty")
    total = 0.0
    for target, pred in zip(y_true, y_pred):
        diff = pred - target
        total += diff * diff
    return total / len(y_true)


def evaluate_tree(tree: Node, xs: Iterable[float], method: str = "recursive") -> List[float]:
    if method != "recursive":
        raise ValueError("evaluation_method must be 'recursive'")
    return [tree.evaluate(x) for x in xs]


def tree_mse(
    tree: Node,
    xs: Sequence[float],
    ys: Sequence[float],
    non_finite_penalty: float = 1e12,
    method: str = "recursive",
) -> float:
    if len(xs) != len(ys):
        raise ValueError("xs and ys must be the same length")
    if not xs:
        raise ValueError("xs and ys must be non-empty")
    total = 0.0
    preds = evaluate_tree(tree, xs, method=method)
    for pred, y in zip(preds, ys):
        if not math.isfinite(pred):
            return non_finite_penalty
        diff = pred - y
        total += diff * diff
    return total / len(xs)
