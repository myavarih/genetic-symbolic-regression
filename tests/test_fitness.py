import math

import pytest

from src.fitness import mean_squared_error, tree_mse
from src.trees import BinaryOp, Constant, Variable


def test_mean_squared_error_zero() -> None:
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0, 3.0]
    assert math.isclose(mean_squared_error(y_true, y_pred), 0.0, rel_tol=1e-09, abs_tol=1e-09)


def test_mean_squared_error_length_mismatch() -> None:
    with pytest.raises(ValueError):
        mean_squared_error([1.0], [1.0, 2.0])


def test_tree_mse_matches_expected() -> None:
    tree = BinaryOp(op="+", left=Constant(1.0), right=Variable())
    xs = [0.0, 1.0, 2.0]
    ys = [0.0, 2.0, 3.0]
    assert math.isclose(tree_mse(tree, xs, ys), 0.3333333333, rel_tol=1e-09, abs_tol=1e-09)


def test_tree_mse_non_finite_penalty() -> None:
    tree = Constant(float("nan"))
    xs = [0.0, 1.0]
    ys = [0.0, 1.0]
    assert math.isclose(tree_mse(tree, xs, ys, non_finite_penalty=123.0), 123.0, rel_tol=1e-09, abs_tol=1e-09)

