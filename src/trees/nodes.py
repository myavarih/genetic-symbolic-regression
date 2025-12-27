from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Callable, Dict

EPSILON = 1e-12


def protected_div(numerator: float, denominator: float) -> float:
    if abs(denominator) < EPSILON:
        return 1.0
    return numerator / denominator


def protected_sqrt(value: float) -> float:
    if value < 0:
        value = abs(value)
    return math.sqrt(value)


def _is_int(value: float, tol: float = 1e-9) -> bool:
    return abs(value - round(value)) <= tol


def protected_pow(base: float, exponent: float) -> float:
    if base < 0 and not _is_int(exponent):
        base = abs(base)
    if abs(base) < EPSILON and exponent < 0:
        return 1.0
    try:
        result = math.pow(base, exponent)
    except (OverflowError, ValueError):
        return 1.0
    if not math.isfinite(result):
        return 1.0
    return result


UNARY_OPERATORS: Dict[str, Callable[[float], float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "sqrt": protected_sqrt,
}

BINARY_OPERATORS: Dict[str, Callable[[float, float], float]] = {
    "+": lambda left, right: left + right,
    "-": lambda left, right: left - right,
    "*": lambda left, right: left * right,
    "/": protected_div,
    "pow": protected_pow,
}


class Node(ABC):
    @abstractmethod
    def evaluate(self, x: float) -> float:
        raise NotImplementedError


@dataclass(frozen=True)
class Constant(Node):
    value: float

    def evaluate(self, x: float) -> float:
        return float(self.value)

    def __str__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class Variable(Node):
    name: str = "x"

    def evaluate(self, x: float) -> float:
        return float(x)

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class UnaryOp(Node):
    op: str
    child: Node

    def __post_init__(self) -> None:
        if self.op not in UNARY_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {self.op}")

    def evaluate(self, x: float) -> float:
        func = UNARY_OPERATORS[self.op]
        return func(self.child.evaluate(x))

    def __str__(self) -> str:
        return f"{self.op}({self.child})"


@dataclass(frozen=True)
class BinaryOp(Node):
    op: str
    left: Node
    right: Node

    def __post_init__(self) -> None:
        if self.op not in BINARY_OPERATORS:
            raise ValueError(f"Unsupported binary operator: {self.op}")

    def evaluate(self, x: float) -> float:
        func = BINARY_OPERATORS[self.op]
        return func(self.left.evaluate(x), self.right.evaluate(x))

    def __str__(self) -> str:
        return f"({self.left} {self.op} {self.right})"
