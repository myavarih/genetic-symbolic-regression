from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Sequence, Tuple

from .nodes import BINARY_OPERATORS, UNARY_OPERATORS, BinaryOp, Constant, Node, UnaryOp, Variable


@dataclass(frozen=True)
class GenerationConfig:
    max_depth: int
    p_terminal: float = 0.3
    p_constant: float = 0.5
    const_range: Tuple[float, float] = (-5.0, 5.0)
    variable_name: str = "x"
    unary_ops: Sequence[str] = field(
        default_factory=lambda: tuple(UNARY_OPERATORS.keys())
    )
    binary_ops: Sequence[str] = field(
        default_factory=lambda: tuple(BINARY_OPERATORS.keys())
    )

    def __post_init__(self) -> None:
        if self.max_depth < 0:
            raise ValueError("max_depth must be >= 0")
        if not 0.0 <= self.p_terminal <= 1.0:
            raise ValueError("p_terminal must be between 0 and 1")
        if not 0.0 <= self.p_constant <= 1.0:
            raise ValueError("p_constant must be between 0 and 1")
        low, high = self.const_range
        if low >= high:
            raise ValueError("const_range must be (low, high) with low < high")


def generate_random_tree(
    rng: random.Random, config: GenerationConfig, current_depth: int = 0
) -> Node:
    if current_depth >= config.max_depth:
        return _random_terminal(rng, config)

    if rng.random() < config.p_terminal:
        return _random_terminal(rng, config)

    if not config.unary_ops and not config.binary_ops:
        return _random_terminal(rng, config)

    use_unary = _choose_unary(rng, config.unary_ops, config.binary_ops)
    if use_unary:
        op = rng.choice(list(config.unary_ops))
        child = generate_random_tree(rng, config, current_depth + 1)
        return UnaryOp(op=op, child=child)

    op = rng.choice(list(config.binary_ops))
    left = generate_random_tree(rng, config, current_depth + 1)
    right = generate_random_tree(rng, config, current_depth + 1)
    return BinaryOp(op=op, left=left, right=right)


def _choose_unary(
    rng: random.Random, unary_ops: Sequence[str], binary_ops: Sequence[str]
) -> bool:
    if unary_ops and not binary_ops:
        return True
    if binary_ops and not unary_ops:
        return False
    return rng.random() < 0.5


def _random_terminal(rng: random.Random, config: GenerationConfig) -> Node:
    if rng.random() < config.p_constant:
        low, high = config.const_range
        return Constant(rng.uniform(low, high))
    return Variable(config.variable_name)
