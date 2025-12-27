from __future__ import annotations

import random
from typing import List

from src.ga.types import Individual


def tournament_selection(
    individuals: List[Individual], rng: random.Random, tournament_size: int = 3
) -> Individual:
    if not individuals:
        raise ValueError("tournament_selection requires a non-empty population")
    if tournament_size < 1:
        raise ValueError("tournament_size must be >= 1")
    k = min(tournament_size, len(individuals))
    contenders = rng.sample(individuals, k)
    return min(contenders, key=lambda ind: ind.loss)


def roulette_selection(
    individuals: List[Individual], rng: random.Random, epsilon: float = 1e-12
) -> Individual:
    if not individuals:
        raise ValueError("roulette_selection requires a non-empty population")
    weights = []
    for ind in individuals:
        loss = max(ind.loss, 0.0)
        weights.append(1.0 / (loss + epsilon))
    total = sum(weights)
    if total <= 0.0:
        return min(individuals, key=lambda ind: ind.loss)
    pick = rng.random() * total
    cumulative = 0.0
    for ind, weight in zip(individuals, weights):
        cumulative += weight
        if cumulative >= pick:
            return ind
    return individuals[-1]
