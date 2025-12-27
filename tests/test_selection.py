import random

import pytest

from src.ga.selection import roulette_selection, tournament_selection
from src.ga.types import Individual
from src.trees import Constant


def test_tournament_selection_picks_best_when_full() -> None:
    rng = random.Random(0)
    individuals = [
        Individual(tree=Constant(1.0), loss=5.0),
        Individual(tree=Constant(2.0), loss=1.0),
        Individual(tree=Constant(3.0), loss=3.0),
    ]
    selected = tournament_selection(individuals, rng, tournament_size=len(individuals))
    assert selected.loss == 1.0


def test_roulette_selection_prefers_lower_loss() -> None:
    rng = random.Random(1)
    individuals = [
        Individual(tree=Constant(1.0), loss=10.0),
        Individual(tree=Constant(2.0), loss=0.1),
    ]
    selected = roulette_selection(individuals, rng)
    assert selected.loss == 0.1


def test_tournament_selection_requires_population() -> None:
    with pytest.raises(ValueError):
        tournament_selection([], random.Random(0), tournament_size=2)
