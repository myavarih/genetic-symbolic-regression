from __future__ import annotations

from dataclasses import dataclass
import random
from typing import List, Optional, Sequence, Tuple

from src.fitness import tree_mse
from src.ga.operators import subtree_crossover, subtree_mutation
from src.ga.selection import roulette_selection, tournament_selection
from src.ga.types import Individual
from src.trees import Node
from src.trees.generator import GenerationConfig, generate_random_tree


@dataclass(frozen=True)
class EvolutionConfig:
    population_size: int
    elitism: int = 1
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    selection_method: str = "tournament"
    tournament_size: int = 3
    max_depth: Optional[int] = None
    max_nodes: Optional[int] = None
    max_crossover_attempts: int = 25
    non_finite_penalty: float = 1e12
    evaluation_method: str = "recursive"

    def __post_init__(self) -> None:
        if self.population_size < 1:
            raise ValueError("population_size must be >= 1")
        if self.elitism < 0:
            raise ValueError("elitism must be >= 0")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be between 0 and 1")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1")
        if self.evaluation_method != "recursive":
            raise ValueError("evaluation_method must be 'recursive'")


def initialize_population(
    rng: random.Random, config: GenerationConfig, size: int
) -> List[Node]:
    if size < 1:
        raise ValueError("size must be >= 1")
    return [generate_random_tree(rng, config) for _ in range(size)]


def evaluate_population(
    population: Sequence[Node],
    xs: Sequence[float],
    ys: Sequence[float],
    non_finite_penalty: float = 1e12,
    method: str = "recursive",
) -> List[Individual]:
    return [
        Individual(
            tree=tree,
            loss=tree_mse(
                tree, xs, ys, non_finite_penalty=non_finite_penalty, method=method
            ),
        )
        for tree in population
    ]


def select_parent(
    individuals: List[Individual],
    rng: random.Random,
    method: str,
    tournament_size: int,
) -> Individual:
    if method == "tournament":
        return tournament_selection(individuals, rng, tournament_size)
    if method == "roulette":
        return roulette_selection(individuals, rng)
    raise ValueError(f"Unknown selection method: {method}")


def evolve_generation(
    population: List[Node],
    xs: Sequence[float],
    ys: Sequence[float],
    rng: random.Random,
    generation_config: GenerationConfig,
    evolution_config: EvolutionConfig,
) -> Tuple[List[Node], List[Individual]]:
    evaluated = evaluate_population(
        population,
        xs,
        ys,
        evolution_config.non_finite_penalty,
        method=evolution_config.evaluation_method,
    )
    evaluated.sort(key=lambda ind: ind.loss)
    elites = [ind.tree for ind in evaluated[: min(evolution_config.elitism, len(evaluated))]]

    next_population: List[Node] = list(elites)
    while len(next_population) < evolution_config.population_size:
        if rng.random() < evolution_config.crossover_rate and len(evaluated) >= 2:
            parent_a = select_parent(
                evaluated, rng, evolution_config.selection_method, evolution_config.tournament_size
            )
            parent_b = select_parent(
                evaluated, rng, evolution_config.selection_method, evolution_config.tournament_size
            )
            child_a, child_b = subtree_crossover(
                parent_a.tree,
                parent_b.tree,
                rng,
                max_depth=evolution_config.max_depth,
                max_nodes=evolution_config.max_nodes,
                max_attempts=evolution_config.max_crossover_attempts,
            )
            if rng.random() < evolution_config.mutation_rate:
                child_a = subtree_mutation(child_a, rng, generation_config)
            if rng.random() < evolution_config.mutation_rate:
                child_b = subtree_mutation(child_b, rng, generation_config)
            next_population.append(child_a)
            if len(next_population) < evolution_config.population_size:
                next_population.append(child_b)
        else:
            parent = select_parent(
                evaluated, rng, evolution_config.selection_method, evolution_config.tournament_size
            )
            child = parent.tree
            if rng.random() < evolution_config.mutation_rate:
                child = subtree_mutation(child, rng, generation_config)
            next_population.append(child)

    return next_population[: evolution_config.population_size], evaluated
