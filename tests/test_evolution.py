import random

from src.ga import EvolutionConfig, evolve_generation, initialize_population
from src.trees import GenerationConfig


def test_evolve_generation_respects_population_size() -> None:
    rng = random.Random(0)
    gen_config = GenerationConfig(max_depth=2, p_terminal=0.7)
    evo_config = EvolutionConfig(population_size=6, elitism=1, mutation_rate=0.0)
    population = initialize_population(rng, gen_config, evo_config.population_size)
    xs = [0.0, 1.0, 2.0]
    ys = [0.0, 1.0, 2.0]
    next_population, evaluated = evolve_generation(
        population, xs, ys, rng, gen_config, evo_config
    )
    assert len(next_population) == evo_config.population_size
    assert evaluated
