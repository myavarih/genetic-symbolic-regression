from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple

from src.data import load_csv_xy
from src.fitness import mean_squared_error
from src.ga import EvolutionConfig, evolve_generation, initialize_population
from src.simplify import simplify
from src.trees import GenerationConfig, Node


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run symbolic regression via GP.")
    parser.add_argument("--data", type=Path, required=True, help="CSV with x,y columns.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument("--population", type=int, default=100, help="Population size.")
    parser.add_argument("--generations", type=int, default=50, help="Generations to run.")
    parser.add_argument("--max-depth", type=int, default=4, help="Max tree depth.")
    parser.add_argument(
        "--elitism", type=int, default=1, help="Number of elites to keep."
    )
    parser.add_argument(
        "--crossover-rate", type=float, default=0.9, help="Crossover rate."
    )
    parser.add_argument(
        "--mutation-rate", type=float, default=0.1, help="Mutation rate."
    )
    parser.add_argument(
        "--selection",
        choices=["tournament", "roulette"],
        default="tournament",
        help="Selection method.",
    )
    parser.add_argument(
        "--tournament-size",
        type=int,
        default=3,
        help="Tournament size (if tournament selection).",
    )
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=None,
        help="Optional output path for a target vs prediction plot.",
    )
    parser.add_argument(
        "--log-out",
        type=Path,
        default=None,
        help="Optional CSV path to log best loss per generation.",
    )
    return parser.parse_args()


def run_evolution(
    xs: List[float], ys: List[float], seed: int, args: argparse.Namespace
) -> Tuple[Node, float]:
    rng = random.Random(seed)
    gen_config = GenerationConfig(max_depth=args.max_depth)
    evo_config = EvolutionConfig(
        population_size=args.population,
        elitism=args.elitism,
        crossover_rate=args.crossover_rate,
        mutation_rate=args.mutation_rate,
        selection_method=args.selection,
        tournament_size=args.tournament_size,
        max_depth=args.max_depth,
    )
    population = initialize_population(rng, gen_config, evo_config.population_size)
    best_tree = None
    best_loss = float("inf")
    log_rows = []
    for generation in range(args.generations):
        population, evaluated = evolve_generation(
            population, xs, ys, rng, gen_config, evo_config
        )
        if evaluated[0].loss < best_loss:
            best_loss = evaluated[0].loss
            best_tree = evaluated[0].tree
        best_loss_gen = evaluated[0].loss
        best_expr_gen = evaluated[0].tree
        print(
            f"gen={generation:03d} best_loss={evaluated[0].loss:.6f} "
            f"best_expr={evaluated[0].tree}"
        )
        log_rows.append(
            {
                "generation": generation,
                "best_loss": best_loss_gen,
                "best_expr": str(best_expr_gen),
            }
        )
    if args.log_out is not None:
        write_log(args.log_out, log_rows)
    if best_tree is None:
        raise RuntimeError("No best tree found")
    return best_tree, best_loss


def true_function(x: float) -> float:
    return x**3 + x**2 + x


def main() -> None:
    args = parse_args()
    xs, ys = load_csv_xy(args.data)
    true_preds = [true_function(x) for x in xs]
    true_loss = mean_squared_error(ys, true_preds)
    print(f"true_loss={true_loss:.6f}")
    best_tree, best_loss = run_evolution(xs, ys, args.seed, args)
    print(f"best_loss={best_loss:.6f}")
    print(f"best_expr={best_tree}")
    simplified = simplify(best_tree)
    if simplified != best_tree:
        print(f"best_expr_simplified={simplified}")
    if args.plot_out is not None:
        preds = [simplified.evaluate(x) for x in xs]
        save_plot(xs, ys, preds, args.plot_out)


def save_plot(
    xs: List[float], ys: List[float], preds: List[float], out_path: Path
) -> None:
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.scatter(xs, ys, s=10, alpha=0.4, label="target")
    plt.scatter(xs, preds, s=10, alpha=0.4, label="prediction")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"wrote {out_path}")


def write_log(out_path: Path, rows: List[dict]) -> None:
    import csv

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["generation", "best_loss", "best_expr"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
