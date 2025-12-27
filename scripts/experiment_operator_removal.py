import argparse
import csv
import random
import statistics
import sys
from pathlib import Path
from typing import List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_csv_xy
from src.ga import EvolutionConfig, evolve_generation, initialize_population
from src.trees import BINARY_OPERATORS, UNARY_OPERATORS, GenerationConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run operator removal experiments for GP."
    )
    parser.add_argument("--data", type=Path, required=True, help="CSV with x,y columns.")
    parser.add_argument("--population", type=int, default=200)
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--p-terminal", type=float, default=0.3)
    parser.add_argument("--p-constant", type=float, default=0.5)
    parser.add_argument("--elitism", type=int, default=1)
    parser.add_argument("--crossover-rate", type=float, default=0.9)
    parser.add_argument("--mutation-rate", type=float, default=0.1)
    parser.add_argument(
        "--selection", choices=["tournament", "roulette"], default="tournament"
    )
    parser.add_argument("--tournament-size", type=int, default=3)
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("docs/results/operator_removal.csv"),
        help="Output CSV summary path.",
    )
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=None,
        help="Optional plot output path.",
    )
    return parser.parse_args()


def run_once(
    xs: Sequence[float],
    ys: Sequence[float],
    seed: int,
    generations: int,
    gen_config: GenerationConfig,
    evo_config: EvolutionConfig,
) -> float:
    rng = random.Random(seed)
    population = initialize_population(rng, gen_config, evo_config.population_size)
    best_loss = float("inf")
    for _ in range(generations):
        population, evaluated = evolve_generation(
            population, xs, ys, rng, gen_config, evo_config
        )
        if evaluated[0].loss < best_loss:
            best_loss = evaluated[0].loss
    return best_loss


def maybe_plot(out_path: Path, labels: List[str], means: List[float]) -> None:
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.bar(labels, means)
    plt.ylabel("Best loss (mean)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"wrote {out_path}")


def main() -> None:
    args = parse_args()
    xs, ys = load_csv_xy(args.data)
    unary_ops = sorted(UNARY_OPERATORS.keys())
    binary_ops = sorted(BINARY_OPERATORS.keys())
    removals = ["none"] + unary_ops + binary_ops

    rows = []
    labels = []
    means = []
    for removal in removals:
        allowed_unary = [op for op in unary_ops if op != removal]
        allowed_binary = [op for op in binary_ops if op != removal]
        gen_config = GenerationConfig(
            max_depth=args.max_depth,
            p_terminal=args.p_terminal,
            p_constant=args.p_constant,
            unary_ops=allowed_unary,
            binary_ops=allowed_binary,
        )
        losses = []
        for run in range(args.runs):
            evo_config = EvolutionConfig(
                population_size=args.population,
                elitism=args.elitism,
                crossover_rate=args.crossover_rate,
                mutation_rate=args.mutation_rate,
                selection_method=args.selection,
                tournament_size=args.tournament_size,
                max_depth=args.max_depth,
            )
            loss = run_once(
                xs,
                ys,
                seed=args.seed + run,
                generations=args.generations,
                gen_config=gen_config,
                evo_config=evo_config,
            )
            losses.append(loss)
            print(f"remove={removal} run={run} best_loss={loss:.6f}")

        mean_loss = statistics.mean(losses)
        std_loss = statistics.pstdev(losses) if len(losses) > 1 else 0.0
        labels.append(removal)
        means.append(mean_loss)
        rows.append(
            {
                "removed_operator": removal,
                "runs": args.runs,
                "mean_loss": mean_loss,
                "std_loss": std_loss,
                "best_loss": min(losses),
                "worst_loss": max(losses),
            }
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "removed_operator",
                "runs",
                "mean_loss",
                "std_loss",
                "best_loss",
                "worst_loss",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out_csv}")

    if args.plot_out is not None:
        maybe_plot(args.plot_out, labels, means)


if __name__ == "__main__":
    main()
