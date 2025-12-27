import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trees import GenerationConfig, generate_random_tree


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and print a random tree.")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed.")
    parser.add_argument("--max-depth", type=int, default=3, help="Max tree depth.")
    parser.add_argument(
        "--p-terminal",
        type=float,
        default=0.2,
        help="Probability of choosing a terminal node.",
    )
    parser.add_argument(
        "--p-constant",
        type=float,
        default=0.5,
        help="Probability a terminal is a constant (vs variable).",
    )
    parser.add_argument(
        "--x",
        type=float,
        default=2.0,
        help="Input x used to evaluate the generated tree.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    config = GenerationConfig(
        max_depth=args.max_depth,
        p_terminal=args.p_terminal,
        p_constant=args.p_constant,
    )
    tree = generate_random_tree(rng, config)
    print(tree)
    print(f"value at x={args.x}: {tree.evaluate(args.x)}")


if __name__ == "__main__":
    main()
