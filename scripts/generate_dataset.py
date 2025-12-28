import argparse
import csv
import random
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic symbolic regression dataset."
    )
    parser.add_argument(
        "--function",
        default="nguyen1",
        choices=["nguyen1"],
        help="Target function to sample.",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument("--samples", type=int, default=5000, help="Number of rows.")
    parser.add_argument("--low", type=float, default=-5.0, help="Lower x bound.")
    parser.add_argument("--high", type=float, default=5.0, help="Upper x bound.")
    parser.add_argument(
        "--noise",
        type=float,
        default=0.00,
        help="Gaussian noise scale as a fraction of y std.",
    )
    parser.add_argument(
        "--outliers",
        type=float,
        default=0.00,
        help="Fraction of rows to add outliers to.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/nguyen1.csv"),
        help="Output CSV path.",
    )
    return parser.parse_args()


def target_function(name: str, x: float) -> float:
    if name == "nguyen1":
        return x**3 + x**2 + x
    raise ValueError(f"Unknown function: {name}")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    xs = [rng.uniform(args.low, args.high) for _ in range(args.samples)]
    y_true = [target_function(args.function, x) for x in xs]
    std = statistics.pstdev(y_true)
    noise = [args.noise * std * rng.gauss(0.0, 1.0) for _ in range(args.samples)]
    ys = [yt + n for yt, n in zip(y_true, noise)]

    n_outliers = int(args.outliers * args.samples)
    if n_outliers > 0:
        indices = rng.sample(range(args.samples), n_outliers)
        for idx in indices:
            ys[idx] += rng.uniform(-50.0, 50.0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        writer.writerows(zip(xs, ys))

    print(f"wrote {args.out} with {args.samples} rows")


if __name__ == "__main__":
    main()
