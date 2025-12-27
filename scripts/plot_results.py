import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_csv_xy
from src.trees import Node


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot target vs predicted curves.")
    parser.add_argument("--data", type=Path, required=True, help="CSV with x,y columns.")
    parser.add_argument("--expr", type=Path, required=True, help="Text file with expression.")
    parser.add_argument("--out", type=Path, required=True, help="Output image path.")
    return parser.parse_args()


def safe_eval_expr(expr: str, x: float) -> float:
    allowed = {
        "x": x,
        "sin": math.sin,
        "cos": math.cos,
        "sqrt": math.sqrt,
        "pow": pow,
    }
    return eval(expr, {"__builtins__": {}}, allowed)


def main() -> None:
    args = parse_args()
    xs, ys = load_csv_xy(args.data)
    expr = args.expr.read_text().strip()
    preds = [safe_eval_expr(expr, x) for x in xs]

    plt.figure(figsize=(8, 5))
    plt.scatter(xs, ys, s=10, alpha=0.4, label="target")
    plt.scatter(xs, preds, s=10, alpha=0.4, label="prediction")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
