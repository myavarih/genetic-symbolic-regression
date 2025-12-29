from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple


def load_csv_xy(path: Path) -> Tuple[List[float], List[float]]:
    xs: List[float] = []
    ys: List[float] = []
    with path.open(newline="") as f:
        reader = csv.reader(f)
        for line_num, row in enumerate(reader, start=1):
            if not row:
                continue
            try:
                x_val = float(row[0])
                y_val = float(row[1])
            except (ValueError, IndexError) as exc:
                if len(row) >= 2:
                    first = row[0].strip().lower()
                    second = row[1].strip().lower()
                    if first == "x" and second == "y":
                        continue
                raise ValueError(
                    f"Invalid row in {path} at line {line_num}: {row}"
                ) from exc
            xs.append(x_val)
            ys.append(y_val)
    if not xs:
        raise ValueError(f"No data found in {path}")
    return xs, ys
