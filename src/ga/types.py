from __future__ import annotations

from dataclasses import dataclass

from src.trees import Node


@dataclass(frozen=True)
class Individual:
    tree: Node
    loss: float
