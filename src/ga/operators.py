from __future__ import annotations

from dataclasses import replace
import random
from typing import List, Optional, Tuple

from src.trees import BinaryOp, Node, UnaryOp
from src.trees.generator import GenerationConfig, generate_random_tree

Path = Tuple[str, ...]


def iter_nodes_with_paths(node: Node, path: Path = ()) -> List[Tuple[Node, Path]]:
    nodes: List[Tuple[Node, Path]] = [(node, path)]
    if isinstance(node, UnaryOp):
        nodes.extend(iter_nodes_with_paths(node.child, path + ("child",)))
    elif isinstance(node, BinaryOp):
        nodes.extend(iter_nodes_with_paths(node.left, path + ("left",)))
        nodes.extend(iter_nodes_with_paths(node.right, path + ("right",)))
    return nodes


def random_subtree_path(node: Node, rng: random.Random) -> Path:
    paths = [path for _, path in iter_nodes_with_paths(node)]
    return rng.choice(paths)


def get_subtree(node: Node, path: Path) -> Node:
    if not path:
        return node
    head, *rest = path
    tail = tuple(rest)
    if isinstance(node, UnaryOp) and head == "child":
        return get_subtree(node.child, tail)
    if isinstance(node, BinaryOp):
        if head == "left":
            return get_subtree(node.left, tail)
        if head == "right":
            return get_subtree(node.right, tail)
    raise ValueError(f"Invalid path {path} for node {type(node).__name__}")


def replace_subtree(node: Node, path: Path, new_subtree: Node) -> Node:
    if not path:
        return new_subtree
    head, *rest = path
    tail = tuple(rest)
    if isinstance(node, UnaryOp) and head == "child":
        return UnaryOp(op=node.op, child=replace_subtree(node.child, tail, new_subtree))
    if isinstance(node, BinaryOp):
        if head == "left":
            return BinaryOp(
                op=node.op,
                left=replace_subtree(node.left, tail, new_subtree),
                right=node.right,
            )
        if head == "right":
            return BinaryOp(
                op=node.op,
                left=node.left,
                right=replace_subtree(node.right, tail, new_subtree),
            )
    raise ValueError(f"Invalid path {path} for node {type(node).__name__}")


def tree_depth(node: Node) -> int:
    if isinstance(node, UnaryOp):
        return 1 + tree_depth(node.child)
    if isinstance(node, BinaryOp):
        return 1 + max(tree_depth(node.left), tree_depth(node.right))
    return 0


def tree_size(node: Node) -> int:
    if isinstance(node, UnaryOp):
        return 1 + tree_size(node.child)
    if isinstance(node, BinaryOp):
        return 1 + tree_size(node.left) + tree_size(node.right)
    return 1


def _within_limits(
    node: Node, max_depth: Optional[int], max_nodes: Optional[int]
) -> bool:
    if max_depth is not None and tree_depth(node) > max_depth:
        return False
    if max_nodes is not None and tree_size(node) > max_nodes:
        return False
    return True


def subtree_crossover(
    parent_a: Node,
    parent_b: Node,
    rng: random.Random,
    max_depth: Optional[int] = None,
    max_nodes: Optional[int] = None,
    max_attempts: int = 25,
) -> Tuple[Node, Node]:
    if max_attempts < 1:
        max_attempts = 1
    for _ in range(max_attempts):
        path_a = random_subtree_path(parent_a, rng)
        path_b = random_subtree_path(parent_b, rng)
        subtree_a = get_subtree(parent_a, path_a)
        subtree_b = get_subtree(parent_b, path_b)
        child_a = replace_subtree(parent_a, path_a, subtree_b)
        child_b = replace_subtree(parent_b, path_b, subtree_a)
        if _within_limits(child_a, max_depth, max_nodes) and _within_limits(
            child_b, max_depth, max_nodes
        ):
            return child_a, child_b
        if max_depth is None and max_nodes is None:
            return child_a, child_b
    return parent_a, parent_b


def subtree_mutation(
    parent: Node, rng: random.Random, config: GenerationConfig
) -> Node:
    path = random_subtree_path(parent, rng)
    depth = len(path)
    remaining = max(config.max_depth - depth, 0)
    if remaining != config.max_depth:
        config = replace(config, max_depth=remaining)
    new_subtree = generate_random_tree(rng, config)
    return replace_subtree(parent, path, new_subtree)
