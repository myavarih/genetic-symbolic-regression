from __future__ import annotations

from typing import Optional

from src.trees import (
    BINARY_OPERATORS,
    UNARY_OPERATORS,
    BinaryOp,
    Constant,
    Node,
    UnaryOp,
    Variable,
)


def simplify(node: Node, max_iterations: int = 10) -> Node:
    current = node
    for _ in range(max_iterations):
        simplified = _simplify_once(current)
        if simplified == current:
            break
        current = simplified
    return current


def _simplify_once(node: Node) -> Node:
    if isinstance(node, (Constant, Variable)):
        return node

    if isinstance(node, UnaryOp):
        child = _simplify_once(node.child)
        if isinstance(child, Constant):
            value = UNARY_OPERATORS[node.op](child.value)
            return Constant(float(value))
        return UnaryOp(op=node.op, child=child)

    if isinstance(node, BinaryOp):
        left = _simplify_once(node.left)
        right = _simplify_once(node.right)
        if isinstance(left, Constant) and isinstance(right, Constant):
            value = BINARY_OPERATORS[node.op](left.value, right.value)
            return Constant(float(value))

        if node.op == "+":
            if _is_zero(left):
                return right
            if _is_zero(right):
                return left
        elif node.op == "-":
            if _is_zero(right):
                return left
        elif node.op == "*":
            if _is_zero(left) or _is_zero(right):
                return Constant(0.0)
            if _is_one(left):
                return right
            if _is_one(right):
                return left
            combined = _combine_powers(left, right)
            if combined is not None:
                return combined
        elif node.op == "/":
            if _is_one(right):
                return left
        elif node.op == "pow":
            if _is_zero(right):
                return Constant(1.0)
            if _is_one(right):
                return left
            if _is_one(left):
                return Constant(1.0)

        return BinaryOp(op=node.op, left=left, right=right)

    raise TypeError(f"Unsupported node type: {type(node).__name__}")


def _is_zero(node: Node, tol: float = 1e-12) -> bool:
    return isinstance(node, Constant) and abs(node.value) <= tol


def _is_one(node: Node, tol: float = 1e-12) -> bool:
    return isinstance(node, Constant) and abs(node.value - 1.0) <= tol


def _as_int_const(node: Node, tol: float = 1e-9) -> Optional[int]:
    if not isinstance(node, Constant):
        return None
    rounded = int(round(node.value))
    if abs(node.value - rounded) <= tol:
        return rounded
    return None


def _combine_powers(left: Node, right: Node) -> Optional[Node]:
    if left == right:
        return BinaryOp(op="pow", left=left, right=Constant(2.0))

    if isinstance(left, BinaryOp) and left.op == "pow":
        base = left.left
        exp = _as_int_const(left.right)
        if exp is not None and right == base:
            return BinaryOp(op="pow", left=base, right=Constant(float(exp + 1)))

    if isinstance(right, BinaryOp) and right.op == "pow":
        base = right.left
        exp = _as_int_const(right.right)
        if exp is not None and left == base:
            return BinaryOp(op="pow", left=base, right=Constant(float(exp + 1)))

    if (
        isinstance(left, BinaryOp)
        and left.op == "pow"
        and isinstance(right, BinaryOp)
        and right.op == "pow"
        and left.left == right.left
    ):
        exp_left = _as_int_const(left.right)
        exp_right = _as_int_const(right.right)
        if exp_left is not None and exp_right is not None:
            return BinaryOp(
                op="pow",
                left=left.left,
                right=Constant(float(exp_left + exp_right)),
            )

    return None
