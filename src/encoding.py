from __future__ import annotations

from typing import Iterable, Iterator, List, Sequence, Union

from src.trees import (
    BINARY_OPERATORS,
    UNARY_OPERATORS,
    BinaryOp,
    Constant,
    Node,
    UnaryOp,
    Variable,
)

Token = Union[str, float]


def encode_prefix(node: Node) -> List[Token]:
    tokens: List[Token] = []

    def visit(current: Node) -> None:
        if isinstance(current, Constant):
            tokens.append(float(current.value))
            return
        if isinstance(current, Variable):
            tokens.append(current.name)
            return
        if isinstance(current, UnaryOp):
            tokens.append(current.op)
            visit(current.child)
            return
        if isinstance(current, BinaryOp):
            tokens.append(current.op)
            visit(current.left)
            visit(current.right)
            return
        raise TypeError(f"Unsupported node type: {type(current).__name__}")

    visit(node)
    return tokens


def decode_prefix(tokens: Sequence[Token]) -> Node:
    iterator = iter(tokens)
    node = _decode_from_iter(iterator)
    try:
        next(iterator)
    except StopIteration:
        return node
    raise ValueError("Extra tokens remaining after decoding")


def _decode_from_iter(iterator: Iterator[Token]) -> Node:
    try:
        token = next(iterator)
    except StopIteration as exc:
        raise ValueError("Ran out of tokens while decoding") from exc

    if isinstance(token, (int, float)):
        return Constant(float(token))
    if isinstance(token, str):
        if token in UNARY_OPERATORS:
            child = _decode_from_iter(iterator)
            return UnaryOp(op=token, child=child)
        if token in BINARY_OPERATORS:
            left = _decode_from_iter(iterator)
            right = _decode_from_iter(iterator)
            return BinaryOp(op=token, left=left, right=right)
        return Variable(name=token)
    raise TypeError(f"Unsupported token type: {type(token).__name__}")


def iter_encode_prefix(nodes: Iterable[Node]) -> List[List[Token]]:
    return [encode_prefix(node) for node in nodes]
