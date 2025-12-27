from src.encoding import decode_prefix, encode_prefix
from src.trees import BinaryOp, Constant, UnaryOp, Variable


def test_encode_decode_round_trip() -> None:
    tree = BinaryOp(
        op="+",
        left=Constant(2.0),
        right=UnaryOp(op="sin", child=Variable()),
    )
    tokens = encode_prefix(tree)
    decoded = decode_prefix(tokens)
    assert decoded == tree


def test_decode_rejects_extra_tokens() -> None:
    tokens = ["+", 1.0, 2.0, 3.0]
    try:
        decode_prefix(tokens)
    except ValueError as exc:
        assert "Extra tokens" in str(exc)
    else:
        raise AssertionError("Expected ValueError for extra tokens")
