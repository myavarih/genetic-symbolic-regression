from src.simplify import simplify
from src.trees import BinaryOp, Constant, UnaryOp, Variable


def test_constant_folding() -> None:
    tree = BinaryOp(op="+", left=Constant(2.0), right=Constant(3.0))
    simplified = simplify(tree)
    assert simplified == Constant(5.0)


def test_identity_add_zero() -> None:
    tree = BinaryOp(op="+", left=Variable(), right=Constant(0.0))
    simplified = simplify(tree)
    assert simplified == Variable()


def test_identity_mul_one() -> None:
    tree = BinaryOp(op="*", left=Constant(1.0), right=Variable())
    simplified = simplify(tree)
    assert simplified == Variable()


def test_mul_zero() -> None:
    tree = BinaryOp(op="*", left=Variable(), right=Constant(0.0))
    simplified = simplify(tree)
    assert simplified == Constant(0.0)


def test_div_by_one() -> None:
    tree = BinaryOp(op="/", left=Variable(), right=Constant(1.0))
    simplified = simplify(tree)
    assert simplified == Variable()


def test_pow_rules() -> None:
    tree = BinaryOp(op="pow", left=Variable(), right=Constant(1.0))
    simplified = simplify(tree)
    assert simplified == Variable()

    tree_zero = BinaryOp(op="pow", left=Variable(), right=Constant(0.0))
    simplified_zero = simplify(tree_zero)
    assert simplified_zero == Constant(1.0)

    tree_one = BinaryOp(op="pow", left=Constant(1.0), right=Variable())
    simplified_one = simplify(tree_one)
    assert simplified_one == Constant(1.0)


def test_multiply_same_base_to_power() -> None:
    tree = BinaryOp(op="*", left=Variable(), right=Variable())
    simplified = simplify(tree)
    assert simplified == BinaryOp(op="pow", left=Variable(), right=Constant(2.0))


def test_power_combines_across_multiplication() -> None:
    tree = BinaryOp(
        op="*",
        left=BinaryOp(op="pow", left=Variable(), right=Constant(2.0)),
        right=Variable(),
    )
    simplified = simplify(tree)
    assert simplified == BinaryOp(op="pow", left=Variable(), right=Constant(3.0))


def test_unary_constant_folding() -> None:
    tree = UnaryOp(op="sin", child=Constant(0.0))
    simplified = simplify(tree)
    assert simplified == Constant(0.0)
