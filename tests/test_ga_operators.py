from src.ga import replace_subtree, subtree_crossover, subtree_mutation
from src.trees import BinaryOp, Constant, GenerationConfig, UnaryOp, Variable


class StubRng:
    def choice(self, seq):
        return seq[0]

    def random(self) -> float:
        return 0.0

    def uniform(self, low: float, high: float) -> float:
        return (low + high) / 2.0


def test_replace_subtree_right_child() -> None:
    tree = BinaryOp(op="+", left=Constant(1.0), right=UnaryOp("sin", Variable()))
    mutated = replace_subtree(tree, ("right", "child"), Constant(2.0))
    assert str(mutated) == "(1.0 + sin(2.0))"


def test_subtree_crossover_root_swap() -> None:
    rng = StubRng()
    parent_a = BinaryOp(op="+", left=Constant(1.0), right=Variable())
    parent_b = UnaryOp("sin", Variable())
    child_a, child_b = subtree_crossover(parent_a, parent_b, rng)
    assert child_a == parent_b
    assert child_b == parent_a


def test_subtree_mutation_root_replaces() -> None:
    rng = StubRng()
    tree = Variable()
    config = GenerationConfig(
        max_depth=2, p_terminal=1.0, p_constant=1.0, const_range=(2.0, 4.0)
    )
    mutated = subtree_mutation(tree, rng, config)
    assert isinstance(mutated, Constant)
    assert mutated.value == 3.0


def test_subtree_crossover_depth_limit_returns_parents() -> None:
    rng = StubRng()
    parent_a = BinaryOp(op="+", left=Constant(1.0), right=Variable())
    parent_b = UnaryOp("sin", Variable())
    child_a, child_b = subtree_crossover(
        parent_a, parent_b, rng, max_depth=0, max_attempts=3
    )
    assert child_a == parent_a
    assert child_b == parent_b
