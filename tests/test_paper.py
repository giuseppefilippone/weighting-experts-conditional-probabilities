"""Checks against a worked example and closed formulas."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from cpweights.logic import ZADEH, Event, Node, fold, parse_antecedent
from cpweights.method import posterior, robust_order, weight_bounds
from cpweights.probability import coherent, independent

# Rule IF Precision is High AND Robustness is Low, with degrees 0.8 and 0.3
RULE: Node = parse_antecedent("precision is high and robustness is low")
DEGREES: dict[Event, float] = {("precision", "high"): 0.8, ("robustness", "low"): 0.3}


def _degree(degrees: dict) -> Callable[[Event], np.ndarray]:
    """Membership degree of an event for a single expert, shape (1,)."""
    # Lambda that returns the one-expert degree vector of an event, the form coherent and independent expect
    return lambda e: np.array([degrees[e]])


def test_rule_firing_support() -> None:
    """Support 0.3 with min and 0.24 under independence; Fréchet interval [0.1, 0.3]."""
    # With min (Zadeh) the support is min(0.8, 0.3) = 0.3
    assert np.isclose(fold(RULE, DEGREES.__getitem__, ZADEH), 0.3)
    # Under independence the support is the product 0.8 * 0.3 = 0.24, which the simulation must reproduce
    assert np.isclose(independent(RULE, _degree(DEGREES))[0], 0.24)
    # Frechet bounds of the conjunction: [max(0, 0.8 + 0.3 - 1), min(0.8, 0.3)] = [0.1, 0.3]
    assert np.allclose(np.ravel(coherent(RULE, _degree(DEGREES))), [0.1, 0.3])


def test_union_bounds() -> None:
    """Without the intersection, P(A or B) lies in [max, min(1, sum)]."""
    # Disjunction of two events, parsed into an 'or' tree
    node = parse_antecedent("x is a or y is b")
    # Degrees 0.4 and 0.5: the union lies in [max, min(1, sum)] = [0.5, 0.9]
    assert np.allclose(np.ravel(coherent(node, _degree({("x", "a"): 0.4, ("y", "b"): 0.5}))), [0.5, 0.9])
    # With degrees 0.7 and 0.6 the upper bound saturates at 1: [0.7, min(1, 1.3)] = [0.7, 1.0]
    assert np.allclose(np.ravel(coherent(node, _degree({("x", "a"): 0.7, ("y", "b"): 0.6}))), [0.7, 1.0])


def test_partition() -> None:
    """Under independence a partitioned variable takes one term: two terms never hold together, either is a sum."""
    # Partition of x into three exclusive terms with degrees 0.2, 0.5 and 0.3 (they sum to 1)
    parts, degrees = {"x": ("low", "medium", "high")}, {("x", "low"): 0.2, ("x", "medium"): 0.5, ("x", "high"): 0.3}
    # Two exclusive terms never hold together, so their conjunction has probability 0
    both = independent(parse_antecedent("x is low and x is high"), _degree(degrees), parts)
    # Exclusive terms are disjoint, so the disjunction has probability 0.2 + 0.3 = 0.5
    either = independent(parse_antecedent("x is low or x is high"), _degree(degrees), parts)
    # Both checks: the impossible conjunction gives 0 and the disjunction gives 0.5
    assert both[0] == 0 and np.isclose(either[0], 0.5)


def test_weights() -> None:
    """The weight bounds reduce to the weights for point supports; the robust order follows from the bounds."""
    # Priors p_i (summing to 1) and expected outputs q_i for three experts
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.6, 0.9, 0.3])
    # Coherent bounds with equal lower and upper supports, so the interval collapses to a point
    lo, hi = weight_bounds(p, q, q)
    # For point supports the bounds equal the posterior weights, which sum to 1
    assert np.allclose(lo, posterior(p, q)) and np.allclose(hi, lo) and np.isclose(lo.sum(), 1)
    # Expert 0 robustly beats expert 2 but not expert 1, whose interval overlaps it
    assert robust_order(p, q - 0.05, q + 0.05)[0, 2] and not robust_order(p, q - 0.05, q + 0.05)[0, 1]


def test_admissible_rankings() -> None:
    """Separate intervals allow one ranking; overlapping intervals allow both orders."""
    # Import the enumerator of admissible rankings used by this test
    from cpweights.robustness import admissible_rankings

    # Expert 0 lies in [0.5, 1.0] and expert 1 in [0, 0.4]: only the order (0, 1) is admissible
    assert admissible_rankings(np.array([0.5, 0.0]), np.array([1.0, 0.4])) == [(0, 1)]
    # Overlapping intervals [0.2, 0.6] and [0.3, 0.5]: both orders are admissible
    assert len(admissible_rankings(np.array([0.2, 0.3]), np.array([0.6, 0.5]))) == 2
    # Intervals touching at one end admit only the strict order that keeps them apart
    assert admissible_rankings(np.array([0.3, 0.5]), np.array([0.5, 0.7])) == [(1, 0)]
    # Two equal points admit no strict order
    assert admissible_rankings(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == []
