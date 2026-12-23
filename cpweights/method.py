"""Conditional-probability weighting of experts.

Pipeline: rule supports :math:`s_{ri}` -> aggregation of the rules with a common
consequent :math:`s_{i\\lambda}` -> expected output :math:`G_i`, the sum of the centroids :math:`g(\\lambda)`
times the probabilities :math:`P(A_\\lambda \\mid H_i)` -> final weights :math:`\\pi_i \\propto p_i G_i`
and their bounds. The expected output of each expert is passed around as ``q`` (``q_lo``, ``q_hi``).
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import TypedDict

import numpy as np

from .defaults import DEFAULTS
from .logic import Node, union
from .model import Model
from .probability import Objective, coherent, independent


class Method(StrEnum):
    """Aggregation of the rules sharing a consequent.

    >>> Method("coherent-pessimistic") is Method.PESSIMISTIC, Method.MAX_NORM == "max-normalized"
    (True, True)
    >>> [str(m) for m in Method]
    ['max-normalized', 'noisy-OR', 'product', 'coherent-pessimistic', 'coherent-optimistic']
    """

    # Min/max connectives and maximum over rules, supports divided by their sum within each expert
    MAX_NORM = "max-normalized"
    # Rule supports under independent events (exact), noisy-OR union (Pearl 1988)
    NOISY_OR = "noisy-OR"
    # Probability of the union when all property events are independent given H_i (exact)
    PRODUCT = "product"
    # Interval of the union from the marginals only; point weights at the lower
    # ends l_i: each expert counts with the support it is guaranteed
    PESSIMISTIC = "coherent-pessimistic"
    # Same interval; point weights at the upper ends u_i: each expert counts with its best support
    OPTIMISTIC = "coherent-optimistic"


# Method names as plain strings
METHODS: tuple[str, ...] = tuple(m.value for m in Method)
# Methods with interval supports; they share the interval and differ in the point weights only
COHERENT: tuple[str, ...] = (Method.PESSIMISTIC.value, Method.OPTIMISTIC.value)


class Result(TypedDict):
    """Supports and weights produced by one aggregation method; point methods have equal bounds."""

    method: str
    label_lo: np.ndarray | None  # (n, L) support of each output label
    label_hi: np.ndarray | None
    q_lo: np.ndarray  # (n,) lower expected output G_i of each expert (the name q is kept in the saved CSV columns)
    q_hi: np.ndarray  # (n,) upper expected output of each expert
    w_lo: np.ndarray  # (n,) individual weight bounds
    w_hi: np.ndarray
    weights: np.ndarray  # (n,) point weights, at q_lo (pessimistic) or q_hi (optimistic)


class Engine:
    """Support of groups of rules for a model.

    >>> from cpweights.model import load_model
    >>> engine = Engine(load_model("examples/human_only.json"))
    >>> engine.support(engine.group(["VeryHigh"]), engine.model.matrix, "max-normalized")[0].round(3).tolist()
    [0.147, 0.118, 0.106, 0.147]
    """

    def __init__(self, model: Model) -> None:
        """Keep the model.

        >>> from cpweights.model import load_model
        >>> model = load_model("examples/human_only.json")
        >>> Engine(model).model is model
        True

        :param model: the model whose rules are evaluated
        """
        # Keep a reference to the model, whose rules are evaluated
        self.model = model

    def group(self, labels: Iterable[str]) -> tuple[int, ...]:
        """Rules whose consequent is one of the given labels.

        >>> from cpweights.model import load_model
        >>> Engine(load_model("examples/human_only.json")).group(["VeryLow", "Low"])
        (0, 1, 2, 3, 4, 5, 6, 7)

        :param labels: output labels
        :returns: rule indices
        """
        # Labels as a set, for fast membership tests
        wanted = set(labels)
        # Indices of the rules whose consequent is one of the wanted labels, in rule order
        return tuple(r for r, rule in enumerate(self.model.rules) if rule["label"] in wanted)

    def support(self, group: tuple[int, ...], M: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
        """Support of the union of the antecedents of a group of rules, for every expert.

        >>> from cpweights.model import load_model
        >>> engine = Engine(load_model("examples/human_only.json"))
        >>> group = engine.group(["Medium", "High", "VeryHigh"])
        >>> lo, hi = engine.support(group, engine.model.matrix, "coherent-pessimistic")
        >>> lo.round(3).tolist(), hi.round(3).tolist()
        ([0.78, 0.911, 0.747, 0.0], [0.853, 1.0, 0.853, 0.041])

        :param group: rule indices
        :param M: membership matrix (n, E)
        :param method: one of :class:`Method`
        :returns: lower and upper support, each of shape (n,)
        :raises ValueError: on an unknown method
        """
        # No rule in the group: the union is the impossible event, so both bounds are 0
        if not group:
            # A zero support for every expert, one value per expert (n,)
            zero = np.zeros(len(M))
            # Lower and upper support are both zero
            return zero, zero
        # Dispatch on the aggregation method; each branch computes the support of the union
        match method:
            # Standard fuzzy benchmark: min within a rule, max over rules, on the firing strengths
            case Method.MAX_NORM:
                # Firing strengths of the rules in the group, then the maximum over them for each expert
                s = self.model.firing(M)[:, list(group)].max(axis=1)
            # Noisy-OR union of the rules (Pearl 1988): 1 - prod(1 - s_r) of their supports
            case Method.NOISY_OR:
                # Per-rule probabilities of the antecedents, combined as one minus the product of their complements
                s = 1 - np.prod([1 - self._independent((r,), M) for r in group], axis=0)
            # Probability of the union when all events are conditionally independent given H_i (exact)
            case Method.PRODUCT:
                # Exact probability of the union of the group's antecedents under independence
                s = self._independent(group, M)
            # Exact interval from the marginals only, by linear programming over the joint distributions
            case Method.PESSIMISTIC | Method.OPTIMISTIC:
                # Lower and upper bounds of the union over every joint distribution matching the degrees
                return coherent(self._union(group), lambda e: M[:, self.model.column[e]], self.model.partitions)
            # Any other value is not a known method
            case _:
                # Report the unknown method and list the valid ones
                raise ValueError(f"unknown method {method!r}, choose from {METHODS}")
        # Point methods have equal lower and upper support
        return s, s

    def expected(self, M: np.ndarray, method: str, g: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """Expected output :math:`G_i = \\sum_\\lambda g(\\lambda)\\, P(A_\\lambda \\mid H_i)` of every expert.

        The rule base is resolved (:func:`~cpweights.logic.resolve`): the antecedents :math:`A_\\lambda` of different
        output terms are disjoint and cover every case, so the supports of the terms form a distribution and
        :math:`G_i` is its mean. ``product`` estimates it under independent events and ``coherent-*`` bound it
        exactly by linear programming (one LP with the objective :math:`\\sum_\\lambda g(\\lambda) 1[A_\\lambda]`, not
        a sum of separate bounds). ``max-normalized`` and ``noisy-OR`` plug in their own term supports, which need
        not form a distribution, and divide them by their sum.

        >>> from cpweights.model import load_model
        >>> engine = Engine(load_model("examples/human_only.json"))
        >>> lo, hi = engine.expected(engine.model.matrix, "coherent-pessimistic", engine.model.centroids)
        >>> lo.round(3).tolist(), hi.round(3).tolist()
        ([0.635, 0.704, 0.61, 0.235], [0.712, 0.771, 0.679, 0.265])
        >>> engine.expected(engine.model.matrix, "noisy-OR", engine.model.centroids)[0].round(3).tolist()
        [0.669, 0.763, 0.653, 0.237]

        :param M: membership matrix (n, E)
        :param method: one of :class:`Method`
        :param g: value of each output term
        :returns: lower and upper expected output, each of shape (n,)
        :raises ValueError: on an unknown method
        """
        # Rules of each output term, in the order of the terms
        groups: dict[str, tuple[int, ...]] = {lab: self.group([lab]) for lab in self.model.labels}
        # Objective pairs $(g(\\lambda), A_\\lambda)$ for the terms that have rules; the others have support 0
        objective: Objective = [(g[lab], self._union(grp)) for lab, grp in groups.items() if grp]
        # Degrees of an event for every expert, read from the membership matrix
        degree = lambda e: M[:, self.model.column[e]]  # noqa: E731
        # Dispatch on the method; each branch computes $G_i$ or its bounds
        match method:
            # Exact expectation under conditionally independent events
            case Method.PRODUCT:
                # $\\sum_\\lambda g(\\lambda)\\,P^\\perp(A_\\lambda\\mid H_i)$
                s = independent(objective, degree, self.model.partitions)
            # Exact bounds of the expectation over every joint distribution matching the degrees
            case Method.PESSIMISTIC | Method.OPTIMISTIC:
                # $\\underline{G}_i$ and $\\overline{G}_i$ from one pair of linear programs per expert
                return coherent(objective, degree, self.model.partitions)
            # Max or noisy-OR supports divided by their sum within each expert, so that $G_i$ is a mean of the centroids
            case Method.MAX_NORM | Method.NOISY_OR:
                # Support of each term by the method, one row per term (L, n)
                sup: np.ndarray = np.array([self.support(grp, M, method)[0] for grp in groups.values()])
                # Value of each term, in the same order (L, 1)
                val: np.ndarray = np.array([[g[lab]] for lab in groups])
                # $\sum_\lambda g(\lambda)\,s_{i\lambda}/\sum_\lambda s_{i\lambda}$
                s = (val * sup).sum(axis=0) / sup.sum(axis=0)
            # Any other value is not a known method
            case _:
                # Report the unknown method and list the valid ones
                raise ValueError(f"unknown method {method!r}, choose from {METHODS}")
        # Point methods have equal lower and upper values
        return s, s

    def _independent(self, group: tuple[int, ...], M: np.ndarray) -> np.ndarray:
        """Probability of a union of antecedents under conditionally independent events.

        >>> from cpweights.model import load_model
        >>> engine = Engine(load_model("examples/human_only.json"))
        >>> engine._independent((6, 7), engine.model.matrix).round(3).tolist()
        [0.147, 0.009, 0.131, 0.928]

        :param group: rule indices
        :param M: membership matrix (n, E)
        :returns: (n,) probabilities
        """
        # Exact probability of the union under conditionally independent events
        return independent(self._union(group), lambda e: M[:, self.model.column[e]], self.model.partitions)

    def _union(self, group: tuple[int, ...]) -> Node:
        """Union of the antecedents in a group of rules.

        >>> from cpweights.model import load_model
        >>> Engine(load_model("examples/human_only.json"))._union((0,))[0]
        'or'

        :param group: rule indices
        :returns: antecedent tree
        """
        # Union of the antecedent trees of the rules in the group
        return union(self.model.rules[r]["antecedent"] for r in group)


def posterior(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Final weights :math:`\\pi_i = p_i q_i / \\sum_k p_k q_k`, with :math:`q_i` the expected output.

    The denominator is positive: every output term has a positive centroid and one assessment always holds, so
    :math:`G_i > 0` for every expert.

    >>> posterior(np.array([0.5, 0.5]), np.array([0.6, 0.2])).round(3).tolist()
    [0.75, 0.25]

    :param p: initial probabilities :math:`p_i`
    :param q: expected outputs :math:`G_i` (or one of their ends)
    :returns: weights summing to 1
    """
    # Each prior times the expected output of its expert, divided by the sum of these products
    return p * q / (p @ q)


def point_support(method: str, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    """Expected output used for the point weights: the upper end for the optimistic method, else the lower end.

    Pessimistic: each expert counts with the expected output it is guaranteed; optimistic: with its best one. Point
    methods have equal ends.

    >>> lo, hi = np.array([0.4]), np.array([0.9])
    >>> point_support("coherent-optimistic", lo, hi).tolist(), point_support("coherent-pessimistic", lo, hi).tolist()
    ([0.9], [0.4])

    :param method: one of :class:`Method`
    :param q_lo: lower expected outputs :math:`\\ell_i`
    :param q_hi: upper expected outputs :math:`u_i`
    :returns: (n,) values
    """
    # Optimistic uses each expert's best value u_i; pessimistic uses the guaranteed one l_i
    return q_hi if method == Method.OPTIMISTIC else q_lo


def weight_bounds(p: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Individual sharp bounds of the weights when :math:`G_i \\in [\\ell_i, u_i]`.

    For point values both bounds coincide with the weights of :func:`posterior`.

    >>> [w.round(3).tolist() for w in weight_bounds(np.array([0.5, 0.5]), np.array([0.6, 0.1]), np.array([0.8, 0.3]))]
    [[0.667, 0.111], [0.889, 0.333]]

    :param p: initial probabilities
    :param q_lo: lower expected outputs :math:`\\ell_i`
    :param q_hi: upper expected outputs :math:`u_i`
    :returns: lower and upper weight bounds
    """
    # Prior times lower support (pl) and prior times upper support (pu) for each expert
    pl, pu = p * q_lo, p * q_hi
    # Denominators of the bounds: own term plus the others' upper terms (lower bound) or lower terms (upper)
    den_lo, den_hi = pl + pu.sum() - pu, pu + pl.sum() - pl
    # Lower bounds pl / den_lo and upper bounds pu / den_hi, zero where the denominator is zero
    return (
        np.divide(pl, den_lo, out=np.zeros_like(pl), where=den_lo > 0),
        np.divide(pu, den_hi, out=np.zeros_like(pu), where=den_hi > 0),
    )


def robust_order(p: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    """Pairs ranked the same way for every admissible assessment.

    >>> robust_order(np.array([0.5, 0.5]), np.array([0.6, 0.1]), np.array([0.8, 0.3])).tolist()
    [[False, True], [False, False]]

    :param p: initial probabilities
    :param q_lo: lower expected outputs
    :param q_hi: upper expected outputs
    :returns: (n, n) Boolean matrix, True where expert i is above expert j
    """
    # Entry (i, j) is True when p_i l_i beats p_j u_j by more than the tie tolerance
    return (p * q_lo)[:, None] > (p * q_hi)[None, :] + DEFAULTS["tie_tolerance"]


def evaluate(
    model: Model,
    method: str,
    *,
    M: np.ndarray | None = None,
    engine: Engine | None = None,
    labels: bool = True,
) -> Result:
    """Run the whole weighting pipeline with one aggregation method.

    >>> from cpweights.model import load_model
    >>> model = load_model("examples/human_only.json")
    >>> [evaluate(model, m)["weights"].round(3).tolist() for m in COHERENT]
    [[0.291, 0.322, 0.279, 0.108], [0.293, 0.318, 0.28, 0.109]]
    >>> round(float(evaluate(model, "max-normalized")["w_lo"][0]), 3)
    0.275

    :param model: the model
    :param method: one of :class:`Method`
    :param M: membership matrix (defaults to the model's)
    :param engine: engine to reuse
    :param labels: also compute the support of every output label
    :returns: supports and weights
    """
    # Default to the model's degree matrix when none is given
    M = model.matrix if M is None else M
    # Reuse the engine passed in by the caller, or create one for this model
    engine = engine or Engine(model)
    # Support of each output label
    label_lo = label_hi = None
    # Supports of the output labels are computed only when requested
    if labels:
        # Lower and upper support of each output label, one call per label in model order
        lo, hi = zip(
            *(engine.support(engine.group([lab]), M, method) for lab in model.labels),
            strict=True,
        )
        # Stack the per-label supports as columns: shape (n, L)
        label_lo, label_hi = np.column_stack(lo), np.column_stack(hi)
    # Expected output G_i of each expert, with the centroids of the output terms as their values
    q_lo, q_hi = engine.expected(M, method, model.centroids)
    # Initial probabilities p_i of the experts
    p = model.priors
    # Lower and upper weight bounds of each expert
    w_lo, w_hi = weight_bounds(p, q_lo, q_hi)
    # Result dictionary; the point weights use q_lo or q_hi depending on the method
    return Result(
        method=method,
        label_lo=label_lo,
        label_hi=label_hi,
        q_lo=q_lo,
        q_hi=q_hi,
        w_lo=w_lo,
        w_hi=w_hi,
        weights=posterior(p, point_support(method, q_lo, q_hi)),
    )
