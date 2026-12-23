"""Conditional probability of an antecedent given an expert, :math:`P(A \\mid H_i)`.

Only the marginal assessments :math:`a_{ij} = P(F_j \\mid H_i)` are given. The
probability of a compound antecedent is then either

* bounded from the marginals only (`coherent`, methods ``coherent-*``): the smallest and the largest
  probability over every joint distribution of the events that matches the degrees, found exactly by
  linear programming, or
* computed exactly under conditional independence of the property events given :math:`H_i`
  (`independent`, methods ``product`` and ``noisy-OR``), as the sum over the same atoms of the products of
  the degrees.

When the terms of a linguistic variable form a Ruspini partition, they are mutually exclusive and
exhaustive claims: the variable takes exactly one term, so a set of its terms has probability equal
to the sum of their degrees. Without partition every property event is a separate true/false claim.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from itertools import product

import numpy as np
from scipy.optimize import linprog

from .defaults import DEFAULTS
from .logic import BOOLEAN, Event, Node, events, fold

# Weighted objective: pairs $(c_k, A_k)$ of a coefficient and an antecedent, read as $\sum_k c_k 1[A_k]$
Objective = list[tuple[float, Node]]


def _key(ev: Event, partitions: Mapping[str, tuple[str, ...]]) -> Hashable:
    """Key of an event: its variable when partitioned, else the event itself.

    >>> _key(("x", "low"), {"x": ("low", "high")}), _key(("x", "low"), {})
    ('x', ('x', 'low'))

    :param ev: property event
    :param partitions: partitioned variables
    :returns: the key
    """
    # Partitioned variable: all its terms share the key ev[0]; a free event is its own key
    return ev[0] if ev[0] in partitions else ev


def _domain(key: Hashable, partitions: Mapping[str, tuple[str, ...]]) -> frozenset:
    """Values of a key: the terms of a partitioned variable, or True and False.

    >>> sorted(_domain("x", {"x": ("low", "high")})), sorted(_domain(("x", "low"), {}))
    (['high', 'low'], [False, True])

    :param key: key from :func:`_key`
    :param partitions: partitioned variables
    :returns: its values
    """
    # A partitioned variable takes one of its terms; a free event is True or False
    return frozenset(partitions[key]) if isinstance(key, str) else frozenset((True, False))


def _terms(node: Node | Objective) -> Objective:
    """Objective as a list of (coefficient, antecedent) pairs: a single antecedent counts with coefficient 1.

    >>> from cpweights.logic import parse_antecedent
    >>> a = parse_antecedent("x is low")
    >>> _terms(a) == [(1.0, a)], _terms([(0.5, a)]) == [(0.5, a)]
    (True, True)

    :param node: one antecedent tree, or a list of (coefficient, antecedent) pairs
    :returns: list of (coefficient, antecedent) pairs
    """
    # A list is already a weighted objective; a tree is one antecedent with coefficient 1
    return list(node) if isinstance(node, list) else [(1.0, node)]


def _atoms(
    node: Node | Objective,
    degree: Callable[[Event], np.ndarray],
    partitions: Mapping[str, tuple[str, ...]],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Atoms of the keys of an objective, its value on each atom and the degrees of every value of every key.

    An atom :math:`\\omega` fixes the value of every key: the term :math:`t_v(\\omega)` of a partitioned variable
    :math:`v` (Type included), or the truth of a free event.

    >>> from cpweights.logic import parse_antecedent
    >>> a = {("p", "high"): np.array([0.8]), ("r", "low"): np.array([0.3])}
    >>> atoms, phi, marginals = _atoms(parse_antecedent("p is high and r is low"), a.__getitem__, {})
    >>> atoms.tolist(), phi.tolist(), [m.round(1).tolist() for m in marginals]  # values False, True of each event
    ([[0, 0], [0, 1], [1, 0], [1, 1]], [0.0, 0.0, 0.0, 1.0], [[[0.2, 0.8]], [[0.7, 0.3]]])

    :param node: antecedent tree, or a list of (coefficient, antecedent) pairs
    :param degree: (n,) membership degrees of an event for n experts
    :param partitions: partitioned variables with all their terms
    :returns: atoms as value indices (atoms, keys); :math:`\\phi(\\omega) = \\sum_k c_k 1[A_k]` on each atom; for each
        key, the degrees of its values as an (n, values) array
    """
    # Pairs $(c_k, A_k)$ of the objective; a single antecedent is the pair (1, A)
    objective: Objective = _terms(node)
    # Property events of all the antecedents
    evs: set[Event] = set().union(*(events(a) for _, a in objective))
    # Keys the antecedents depend on (a partitioned variable or a free event), in a fixed order
    keys: list[Hashable] = sorted({_key(e, partitions) for e in evs}, key=repr)
    # Values of each key in a fixed order: terms of a partitioned variable, or False and True
    values: list[list[object]] = [sorted(_domain(k, partitions), key=repr) for k in keys]
    # Number of atoms, the product of the numbers of values of the keys
    size: int = int(np.prod([len(v) for v in values]))
    # Refuse a table too large for memory, e.g. many free events, instead of building it
    if size > DEFAULTS["max_atoms"]:
        # Name the size and the way out: exclusive terms give one key per variable
        raise ValueError(f"{size} atoms exceed max_atoms = {DEFAULTS['max_atoms']}; use exclusive terms (partition)")
    # Atoms $\omega=(t_1,\ldots,t_6,T)$: every combination of value indices, one row per atom, shape (atoms, keys)
    atoms: np.ndarray = np.array(list(product(*(range(len(v)) for v in values))), dtype=int).reshape(-1, len(keys))

    # Helper: whether an event holds on each atom
    def holds(ev: Event) -> np.ndarray:
        """Truth of an event on every atom, shape (atoms,)."""
        # Position of the event's key among the keys
        k: int = keys.index(_key(ev, partitions))
        # The event holds where $t_v(\omega)=t$ (partitioned key) or where it is True (free event)
        return atoms[:, k] == values[k].index(ev[1] if ev[0] in partitions else True)

    # $\phi(\omega)=\sum_k c_k\,1[A_k\text{ holds in }\omega]$, each antecedent evaluated by the Boolean connectives
    phi: np.ndarray = sum(c * np.asarray(fold(a, holds, BOOLEAN), dtype=float) for c, a in objective)
    # Degrees $a_{ivt}$ of every value of every key, (n, values): the terms of a variable, or 1 - a and a of an event
    marginals: list[np.ndarray] = [
        (
            np.column_stack([degree((key, t)) for t in vals])
            if key in partitions
            else np.column_stack([1 - degree(key), degree(key)])
        )
        for key, vals in zip(keys, values, strict=True)
    ]
    # Atoms, objective on the atoms and degrees of the values
    return atoms, phi, marginals


def coherent(
    node: Node | Objective,
    degree: Callable[[Event], np.ndarray],
    partitions: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact coherent bounds of :math:`P(A \\mid H_i)` from the marginal assessments only.

    More generally, ``node`` can be a list of pairs :math:`(c_k, A_k)`: the bounds are then those of the
    expectation :math:`\\sum_k c_k P(A_k \\mid H_i)`, with :math:`\\phi(\\omega) = \\sum_k c_k 1[A_k \\text{ holds in }
    \\omega]` in the objective. With disjoint antecedents, one per output term, and :math:`c_k` the centroid of the
    term, this is the coherent interval of the expected output :math:`G_i`.

    An atom :math:`\\omega` fixes the value of every key of the antecedent: the term :math:`t_v(\\omega)` of a
    partitioned variable :math:`v` (Type included), or the truth of a free event. A joint distribution is a vector
    :math:`x = (x_\\omega)`, and :math:`\\phi(\\omega) = 1` when :math:`A` holds in :math:`\\omega`, 0 otherwise.
    For each expert :math:`e_i` the bounds are the two linear programs

    .. math::

        \\ell_i = \\min_x \\sum_\\omega \\phi(\\omega)\\, x_\\omega, \\qquad
        u_i = \\max_x \\sum_\\omega \\phi(\\omega)\\, x_\\omega,

        \\text{subject to}\\quad x_\\omega \\ge 0, \\qquad \\sum_\\omega x_\\omega = 1, \\qquad
        \\sum_{\\omega:\\, t_v(\\omega) = t} x_\\omega = a_{ivt} \\ \\text{for every key } v \\text{ and value } t.

    For a free event the value :math:`t` is True and :math:`a_{ivt}` is its degree. The constraint of the first
    value of each key follows from the others and from :math:`\\sum_\\omega x_\\omega = 1`, so it is left out.
    The atoms are exponential in the number of keys: ponytail, fine for the six variables of the case
    study (31250 atoms with exclusive terms); a column-generation LP is the upgrade for much larger rule bases.

    >>> from cpweights.logic import parse_antecedent
    >>> a = {("p", "high"): np.array([0.8]), ("r", "low"): np.array([0.3])}
    >>> [b.round(3).tolist() for b in coherent(parse_antecedent("p is high and r is low"), a.__getitem__)]
    [[0.1], [0.3]]
    >>> a = {("x", "low"): np.array([0.2]), ("x", "medium"): np.array([0.5]), ("x", "high"): np.array([0.3])}
    >>> [b.round(3).tolist() for b in coherent(parse_antecedent("x is low or x is high"), a.__getitem__)]
    [[0.3], [0.5]]
    >>> parts = {"x": ("low", "medium", "high")}  # exclusive terms: the union is the sum
    >>> [b.round(3).tolist() for b in coherent(parse_antecedent("x is low or x is high"), a.__getitem__, parts)]
    [[0.5], [0.5]]
    >>> g = [(c, parse_antecedent(f"x is {t}")) for c, t in [(0.0, "low"), (0.5, "medium"), (1.0, "high")]]
    >>> [b.round(3).tolist() for b in coherent(g, a.__getitem__, parts)]  # expected value 0.5*0.5 + 1*0.3
    [[0.55], [0.55]]

    :param node: antecedent tree (a rule, or the union of several rules from :func:`~cpweights.logic.union`), or a
        list of (coefficient, antecedent) pairs
    :param degree: (n,) membership degrees of an event for n experts
    :param partitions: partitioned variables with all their terms
    :returns: lower and upper bounds, each of shape (n,)
    :raises ValueError: when the degrees of an expert admit no joint distribution
    """
    # Atoms, objective $\phi(\omega)$ and degrees of every value of every key
    atoms, truth, marginals = _atoms(node, degree, partitions or {})
    # First constraint row, $\sum_\omega x_\omega=1$; one row per key value follows, except the first of each key
    rows: list[np.ndarray] = [np.ones(len(atoms))]
    # Right-hand side of $\sum_\omega x_\omega=1$, one (n,) array per row: 1 for every expert
    rhs: list[np.ndarray] = [np.ones(len(marginals[0]))]
    # Add the marginal constraints of each key
    for k, a in enumerate(marginals):
        # Skip the first value of each key: the total-probability row already implies it
        for j in range(1, a.shape[1]):
            # Left-hand side of $\sum_{\omega:\,t_v(\omega)=t}x_\omega=a_{ivt}$: indicator of $t_v(\omega)=t$
            rows.append((atoms[:, k] == j).astype(float))
            # Right-hand side $a_{ivt}$: degree of the term, or of the free event for its value True
            rhs.append(a[:, j])
    # Constraint matrix (rows, atoms) and right-hand sides (rows, n)
    A: np.ndarray = np.array(rows)
    # Stack the right-hand sides, one column per expert
    b: np.ndarray = np.array(rhs)
    # $\ell_i$ for every expert, filled below
    lo: np.ndarray = np.zeros(b.shape[1])
    # $u_i$ for every expert, same shape
    hi: np.ndarray = np.zeros(b.shape[1])
    # Two linear programs per expert, since each expert has its own degrees
    for i in range(b.shape[1]):
        # $\ell_i=\min_{x}\sum_\omega\phi(\omega)\,x_\omega$ and $u_i=\max_{x}\sum_\omega\phi(\omega)\,x_\omega$,
        # with $x_\omega\ge0$; the maximum is computed as minus the minimum with $-\phi(\omega)$
        # Dual simplex: exact vertex optima; interior point would leave errors near 1e-8, above tie_tolerance
        low, high = (linprog(c, A_eq=A, b_eq=b[:, i], bounds=(0, None), method="highs-ds") for c in (truth, -truth))
        # Degrees that no joint distribution matches (for example terms of a partition not summing to 1)
        if low.status != 0 or high.status != 0:
            # Report the expert whose degrees are inconsistent
            raise ValueError(f"degrees of expert {i} admit no joint distribution: {low.message}")
        # Store $\ell_i$ and $u_i$ for this expert
        lo[i], hi[i] = low.fun, -high.fun
    # Clip both bounds to [0, 1] against rounding noise of the solver
    return np.clip(lo, 0, 1), np.clip(hi, 0, 1)


def independent(
    node: Node | Objective,
    degree: Callable[[Event], np.ndarray],
    partitions: Mapping[str, tuple[str, ...]] | None = None,
) -> np.ndarray:
    """:math:`P(A \\mid H_i)` under conditionally independent events, computed exactly.

    Under independence the probability of an atom is the product of the degrees of its values,
    :math:`p^\\perp_\\omega = \\prod_v a_{i v t_v(\\omega)}`, so :math:`P(A \\mid H_i) = \\sum_\\omega \\phi(\\omega)\\,
    p^\\perp_\\omega`, on the same atoms as :func:`coherent`. Each partitioned variable takes exactly one term.

    >>> from cpweights.logic import parse_antecedent
    >>> a = {("p", "high"): np.array([0.8]), ("r", "low"): np.array([0.3])}
    >>> independent(parse_antecedent("p is high and r is low"), a.__getitem__).round(3).tolist()
    [0.24]
    >>> g = [(0.25, parse_antecedent("p is high and r is low")), (1.0, parse_antecedent("p is high and not r is low"))]
    >>> independent(g, a.__getitem__).round(3).tolist()  # 0.25 * 0.24 + 1 * 0.56
    [0.62]

    :param node: antecedent tree, or a list of (coefficient, antecedent) pairs: the result is then
        :math:`\\sum_k c_k P(A_k \\mid H_i)`
    :param degree: (n,) membership degrees of an event for n experts
    :param partitions: partitioned variables with all their terms
    :returns: (n,) probabilities
    """
    # Atoms, objective $\phi(\omega)$ and degrees of every value of every key
    atoms, phi, marginals = _atoms(node, degree, partitions or {})
    # $p^\perp_\omega=\prod_v a_{ivt_v(\omega)}$: product over the keys of the degree of each atom's value, (n, atoms)
    p: np.ndarray = np.prod([a[:, atoms[:, k]] for k, a in enumerate(marginals)], axis=0)
    # $\sum_\omega\phi(\omega)\,p^\perp_\omega$ for every expert
    return p @ phi
