"""Model definition: variables, output labels, rules and experts, loaded from JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import skfuzzy as fuzz
from scipy.stats import norm

from .defaults import DEFAULTS
from .logic import ZADEH, Event, Rule, events, fold, parse_rule, resolve

# Built-in crisp variable holding the expert type, used by type-specific rules.
TYPE_VAR: str = "type"


class ExpertKind(StrEnum):
    """Expert type, the values of the crisp variable :data:`TYPE_VAR`.

    >>> ExpertKind("AI") is ExpertKind.AI, ExpertKind.H == "H", [str(k) for k in ExpertKind]
    (True, True, ['AI', 'H'])
    """

    # Artificial-intelligence reviewer
    AI = "AI"
    # Human reviewer
    H = "H"


# Expert types as plain strings, the order of the type events
EXPERT_TYPES: tuple[str, ...] = tuple(k.value for k in ExpertKind)


def membership(x: np.ndarray | float, points: tuple[float, ...], sigma: float = 0.0) -> np.ndarray:
    """Membership function of a term: measurement error (2 points), triangle (3) or trapezoid (4).

    Two points ``(a, b)`` read the term as the interval ``[a, b)`` of the true value ``z`` in [0, 1]. The score is
    ``x = z + e`` with Gaussian error ``e`` of standard deviation ``sigma`` and ``z`` a priori uniform on [0, 1], and
    the degree is ``P(a <= z < b | x)``. ``sigma = 0`` gives the crisp interval. Three or four points give the
    triangular or trapezoidal functions of scikit-fuzzy (``trimf`` / ``trapmf``); repeated points give shoulders.

    >>> membership(0.6, (0.25, 0.75), 0.1).round(3).tolist(), membership(0.6, (0.75, 1.0), 0.1).round(3).tolist()
    ([0.933], [0.067])
    >>> membership([0.2, 0.75, 1.0], (0.75, 1.0)).tolist()  # sigma 0: crisp interval, 1 included in the last term
    [0.0, 1.0, 1.0]
    >>> membership([0.0, 0.25, 0.5, 1.0], (0.0, 0.5, 1.0)).tolist()
    [0.0, 0.5, 1.0, 0.0]
    >>> membership([0.1, 0.5, 0.9], (0.0, 0.2, 0.8, 1.0)).round(3).tolist()
    [0.5, 1.0, 0.5]
    >>> membership(0.85, (0.5, 1.0, 1.0)).round(3).tolist()  # right shoulder, scalar input
    [0.7]

    :param x: scores where the function is evaluated
    :param points: interval ``(a, b)``, or breakpoints ``(a, b, c)`` or ``(a, b, c, d)``
    :param sigma: standard deviation of the error of the score, used by the two-point form only
    :returns: membership degrees in [0, 1]
    """
    # Make x a float array of at least one dimension, so that scalars and lists work with skfuzzy
    x = np.atleast_1d(np.asarray(x, dtype=float))
    # Three breakpoints give a triangle (trimf), four give a trapezoid (trapmf)
    if len(points) != 2:
        # Classic piecewise-linear functions of scikit-fuzzy
        return fuzz.trimf(x, list(points)) if len(points) == 3 else fuzz.trapmf(x, list(points))
    # Two points: the interval [a, b) of the true value
    a, b = points
    # Without error the degree is crisp; the upper end 1 belongs to the last interval
    if sigma <= 0:
        # 1 inside [a, b), or at b when b closes the universe [0, 1]
        return ((x >= a) & ((x < b) | ((b >= 1.0) & (x <= b)))).astype(float)
    # Probability that the true value lies in [a, b), given the score, truncated to the universe [0, 1]
    inside: np.ndarray = norm.cdf((b - x) / sigma) - norm.cdf((a - x) / sigma)
    # Probability that the true value lies in [0, 1] at all, the normalising constant of the truncation
    total: np.ndarray = norm.cdf((1.0 - x) / sigma) - norm.cdf(-x / sigma)
    # Degree of the term: the share of the posterior mass of z that falls in [a, b)
    return inside / total


class Expert(TypedDict):
    """A human (``H``) or artificial (``AI``) expert and its assessments."""

    name: str
    kind: str
    prior: float | None
    scores: dict[str, float]  # crisp score per variable, mapped through the membership functions
    sigma: dict[str, float]  # standard deviation of the error of each score (two-point terms only)
    memberships: dict[Event, float]  # direct degrees a_ij, overriding the scores


@dataclass(frozen=True, eq=False)
class Model:
    """Everything needed to weight a group of experts.

    >>> m = load_model("examples/human_only.json")
    >>> m.name, [x["name"] for x in m.experts]
    ('human_only', ['B1', 'B2', 'B3', 'B4'])
    """

    name: str
    variables: dict[str, dict[str, tuple[float, ...]]]  # variable -> term -> membership-function points
    labels: dict[str, tuple[float, ...]]  # output label -> membership function on the output universe
    rules: tuple[Rule, ...]
    experts: tuple[Expert, ...]
    universe: np.ndarray  # output universe of the Mamdani benchmark
    partition: bool = DEFAULTS["partition"]  # terms of each variable are mutually exclusive and exhaustive claims
    label_sigma: float = DEFAULTS["score_sigma"]  # error of the two-point output terms, as for an unmeasured score
    sum_terms: bool = False  # fuzzy methods: degree of "at least t" as the sum of its terms instead of the maximum

    @cached_property
    def partitions(self) -> dict[str, tuple[str, ...]]:
        """Variables whose terms form a partition; the expert type always does.

        >>> load_model("examples/human_only.json").partitions["type"]
        ('AI', 'H')
        >>> load_model("examples/human_only.json", partition=False).partitions
        {'type': ('AI', 'H')}
        """
        # Partitioned variables with their terms as tuples; empty when the partition is switched off
        terms = {v: tuple(t) for v, t in self.variables.items()} if self.partition else {}
        # Add the expert type as a partitioned variable, so its terms AI and H are exclusive
        return terms | {TYPE_VAR: EXPERT_TYPES}

    @cached_property
    def centroids(self) -> dict[str, float]:
        """Centroid of the membership function of each output term on the output universe, as in the Mamdani benchmark.

        >>> {k: round(v, 3) for k, v in load_model("examples/human_only.json").centroids.items()}
        {'VeryLow': 0.099, 'Low': 0.246, 'Medium': 0.5, 'High': 0.754, 'VeryHigh': 0.901}
        """
        # Centroid $\int y\,\mu_\lambda(y)\,dy/\int\mu_\lambda(y)\,dy$ of each term, on the Mamdani grid
        return {
            lab: float(fuzz.defuzz(self.universe, membership(self.universe, pts, self.label_sigma), "centroid"))
            for lab, pts in self.labels.items()
        }

    @cached_property
    def events(self) -> tuple[Event, ...]:
        """All property events, including the crisp expert-type events.

        >>> evs = load_model("examples/human_only.json").events
        >>> len(evs), evs[0], evs[-1]
        (32, ('relevance', 'verylow'), ('type', 'H'))
        """
        # Events of the variables in declaration order, then the two expert-type events
        return tuple((v, t) for v, terms in self.variables.items() for t in terms) + tuple(
            (TYPE_VAR, k) for k in EXPERT_TYPES
        )

    @cached_property
    def column(self) -> dict[Event, int]:
        """Column of each event in :attr:`matrix`.

        >>> load_model("examples/human_only.json").column[("relevance", "high")]
        3
        """
        # Map each event to its column index in the matrix
        return {e: j for j, e in enumerate(self.events)}

    @cached_property
    def matrix(self) -> np.ndarray:
        """Expert-property matrix :math:`M = (a_{ij})`, one column per event.

        >>> M = load_model("examples/human_only.json").matrix
        >>> M.shape, M[0, 2:5].round(3).tolist()  # B1 on relevance medium, high, veryhigh
        ((4, 32), [0.027, 0.709, 0.265])
        """
        # Build the degree matrix a_ij, then project it; check=True raises if a partition does not sum to 1
        return self.project(
            np.array([[self._degree(x, e) for e in self.events] for x in self.experts]),
            check=True,
        )

    def project(self, M: np.ndarray, *, check: bool = False) -> np.ndarray:
        """Clip degrees to [0, 1] and rescale the terms of every partitioned variable to sum 1.

        >>> load_model("examples/human_only.json").project(np.full((1, 32), 0.4))[0, :5].round(3).tolist()
        [0.2, 0.2, 0.2, 0.2, 0.2]

        :param M: membership matrix (n, E)
        :param check: require the terms of every partitioned variable to already sum to 1 (Ruspini partition)
        :returns: the projected matrix
        :raises ValueError: if ``check`` is set and a partition does not sum to 1
        """
        # Clip the degrees into [0, 1]; np.clip returns a copy, so the input is not changed
        M = np.clip(M, 0.0, 1.0)
        # Rescale the terms of every partitioned variable so that they sum to 1 for each expert
        for var, terms in self.partitions.items():
            # Matrix columns of the terms of this variable
            cols = [self.column[(var, t)] for t in terms]
            # Sum of the term degrees of each expert, kept as a column so that it broadcasts
            total = M[:, cols].sum(axis=1, keepdims=True)
            # With check set, the terms must already sum to 1 (a Ruspini partition), otherwise raise an error
            _check(
                not check or np.allclose(total, 1, atol=1e-6),
                f"the terms of {var!r} must sum to 1 for every expert (Ruspini partition)",
            )
            # Divide the terms by their sum; an all-zero row is divided by 1, so it stays zero
            M[:, cols] /= np.where(total > 0, total, 1.0)
        # The projected matrix, with the same shape as the input
        return M

    @property
    def priors(self) -> np.ndarray:
        """Initial probabilities :math:`p_i` (uniform when none is given), normalised to sum 1.

        >>> load_model("examples/human_only.json").priors.tolist()
        [0.25, 0.25, 0.25, 0.25]
        """
        # Prior of each expert, None where no prior is given
        given = [x["prior"] for x in self.experts]
        # No prior given for any expert: use uniform priors p_i = 1 / n
        if all(p is None for p in given):
            # Uniform priors, summing to 1
            return np.full(len(given), 1 / len(given))
        # Priors given for some experts but not all cannot be compared, so this is an error
        _check(None not in given, "give a prior to every expert or to none")
        # Priors as a float array
        priors = np.array(given, dtype=float)
        # Every prior must be strictly positive, since each P(H_i) must be greater than 0
        _check(bool(priors.min() > 0), "priors must be positive")
        # Normalise the priors so that they sum to 1, as the probabilities of the H_i must
        return priors / priors.sum()

    def firing(self, M: np.ndarray | None = None) -> np.ndarray:
        """Standard fuzzy firing strength (min, max, ``1 - x``) of every rule.

        >>> S = load_model("examples/human_only.json").firing()
        >>> S.shape, S[0, 8:11].round(3).tolist()  # B1 on R9, R10 and R11
        ((4, 15), [0.106, 0.709, 0.073])

        :param M: membership matrix (defaults to :attr:`matrix`)
        :returns: (n, R) firing strengths
        """
        # Default to the model's own degree matrix when none is given
        M = self.matrix if M is None else M
        # Firing strength of each rule's antecedent (min, max, 1 - x), one column per rule: shape (n, R)
        return np.column_stack(
            [fold(r["antecedent"], lambda e: M[:, self.column[e]], ZADEH, self.sum_terms) for r in self.rules]
        )

    def _degree(self, expert: Expert, event: Event) -> float:
        """Membership degree :math:`a_{ij}` of an expert in a property event.

        >>> m = load_model("examples/human_only.json")
        >>> round(m._degree(m.experts[0], ("relevance", "high")), 3), m._degree(m.experts[0], ("type", "H"))
        (0.709, 1.0)

        :param expert: the expert
        :param event: the event ``(variable, term)``
        :returns: the degree in [0, 1]
        """
        # Split the event into its variable and its term
        var, term = event
        # Degrees given directly for this event override the scores
        if event in expert["memberships"]:
            # Use the given degree a_ij as it is
            return expert["memberships"][event]
        # The expert type is crisp: degree 1 for the expert's own type, 0 for the other type
        if var == TYPE_VAR:
            # Crisp type event: 1 when the expert's type equals the term, else 0
            return float(expert["kind"] == term)
        # Standard deviation of the error of this score: the expert's own, else the default
        sigma: float = expert["sigma"].get(var, DEFAULTS["score_sigma"])
        # Otherwise map the crisp score through the membership function of the term
        return float(membership(expert["scores"][var], self.variables[var][term], sigma)[0])


def load_model(path: str | Path, partition: bool | None = None) -> Model:
    """Load and validate a model; a top-level ``base`` key names a file whose content is inherited.

    >>> m = load_model("examples/human_only.json", partition=False)
    >>> m.partition, len(m.rules), len(m.universe)
    (False, 15, 501)

    :param path: JSON scenario file
    :param partition: override the ``partition`` key of the file
    :returns: the model
    :raises ValueError: on an inconsistent model
    """
    # Accept a string or a path object
    path = Path(path)
    # Read the JSON file into a dictionary
    data = _read(path)
    # Remove the optional 'base' key: the file it names is inherited
    base = data.pop("base", None)
    # A base file was named: it is merged under this file
    if base:
        # Read the base file from the same folder; the content of this file wins on conflicts
        data = _merge(_read(path.parent / base), data)
    # Model metadata, and the output labels as tuples of membership-function points
    meta, labels = data["model"], {k: tuple(v) for k, v in data["labels"].items()}
    # Linguistic variables: term -> membership-function points, as tuples
    variables = {v: {t: tuple(p) for t, p in terms.items()} for v, terms in data["variables"].items()}
    # Output universe as (start, stop, number of points), or the default one when the file gives none
    start, stop, points = meta.get("universe", DEFAULTS["universe"])
    # Rules parsed from their text
    rules: tuple[Rule, ...] = tuple(map(parse_rule, meta["rules"]))
    # With a default consequent the rules are vetoes and positive rules, independent of their order
    if "default" in meta:
        # Rewrite them as disjoint rules plus the default rule; the labels are listed from the lowest
        rules = resolve(rules, meta["default"], labels)
    # Build the model; the output universe is an evenly spaced grid
    model = Model(
        name=meta.get("name", path.stem),
        variables=variables,
        labels=labels,
        rules=rules,
        # A rule base alone, such as examples/rulebase.json, has no experts
        experts=tuple(map(_expert, data.get("experts", []))),
        universe=np.linspace(start, stop, int(points)),
        partition=(meta.get("partition", DEFAULTS["partition"]) if partition is None else partition),
        label_sigma=meta.get("label_sigma", DEFAULTS["score_sigma"]),
    )
    # Check rules and experts before the model is used
    _validate(model)
    # The validated model
    return model


def _read(path: Path) -> dict[str, Any]:
    """Read a JSON file.

    >>> sorted(_read(Path("examples/human_only.json")))
    ['base', 'experts', 'model']

    :param path: file path
    :returns: its content
    """
    # Parse the file as UTF-8 JSON
    return json.loads(path.read_text(encoding="utf-8"))


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries, the second one winning.

    >>> _merge({"a": {"x": 1, "y": 2}, "b": 0}, {"a": {"y": 3}})
    {'a': {'x': 1, 'y': 3}, 'b': 0}

    :param base: inherited content
    :param over: overriding content
    :returns: the merged dictionary
    """
    # Start from the base dictionary; nested dictionaries present in both are merged recursively
    return base | {
        k: (_merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v) for k, v in over.items()
    }


def _expert(raw: dict[str, Any]) -> Expert:
    """Build an expert from its JSON object.

    >>> _expert({"name": "M1", "type": "AI", "prior": 0.5, "memberships": {"relevance.high": 0.7}})["memberships"]
    {('relevance', 'high'): 0.7}

    :param raw: object with ``name``, ``type``, optional ``prior``, ``scores``, ``sigma`` and ``memberships``
    :returns: the expert
    """
    # Turn keys such as 'relevance.high' into (variable, term) tuples, with the degrees as floats
    memberships = {tuple(k.split(".", 1)): float(v) for k, v in raw.get("memberships", {}).items()}
    # Build the typed dictionary: the explicit degrees go in memberships, the scores as given
    return Expert(
        name=raw["name"],
        kind=raw["type"],
        prior=raw.get("prior"),
        scores=dict(raw.get("scores", {})),
        sigma={k: float(v) for k, v in raw.get("sigma", {}).items()},
        memberships=memberships,
    )


def _validate(model: Model) -> None:
    """Check the consistency of rules and experts.

    >>> from dataclasses import replace
    >>> model = load_model("examples/human_only.json")
    >>> _validate(replace(model, rules=(model.rules[0] | {"label": "Top"},)))
    Traceback (most recent call last):
    ValueError: unknown label 'Top' in 'IF independence is verylow THEN weight is VeryLow'

    :param model: the model
    :raises ValueError: on the first inconsistency found
    """
    # All events the model defines; rules may only refer to these
    known = set(model.events)
    # Check each rule in turn
    for rule in model.rules:
        # The rule's label must be one of the output labels
        _check(
            rule["label"] in model.labels,
            f"unknown label {rule['label']!r} in {rule['text']!r}",
        )
        # Events used by the antecedent that the model does not define
        bad = events(rule["antecedent"]) - known
        # Report the unknown events, quoting the rule text
        _check(not bad, f"unknown events {bad} in {rule['text']!r}")
    # Check each expert in turn
    for x in model.experts:
        # The expert type must be one of the known types (AI or H)
        _check(
            x["kind"] in EXPERT_TYPES,
            f"{x['name']}: type must be one of {EXPERT_TYPES}",
        )
        # Variables for which the expert gives neither a score nor a degree for every term
        missing = [
            v
            for v, terms in model.variables.items()
            if v not in x["scores"] and not all((v, t) in x["memberships"] for t in terms)
        ]
        # Each variable needs a score, or a degree for every term
        _check(not missing, f"{x['name']}: no score or memberships for {missing}")
        # Standard deviations of the scores cannot be negative
        _check(all(v >= 0 for v in x["sigma"].values()), f"{x['name']}: sigma must be non-negative")
        # Explicit degrees must lie in [0, 1]
        _check(
            all(0 <= a <= 1 for a in x["memberships"].values()),
            f"{x['name']}: memberships must be in [0, 1]",
        )


def _check(condition: bool, message: str) -> None:
    """Raise :class:`ValueError` when a condition fails.

    >>> _check(1 + 1 == 2, "never raised")
    >>> _check(False, "priors must be positive")
    Traceback (most recent call last):
    ValueError: priors must be positive

    :param condition: condition that must hold
    :param message: error message
    :raises ValueError: if ``condition`` is false
    """
    # If the condition fails, raise a ValueError carrying the message
    if not condition:
        # Stop with a ValueError carrying the message
        raise ValueError(message)
