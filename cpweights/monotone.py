"""Check that the rule base is monotone: a better expert never gets a lower consequent or a lower weight.

``python -m cpweights.monotone examples/rulebase.json`` checks the rule base and its membership functions, and exits
with status 1 on a violation:

* profiles: every profile of each expert type gets exactly one consequent, and raising one variable by one
  term never lowers its consequent;
* degrees: the degree of every condition ``v is at least t`` never falls as the score rises.

Together they give weights that never fall when a score rises. A scenario file, with experts, is also checked
directly: raising one score of one expert, the others fixed, never lowers the product value of :math:`G_i` or the
ends of its coherent interval.
"""

from __future__ import annotations

import argparse
from itertools import product

import numpy as np

from .defaults import DEFAULTS
from .logic import BOOLEAN, fold
from .method import Engine
from .model import EXPERT_TYPES, TYPE_VAR, Model, load_model, membership


def consequents(model: Model, kind: str) -> dict[tuple[int, ...], int]:
    """Rank of the consequent of every profile of one expert type.

    >>> c = consequents(load_model("examples/hybrid.json"), "AI")
    >>> len(c), c[(0, 0, 0, 0, 0, 0)], c[(2, 2, 2, 2, 2, 2)], c[(4, 4, 4, 4, 4, 4)]
    (15625, 0, 2, 4)

    :param model: model whose rules are checked
    :param kind: expert type, ``AI`` or ``H``
    :returns: rank of the consequent, lowest output term 0, keyed by the term index of each variable
    :raises ValueError: if a profile gets no consequent or more than one
    """
    # Rank of each output term, lowest first
    rank: dict[str, int] = {lab: k for k, lab in enumerate(model.labels)}
    # Input variables and their terms, from the lowest to the highest
    terms: dict[str, tuple[str, ...]] = {v: tuple(t) for v, t in model.variables.items()}
    # Consequent rank of every profile
    out: dict[tuple[int, ...], int] = {}
    # Every profile: one term index per variable
    for idx in product(*(range(len(t)) for t in terms.values())):
        # Profile as a map from variable to term, plus the crisp type
        omega: dict[str, str] = {v: terms[v][k] for v, k in zip(terms, idx)} | {TYPE_VAR: kind}
        # Consequents of the resolved rules that hold on this profile; rules with the same consequent may hold together
        labels: set[str] = {
            r["label"] for r in model.rules if fold(r["antecedent"], lambda e, w=omega: w[e[0]] == e[1], BOOLEAN)
        }
        # The profile must get exactly one consequent
        if len(labels) != 1:
            # Report the profile and the consequents that hold
            raise ValueError(f"{kind} profile {omega} gets the consequents {sorted(labels)}")
        # Rank of the consequent of the profile
        out[idx] = rank[labels.pop()]
    # Ranks of all profiles
    return out


def profile_violations(model: Model) -> list[str]:
    """Pairs of profiles, one variable a term apart, where the better profile gets a lower consequent.

    >>> profile_violations(load_model("examples/hybrid.json"))
    []

    :param model: model whose rules are checked
    :returns: one message per violation, empty if every profile passes
    """
    # Messages of the violations
    out: list[str] = []
    # The AI and the human rule bases separately
    for kind in EXPERT_TYPES:
        # Consequent rank of every profile of this type
        c: dict[tuple[int, ...], int] = consequents(model, kind)
        # Every profile and every variable in it
        for idx, rank in c.items():
            # Raise each variable by one term in turn
            for v, k in enumerate(idx):
                # Profile with variable v one term higher
                up: tuple[int, ...] = idx[:v] + (k + 1,) + idx[v + 1 :]
                # Keep the pairs where the higher profile exists and gets a lower consequent
                if up in c and c[up] < rank:
                    # Describe the pair by the term indices of the two profiles
                    out.append(f"{kind}: {idx} -> {up} lowers the consequent from {rank} to {c[up]}")
    # Every violation found
    return out


def degree_violations(model: Model, points: int = DEFAULTS["monotone"]["grid"]) -> list[str]:
    """Variables whose degrees of the conditions ``v is at least t`` fall somewhere as the score rises.

    The default standard deviation of a score and every one the experts give are checked.

    >>> degree_violations(load_model("examples/rulebase.json"))
    []

    :param model: rule base or scenario
    :param points: number of scores on the grid over [0, 1]
    :returns: one message per violation, empty if no degree falls
    """
    # Scores on a grid over [0, 1]
    grid: np.ndarray = np.linspace(0.0, 1.0, points)
    # Messages of the violations
    out: list[str] = []
    # Every input variable and its terms
    for var, pts in model.variables.items():
        # Default standard deviation and the experts' own ones for this variable
        sigmas: set[float] = {DEFAULTS["score_sigma"]} | {x["sigma"][var] for x in model.experts if var in x["sigma"]}
        # Each standard deviation in turn
        for sigma in sorted(sigmas):
            # Degrees of the terms along the grid, one column per term from the highest down
            M: np.ndarray = np.column_stack([membership(grid, pts[t], sigma) for t in reversed(pts)])
            # Degrees of the conditions "var is at least t", summed from the highest term down
            at_least: np.ndarray = np.cumsum(M, axis=1)
            # Largest decrease between two neighbouring scores
            drop: float = float(-np.diff(at_least, axis=0).min(initial=0.0))
            # Keep the variables whose degrees fall by more than the tolerance
            if drop > DEFAULTS["monotone"]["tolerance"]:
                # Name the variable and the standard deviation
                out.append(f"{var}, sigma {sigma:g}: at-least degree falls by {drop:.2e}")
    # Every violation found
    return out


def score_violations(model: Model, points: int = DEFAULTS["monotone"]["grid"]) -> list[str]:
    """Experts and variables where raising the score lowers the product value or a coherent bound of :math:`G_i`.

    >>> score_violations(load_model("examples/ai_only.json"), points=5)
    []

    :param model: scenario whose experts are moved one score at a time; a rule base alone has none
    :param points: number of scores on the grid over [0, 1]
    :returns: one message per violation, empty if no value falls on the grid
    """
    # Largest decrease accepted as rounding of the linear programs
    tol: float = DEFAULTS["monotone"]["tolerance"]
    # Engine that computes the expected output of every row of a membership matrix
    engine: Engine = Engine(model)
    # Scores on a grid over [0, 1]
    grid: np.ndarray = np.linspace(0.0, 1.0, points)
    # Messages of the violations
    out: list[str] = []
    # Every expert and every input variable
    for i, expert in enumerate(model.experts):
        # One variable at a time, the others kept at the expert's scores
        for var, pts in model.variables.items():
            # One row of the membership matrix per grid score, copied from the expert's row
            M: np.ndarray = np.repeat(model.matrix[i : i + 1], len(grid), axis=0)
            # Standard deviation of the error of this score, as in the model
            sigma: float = expert["sigma"].get(var, DEFAULTS["score_sigma"])
            # Degrees of the terms of var at every grid score
            for term, p in pts.items():
                # Overwrite the column of the term with its degree along the grid
                M[:, model.column[(var, term)]] = membership(grid, p, sigma)
            # Values along the grid that must not decrease: G_i under independence, l_i and u_i
            curves: dict[str, np.ndarray] = {"product": engine.expected(M, "product", model.centroids)[0]} | dict(
                zip(("lower bound", "upper bound"), engine.expected(M, "coherent-pessimistic", model.centroids))
            )
            # Check each curve
            for name, y in curves.items():
                # Largest decrease between two neighbouring scores
                drop: float = float(-np.diff(y).min(initial=0.0))
                # Keep the curves that fall by more than the tolerance
                if drop > tol:
                    # Name the expert, the variable and the quantity
                    out.append(f"{expert['name']}, {var}: {name} falls by {drop:.2e}")
    # Every violation found
    return out


def main(argv: list[str] | None = None) -> int:
    """Run the checks on every rule base or scenario and print the violations.

    :param argv: rule base or scenario files, defaults to the command line
    :returns: 0 if the rule base is monotone in every scenario, 1 otherwise
    """
    # Command line: one or more rule base or scenario files
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # Rule base files, or scenario files whose experts are also moved one score at a time
    parser.add_argument("models", nargs="+", help="rule base or scenario JSON files, e.g. examples/rulebase.json")
    # Read the arguments
    args: argparse.Namespace = parser.parse_args(argv)
    # Violations of every file
    found: list[str] = []
    # Each file in turn
    for path in args.models:
        # Load the rule base, with the experts of a scenario
        model: Model = load_model(path)
        # Every check, labelled by the file
        bad: list[str] = [
            f"{path}: {m}" for m in profile_violations(model) + degree_violations(model) + score_violations(model)
        ]
        # Print the outcome of this file
        print(f"{path}: {'monotone' if not bad else f'{len(bad)} violations'}")
        # Collect the violations
        found += bad
    # Print every violation, one per line
    for line in found:
        # One violation
        print(line)
    # Exit status 1 if any violation was found
    return int(bool(found))


# Run as python -m cpweights.monotone
if __name__ == "__main__":
    # Exit with the status of the checks
    raise SystemExit(main())
