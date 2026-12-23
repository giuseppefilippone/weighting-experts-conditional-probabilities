"""Simulation with a known joint distribution: how far the product value is from the true expected output.

Each simulated expert has a type and six latent scores :math:`x_v = m_v + s\\,\\varepsilon_v`, where the errors
:math:`\\varepsilon` are standard normal with the same correlation :math:`\\rho` between every two variables. The term
of a variable is the interval of the rule base that contains its latent score, so the profiles of many draws give a
joint distribution :math:`q` over the profiles whose dependence is set by :math:`\\rho`. The true expected output is
:math:`G_i = \\sum_\\omega g_{\\hat c(\\omega)} q_\\omega`. The method sees only the marginals of :math:`q`, i.e., the
degrees, and returns the product value and the coherent interval. With exact marginals the true value lies in the
interval by construction; the simulation measures how far the product value is from it, how wide the intervals are,
and how often the product order of a pair that is not robust differs from the true order. The same experts and the
same standard normal draws are used for every :math:`\\rho` (common random numbers), so only the correlation changes.

Example::

    python -m cpweights.simulate examples/hybrid.json --out paper_results/simulation
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .defaults import DEFAULTS
from .method import Engine
from .model import TYPE_VAR, Model, load_model
from .logic import events
from .probability import Objective, _atoms, coherent, independent


def objective(model: Model) -> Objective:
    """Pairs :math:`(g_\\lambda, A_\\lambda)` of the expected output, one per output term that has rules.

    >>> len(objective(load_model("examples/hybrid.json")))
    5

    :param model: the model
    :returns: centroid and union of the antecedents of each output term
    """
    # Engine that builds the union of the rules of a term
    engine: Engine = Engine(model)
    # Centroid of each output term
    g: dict[str, float] = model.centroids
    # Rules of each output term
    groups: dict[str, tuple[int, ...]] = {lab: engine.group([lab]) for lab in model.labels}
    # Pairs of the terms that have rules
    return [(g[lab], engine._union(grp)) for lab, grp in groups.items() if grp]


def experts(model: Model, rng: np.random.Generator, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Simulated experts, drawn once and shared by every correlation: type, centres, spread and a seed for the noise.

    >>> cfg = DEFAULTS["simulation"] | {"experts": 2}
    >>> e = experts(load_model("examples/hybrid.json"), np.random.default_rng(0), cfg)
    >>> len(e), sorted(e[0]), len(e[0]["centre"])
    (2, ['centre', 'kind', 'seed', 'spread'], 6)

    :param model: model with the input variables and the values of Type
    :param rng: random generator
    :param cfg: simulation settings (experts, spread)
    :returns: one dictionary per simulated expert
    """
    # Number of input variables, Type excluded
    nvar: int = len([v for v in model.variables if v != TYPE_VAR])
    # Type AI or Human with equal probability, centres uniform on [0, 1], spread in the range of the settings, a seed
    return [
        {
            "kind": str(rng.choice(sorted(model.partitions[TYPE_VAR]))),
            "centre": rng.uniform(0, 1, nvar),
            "spread": float(rng.uniform(*cfg["spread"])),
            "seed": int(rng.integers(2**32)),
        }
        for _ in range(cfg["experts"])
    ]


def simulate(model: Model, rho: float, group: list[dict[str, Any]], cfg: dict[str, Any]) -> pd.DataFrame:
    """True expected output, product value and coherent interval of the simulated experts with correlation ``rho``.

    >>> m = load_model("examples/hybrid.json"); cfg = DEFAULTS["simulation"] | {"experts": 3, "draws": 2000}
    >>> t = simulate(m, 0.5, experts(m, np.random.default_rng(0), cfg), cfg)
    >>> bool(((t["lo"] <= t["true"] + 1e-9) & (t["true"] <= t["hi"] + 1e-9)).all()), list(t.columns)
    (True, ['true', 'product', 'lo', 'hi'])

    :param model: model with the rule base, the terms of the variables and the output terms
    :param rho: correlation of the errors of every two variables
    :param group: simulated experts from :func:`experts`
    :param cfg: simulation settings (draws)
    :returns: one row per simulated expert
    """
    # Pairs (g_lambda, A_lambda) of the expected output
    obj: Objective = objective(model)
    # Input variables in the order of the model, Type excluded
    variables: list[str] = [v for v in model.variables if v != TYPE_VAR]
    # Atoms of the variables of the rules, the value of the objective on each atom, and the order of the keys
    atoms, phi, _ = _atoms(obj, lambda e: np.zeros(1), model.partitions)
    # Keys of the atoms in the order used by _atoms: the variables of the rules and Type, sorted by name
    keys: list[str] = sorted({e[0] for _, a in obj for e in events(a)})
    # Values of each key in the order used by _atoms
    values: list[list[str]] = [sorted(model.partitions[k]) for k in keys]
    # Weight of each key in the index of an atom: atoms are listed like itertools.product, last key fastest
    radix: np.ndarray = np.cumprod([1, *(len(v) for v in values[:0:-1])])[::-1]
    # Equicorrelation matrix of the errors of the variables
    corr: np.ndarray = np.full((len(variables), len(variables)), rho) + (1 - rho) * np.eye(len(variables))
    # Cholesky factor that turns independent standard normal draws into errors with this correlation
    chol: np.ndarray = np.linalg.cholesky(corr)
    # Rows of the simulated experts and the degrees of every event, filled below
    rows: list[dict[str, float]] = []
    # Degrees of every event, one list per event with one value per expert
    degrees: dict[tuple[str, str], list[float]] = {}
    # Each simulated expert in turn
    for e in group:
        # Independent standard normal draws of this expert, the same for every correlation
        z: np.ndarray = np.random.default_rng(e["seed"]).standard_normal((cfg["draws"], len(variables)))
        # Latent scores of every draw, correlated errors around the centres
        x: np.ndarray = e["centre"] + e["spread"] * z @ chol.T
        # Term of every variable in every draw: the term whose interval contains the latent score
        terms: dict[str, np.ndarray] = {v: _term(model, v, x[:, j]) for j, v in enumerate(variables)}
        # The fixed type in every draw
        terms[TYPE_VAR] = np.full(cfg["draws"], e["kind"])
        # Index of the atom of every draw
        index: np.ndarray = sum(radix[k] * np.searchsorted(values[k], terms[key]) for k, key in enumerate(keys))
        # Joint distribution of the draws over the atoms: the share of draws in each atom
        q: np.ndarray = np.bincount(index, minlength=len(atoms)) / cfg["draws"]
        # True expected output of this joint distribution
        rows.append({"true": float(q @ phi)})
        # Degree of every event: the share of draws with this term, i.e., the marginals of q
        for v in model.partitions:
            # Each term of the variable
            for t in model.partitions[v]:
                # Share of draws in which variable v takes term t
                degrees.setdefault((v, t), []).append(float(np.mean(terms[v] == t)))
    # Degrees as arrays, one value per expert
    deg: dict[tuple[str, str], np.ndarray] = {e: np.array(d) for e, d in degrees.items()}
    # Product value and coherent interval from the marginals only
    lo, hi = coherent(obj, deg.__getitem__, model.partitions)
    # One row per expert: the true value, the product value and the interval
    return pd.DataFrame(rows).assign(product=independent(obj, deg.__getitem__, model.partitions), lo=lo, hi=hi)


def _term(model: Model, variable: str, x: np.ndarray) -> np.ndarray:
    """Term of a variable whose interval :math:`[a, b)` contains each score; scores outside [0, 1] take the end terms.

    >>> m = load_model("examples/hybrid.json")
    >>> _term(m, "relevance", np.array([-0.1, 0.3, 0.8, 1.2])).tolist()
    ['verylow', 'low', 'high', 'veryhigh']

    :param model: the model
    :param variable: input variable
    :param x: scores
    :returns: term of each score
    """
    # Terms of the variable, lowest first, with their intervals
    items: list[tuple[str, tuple[float, ...]]] = list(model.variables[variable].items())
    # Upper ends of all the intervals but the last one
    cuts: list[float] = [p[-1] for _, p in items[:-1]]
    # Position of each score among the cuts, which is the index of its term
    return np.array([t for t, _ in items])[np.searchsorted(cuts, x, side="right")]


def summary(table: pd.DataFrame, tol: float = DEFAULTS["tie_tolerance"]) -> dict[str, float]:
    """Error of the product value, width of the intervals and order of the pairs of one simulation.

    >>> t = pd.DataFrame({"true": [0.5, 0.6, 0.2], "product": [0.61, 0.58, 0.25], "lo": [0.4, 0.5, 0.1],
    ...                   "hi": [0.65, 0.7, 0.3]})
    >>> {k: round(v, 3) for k, v in summary(t).items()}  # doctest: +NORMALIZE_WHITESPACE
    {'mean_abs_error': 0.06, 'max_abs_error': 0.11, 'mean_width': 0.217, 'inside': 1.0, 'robust_share': 0.667,
     'robust_agree': 1.0, 'other_reversed': 1.0}

    :param table: one row per simulated expert, from :func:`simulate`
    :param tol: tolerance under which two values are equal
    :returns: mean and largest absolute error of the product value, mean width of the interval, share of true values
        inside the interval, share of robust pairs, share of robust pairs whose product order is the true order, and
        share of the other pairs whose product order is the reverse of the true order
    """
    # True values, product values and interval ends as arrays
    g, p, lo, hi = (table[c].to_numpy() for c in ("true", "product", "lo", "hi"))
    # Every pair of experts once
    i, k = np.triu_indices(len(table), 1)
    # Robust pairs with uniform priors: one interval entirely above the other
    robust: np.ndarray = (lo[i] > hi[k] + tol) | (lo[k] > hi[i] + tol)
    # Pairs whose product order is the reverse of the true order
    reversed_: np.ndarray = (p[i] - p[k]) * (g[i] - g[k]) < -(tol**2)
    # Summary of the simulation
    return {
        "mean_abs_error": float(np.abs(p - g).mean()),
        "max_abs_error": float(np.abs(p - g).max()),
        "mean_width": float((hi - lo).mean()),
        "inside": float(np.mean((lo <= g + tol) & (g <= hi + tol))),
        "robust_share": float(robust.mean()),
        "robust_agree": float(1 - reversed_[robust].mean()) if robust.any() else float("nan"),
        "other_reversed": float(reversed_[~robust].mean()) if (~robust).any() else float("nan"),
    }


def run(model: Model, cfg: dict[str, Any] = DEFAULTS["simulation"]) -> pd.DataFrame:
    """Summary of the simulation for every correlation of the settings.

    >>> t = run(load_model("examples/hybrid.json"), DEFAULTS["simulation"] | {"experts": 4, "draws": 1000,
    ...                                                                       "correlations": [0.0]})
    >>> list(t.index), float(t.loc[0.0, "inside"])
    ([0.0], 1.0)

    :param model: model with the rule base
    :param cfg: simulation settings
    :returns: one row per correlation
    """
    # The same simulated experts for every correlation, from one seeded generator
    group: list[dict[str, Any]] = experts(model, np.random.default_rng(cfg["seed"]), cfg)
    # Summary of each correlation
    rows: dict[float, dict[str, float]] = {
        rho: summary(simulate(model, rho, group, cfg)) for rho in cfg["correlations"]
    }
    # Table indexed by the correlation
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("rho")


def main(argv: list[str] | None = None) -> None:
    """Command line: ``python -m cpweights.simulate MODEL [--out DIR]``; writes ``simulation.csv``.

    :param argv: command-line arguments, for tests
    """
    # Parser; the module docstring is the help text
    parser: argparse.ArgumentParser = argparse.ArgumentParser(prog="python -m cpweights.simulate", description=__doc__)
    # Model with the rule base
    parser.add_argument("model", type=Path)
    # Output folder
    parser.add_argument("--out", type=Path, default=Path("paper_results/simulation"))
    # Parse the arguments
    args: argparse.Namespace = parser.parse_args(argv)
    # Model with the rule base; its experts are not used
    model: Model = load_model(args.model)
    # Summary for every correlation
    table: pd.DataFrame = run(model)
    # Create the output folder if needed
    args.out.mkdir(parents=True, exist_ok=True)
    # Save the table
    table.to_csv(args.out / "simulation.csv")
    # Show it
    print(table.round(4).to_string())


if __name__ == "__main__":
    # run the command line
    main()
