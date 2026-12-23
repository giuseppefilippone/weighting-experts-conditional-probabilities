"""Sensitivity analysis of weights and rankings.

Three perturbations:

* initial probabilities :math:`p_i` drawn from a symmetric Dirichlet distribution, centred on uniform priors;
* membership degrees :math:`a_{ij}` perturbed by uniform noise;
* standard deviation of the output terms, which sets their centroids :math:`g_\\lambda`.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from .defaults import DEFAULTS
from .mamdani import mamdani, mamdani_weights
from .method import COHERENT, Engine, Result, evaluate, point_support, posterior, robust_order
from .model import TYPE_VAR, Model


def priors(
    model: Model,
    results: dict[str, Result],
    *,
    samples: int = DEFAULTS["prior_samples"],
    concentration: float = DEFAULTS["concentration"],
    seed: int = DEFAULTS["seed"],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw the initial probabilities from a symmetric Dirichlet and track weights and rankings.

    The values of the experts do not depend on the priors, so they are computed once. The Mamdani
    benchmark does not use the priors and is not part of this analysis.

    >>> from cpweights.model import load_model
    >>> model = load_model("examples/human_only.json")
    >>> summary, spread = priors(model, {"max-normalized": evaluate(model, "max-normalized")}, samples=50)
    >>> summary.round(3).to_dict("index")["max-normalized"]
    {'kendall_tau': 0.387, 'top_unchanged_pct': 40.0, 'mean_abs_change': 0.051, 'prior_abs_change': 0.051}
    >>> spread.loc[("max-normalized", "B1")].round(3).tolist()
    [0.152, 0.261, 0.395]

    :param model: the model
    :param results: results of the aggregation methods
    :param samples: number of prior draws
    :param concentration: Dirichlet concentration, higher values stay closer to uniform
    :param seed: random seed
    :returns: per-method stability summary and per-expert weight percentiles
    """
    # Draw the prior vectors from a symmetric Dirichlet: one row per draw, each row summing to 1
    draws = np.random.default_rng(seed).dirichlet(np.full(len(model.experts), concentration), size=samples)
    # Point expected output q_i of each method (l_i or u_i, depending on the method): independent of the priors
    supports: dict[str, np.ndarray] = {m: point_support(m, r["q_lo"], r["q_hi"]) for m, r in results.items()}
    # Expert names, used as row labels
    names = [x["name"] for x in model.experts]
    # One stability summary row per method
    rows: list[dict[str, Any]] = []
    # Weight percentiles, one row per (method, expert)
    spread: list[dict[str, Any]] = []
    # Track each method under the model priors and under every prior draw
    for method, q in supports.items():
        # Reference weights with the model priors and one weight vector per prior draw
        base, W = posterior(model.priors, q), np.array([posterior(p, q) for p in draws])
        # Summarise how far the draws move the weights and rankings from the reference
        rows.append({"method": method, **_stability(base, W)})
        # Percentiles of each expert's weight across the draws: low, median and high
        qs = DEFAULTS["prior_percentiles"]
        # Record the weight percentiles of every expert for this method
        spread += [
            {
                "method": method,
                "expert": e,
                **{f"p{q:02g}": v for q, v in zip(qs, row, strict=True)},
            }
            for e, row in zip(names, np.percentile(W, qs, axis=0).T, strict=True)
        ]
    # Table with one row per method, indexed by method name
    summary = pd.DataFrame(rows).set_index("method")
    # Mean absolute change of the priors themselves, the same for every method: the scale for mean_abs_change
    summary["prior_abs_change"] = float(np.abs(draws - model.priors).mean())
    # Share of expert pairs whose order holds for every admissible assessment
    off: np.ndarray = ~np.eye(len(names), dtype=bool)
    # Robust-pair share of each coherent method, computed from its own interval ends
    for method in (m for m in COHERENT if m in results):
        # Results of this coherent method, including its interval ends q_lo and q_hi
        r: Result = results[method]
        # Robust-order matrix for each prior draw, computed lazily
        orders = (robust_order(p, r["q_lo"], r["q_hi"]) for p in draws)
        # Store the mean over draws of the share of expert pairs with a robust order (in either direction)
        summary.loc[method, "robust_pairs"] = np.mean([(o | o.T)[off].mean() for o in orders])
    # Return the stability summary and the weight percentiles indexed by (method, expert)
    return summary, pd.DataFrame(spread).set_index(["method", "expert"])


def memberships(
    model: Model,
    engine: Engine,
    methods: Sequence[str],
    *,
    samples: int = DEFAULTS["mc_samples"],
    epsilon: float = DEFAULTS["epsilon"],
    seed: int = DEFAULTS["seed"],
) -> pd.DataFrame:
    """Perturb every membership degree by uniform noise in [-epsilon, epsilon] and track rankings.

    The crisp expert-type events are not perturbed, partitioned variables are rescaled to sum 1,
    and every method sees the same perturbed matrices.

    >>> from cpweights.model import load_model
    >>> model = load_model("examples/human_only.json")
    >>> memberships(model, Engine(model), ["max-normalized"], samples=10).round(3).to_dict("index")["mamdani"]
    {'kendall_tau': 0.967, 'top_unchanged_pct': 100.0, 'mean_abs_change': 0.004}

    :param model: the model
    :param engine: engine of the model
    :param methods: aggregation methods
    :param samples: number of perturbed matrices
    :param epsilon: half-width of the noise
    :param seed: random seed
    :returns: per-method stability summary
    """
    # Seeded random generator, so the noise is reproducible
    rng = np.random.default_rng(seed)
    # Mask of the perturbed degrees: every event except the crisp expert-type events
    free = np.array([var != TYPE_VAR for var, _ in model.events])
    # Methods to track: the requested ones plus the Mamdani benchmark
    compared = [*methods, "mamdani"]

    # Helper: weights of one method for a given membership matrix M
    def weigh(method: str, M: np.ndarray) -> np.ndarray:
        """Weights of one method, Mamdani included, for a membership matrix (nested: doctest does not collect it).

        >>> weigh("mamdani", model.matrix).round(3).tolist()  # doctest: +SKIP
        [0.249, 0.29, 0.256, 0.205]
        """
        # Mamdani uses no priors: it only needs the crisp outputs for M
        if method == "mamdani":
            # Mamdani weights: crisp centroids normalised to sum 1
            return mamdani_weights(mamdani(model, M))
        # Point weights of the requested method, evaluated on the matrix M
        return evaluate(model, method, M=M, engine=engine, labels=False)["weights"]

    # Reference weights on the unperturbed membership matrix
    base = {m: weigh(m, model.matrix) for m in compared}
    # Same perturbed matrices for every method
    draws: dict[str, list[np.ndarray]] = {m: [] for m in compared}
    # One perturbed membership matrix per sample
    for _ in range(samples):
        # Noise on the non-type degrees, then back to [0, 1] and to sum 1 on partitioned variables
        M = model.project(model.matrix + rng.uniform(-epsilon, epsilon, model.matrix.shape) * free)
        # Weights of every method on this same perturbed matrix
        for m in compared:
            # Store the perturbed weights of method m
            draws[m].append(weigh(m, M))
    # Summarise the draws of each method against its reference weights
    rows = [{"method": m, **_stability(base[m], np.array(ws))} for m, ws in draws.items()]
    # Table indexed by method name
    return pd.DataFrame(rows).set_index("method")


def _stability(base: np.ndarray, W: np.ndarray) -> dict[str, float]:
    """Summarise how far perturbed weights move from the reference weights.

    >>> {k: round(v, 3) for k, v in _stability(np.array([0.6, 0.4]), np.array([[0.5, 0.5], [0.3, 0.7]])).items()}
    {'kendall_tau': -1.0, 'top_unchanged_pct': 50.0, 'mean_abs_change': 0.2}

    :param base: reference weights (n,)
    :param W: perturbed weights (samples, n)
    :returns: mean Kendall tau, percentage of draws with the same top-ranked expert, mean absolute weight change
    """
    # Silence the warnings: constant vectors give NaN correlations, which the nanmean ignores
    with warnings.catch_warnings():
        # Mute the warnings raised by the correlation computations inside this block
        warnings.simplefilter("ignore")
        # Mean Kendall tau over the draws, skipping the NaN values of constant vectors
        tau = float(np.nanmean([kendall(base, w) for w in W]))
    # Three stability measures: mean tau, share of draws keeping the same top expert, mean absolute change
    return {
        "kendall_tau": tau,
        "top_unchanged_pct": 100 * float(np.mean(W.argmax(1) == base.argmax())),
        "mean_abs_change": float(np.abs(W - base).mean()),
    }


def kendall(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall rank correlation between two weight vectors.

    >>> round(kendall(np.array([0.1, 0.5, 0.4]), np.array([0.2, 0.7, 0.1])), 3)
    0.333
    >>> kendall(np.array([1.0, 1.0]), np.array([0.2, 0.3]))  # constant vector
    nan
    >>> kendall(np.array([0.25, 0.25 + 1e-16]), np.array([0.2, 0.3]))  # solver noise is a tie
    nan

    :param a: first weight vector
    :param b: second weight vector
    :returns: tau in [-1, 1], NaN when a vector is constant up to ``tie_tolerance``
    """
    # Silence scipy's warnings for constant inputs, whose tau is NaN
    with warnings.catch_warnings():
        # Ignore all warnings raised inside the block
        warnings.simplefilter("ignore")
        # Decimals that keep differences above the tie tolerance, so rounding noise of the solvers is a tie
        digits: int = round(-np.log10(DEFAULTS["tie_tolerance"]))
        # Kendall tau-b statistic as a plain float (NaN for a constant vector)
        return float(kendalltau(np.round(a, digits), np.round(b, digits)).statistic)


def output_sigma(model: Model, sigmas: Sequence[float] = DEFAULTS["output_sigmas"]) -> pd.DataFrame:
    """Proposed weights and robust pairs for other standard deviations of the output terms.

    The output is not measured, so the standard deviation of its terms is a modelling choice; it changes the centroids
    :math:`g_\\lambda` and, through them, the expected outputs, the weights and the coherent intervals.

    >>> from cpweights.model import load_model
    >>> t = output_sigma(load_model("examples/human_only.json"), [0.05, 0.1])
    >>> t[["g_VeryLow", "g_VeryHigh", "robust_pairs", "ranking"]].round(3).to_dict("index")[0.1]
    {'g_VeryLow': 0.099, 'g_VeryHigh': 0.901, 'robust_pairs': '4/6', 'ranking': 'B2 > B1 > B3 > B4'}

    :param model: the model, whose own standard deviation is the reference
    :param sigmas: standard deviations of the output terms
    :returns: one row per standard deviation: the centroids of the outer terms, the robust pairs, the proposed ranking
        and the largest change of a proposed weight from the reference
    """
    # Proposed weights with the standard deviation of the model, the reference of the changes
    ref: np.ndarray = evaluate(model, "product", labels=False)["weights"]
    # Expert names, shortened like in the tables
    names: list[str] = [x["name"].removesuffix(":cloud") for x in model.experts]
    # One row per standard deviation
    rows: dict[float, dict[str, Any]] = {}
    # Each standard deviation in turn
    for sd in sigmas:
        # The same model with output terms of this standard deviation
        m: Model = dataclasses.replace(model, label_sigma=sd)
        # Proposed weights
        w: np.ndarray = evaluate(m, "product", labels=False)["weights"]
        # Coherent interval of every expert
        coh: Result = evaluate(m, "coherent-pessimistic", labels=False)
        # Robust pairs with the priors of the model
        robust: int = int(robust_order(m.priors, coh["q_lo"], coh["q_hi"]).sum())
        # Number of pairs of experts
        pairs: int = len(names) * (len(names) - 1) // 2
        # Centroids of the output terms
        g: dict[str, float] = m.centroids
        # Row of this standard deviation
        rows[sd] = {
            "g_VeryLow": g["VeryLow"],
            "g_VeryHigh": g["VeryHigh"],
            "robust_pairs": f"{robust}/{pairs}",
            "ranking": " > ".join(names[i] for i in np.argsort(-w, kind="stable")),
            "max_abs_change": float(np.abs(w - ref).max()),
        }
    # Table indexed by the standard deviation
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("sigma")
