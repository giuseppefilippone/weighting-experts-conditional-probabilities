"""Robustness of the coherent ranking with and without the partition assumption.

A setting whose atoms exceed ``max_atoms`` of ``defaults.json`` (free events with many terms) is left out.

The coherent intervals :math:`p_i [\\ell_i, u_i]` admit a set of rankings. Three
measures say how much of the ranking they fix:

* robust pairs: pairs ordered the same way for every admissible assessment;
* admissible rankings: rankings obtainable with some point of the intervals;
* minimum Kendall tau: worst agreement between the reported ranking and an admissible one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import permutations
from math import factorial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .defaults import DEFAULTS
from .mamdani import mamdani
from .method import Method, Result, evaluate, posterior, robust_order
from .model import ExpertKind, Model, load_model
from .sensitivity import kendall

# Largest group whose rankings are enumerated.
MAX_RANKING_EXPERTS: int = DEFAULTS["max_ranking_experts"]


def compare_partition(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coherent intervals and ranking robustness of one scenario, without and with the partition assumption.

    >>> intervals, summary = compare_partition("examples/human_only.json")
    >>> list(summary.index), intervals.loc[("partition", "B1"), ["q_lo", "q_hi"]].round(3).tolist()
    (['partition'], [0.635, 0.712])
    >>> summary.loc["partition", ["robust_pairs", "pairs", "admissible_rankings", "rankings"]].tolist()
    [4, 6, 3, 24]

    :param path: scenario file
    :returns: per-expert intervals indexed by (setting, expert) and a per-setting summary
    """
    # Start the list of per-expert interval rows, filled for both settings
    intervals: list[dict[str, Any]] = []
    # Per-setting summary rows: robust pairs, admissible rankings and Kendall tau
    summary: list[dict[str, Any]] = []
    # Evaluate twice: free events (no partition) and events with the partition assumption
    for setting, partition in (("free", False), ("partition", True)):
        # Load the scenario with the partition flag of this setting
        model = load_model(path, partition=partition)
        # Coherent results at the pessimistic end: expected-output bounds q_lo, q_hi, weight bounds and point weights
        try:
            # Exact linear programs over the atoms of this setting
            res = evaluate(model, Method.PESSIMISTIC, labels=False)
        # Too many atoms to list, as with free events and five terms per variable: report the other setting only
        except ValueError as err:
            # Any other error is a real problem and is raised again
            if "max_atoms" not in str(err):
                raise
            # Skip this setting
            continue
        # Reported rankings: the proposed weighting (product value), then the weights at the lower and at the upper ends
        reported: dict[str, np.ndarray] = {
            "proposed": evaluate(model, Method.PRODUCT, labels=False)["weights"],
            "pessimistic": res["weights"],
            "optimistic": posterior(model.priors, res["q_hi"]),
        }
        # Prior probabilities p_i and number of experts n
        p, n = model.priors, len(model.experts)
        # Lower and upper ends p_i l_i and p_i u_i of the prior-weighted supports, the inputs of the robust order
        lo, hi = p * res["q_lo"], p * res["q_hi"]
        # Per-expert intervals: expected output, its product with the prior and weight bounds
        intervals += [
            {
                "setting": setting,
                "expert": x["name"],
                "q_lo": ql,
                "q_hi": qh,
                "pq_lo": a,
                "pq_hi": b,
                "w_lo": wl,
                "w_hi": wh,
            }
            for x, ql, qh, a, b, wl, wh in zip(
                model.experts,
                res["q_lo"],
                res["q_hi"],
                lo,
                hi,
                res["w_lo"],
                res["w_hi"],
                strict=True,
            )
        ]
        # How much of the ranking the intervals fix
        row = {
            "setting": setting,
            "robust_pairs": int(robust_order(p, res["q_lo"], res["q_hi"]).sum()),
            "pairs": n * (n - 1) // 2,
        }
        # Enumerate rankings only for small groups: the number of permutations grows as n!
        if n <= MAX_RANKING_EXPERTS:
            # Admissible rankings: those that some choice of values inside the intervals can produce
            orders = admissible_rankings(lo, hi)
            # Count the admissible rankings against all n! rankings
            row |= {"admissible_rankings": len(orders), "rankings": factorial(n)}
            # For each reported ranking, the worst agreement between its weights and an admissible ranking
            for attitude, w in reported.items():
                # Kendall tau between the reported weights and the scores of each admissible ranking
                taus: list[float] = [kendall(w, _scores(order)) for order in orders]
                # Keep the minimum tau, or NaN when every tau is undefined (constant vectors)
                row[f"min_kendall_tau_{attitude}"] = float(np.nanmin(taus)) if not np.isnan(taus).all() else np.nan
        # Add this setting's measures to the summary
        summary.append(row)
    # Index the intervals by (setting, expert) and the summary by setting
    return pd.DataFrame(intervals).set_index(["setting", "expert"]), pd.DataFrame(summary).set_index("setting")


def human_sigma(model: Model, sigmas: Sequence[float] = DEFAULTS["human_sigmas"]) -> pd.DataFrame:
    """Ranking robustness and proposed weights for other standard deviations of the scores of the human experts.

    A human score has no bootstrap interval, so its standard deviation is declared by the assessor; it changes the
    degrees of the human experts and, through them, their expected outputs and coherent intervals. The scores, the
    artificial experts, the rules, the priors and the output terms stay fixed.

    >>> t = human_sigma(load_model("examples/human_only.json"), [0.05, 0.1])
    >>> t[["robust_pairs", "admissible_rankings", "possible_first", "ranking"]].to_dict("index")[0.1]
    {'robust_pairs': '4/6', 'admissible_rankings': '3/24', 'possible_first': 'B1, B2', 'ranking': 'B2 > B1 > B3 > B4'}

    :param model: the model, whose own standard deviations are the reference
    :param sigmas: standard deviations given to every score of every human expert
    :returns: one row per standard deviation: robust pairs, admissible rankings, experts that are first in some
        admissible ranking, proposed ranking and largest change of a proposed weight from the reference
    """
    # Proposed weights with the standard deviations of the model, the reference of the changes
    ref: np.ndarray = evaluate(model, Method.PRODUCT, labels=False)["weights"]
    # Expert names, shortened like in the tables
    names: list[str] = [x["name"].removesuffix(":cloud") for x in model.experts]
    # Number of experts
    n: int = len(names)
    # One row per standard deviation
    rows: dict[float, dict[str, Any]] = {}
    # Each standard deviation in turn
    for sd in sigmas:
        # The same model with this standard deviation on every score of the human experts
        m: Model = replace(
            model,
            experts=tuple(
                x | {"sigma": dict.fromkeys(x["scores"], sd)} if x["kind"] == ExpertKind.H else x for x in model.experts
            ),
        )
        # Proposed weights
        w: np.ndarray = evaluate(m, Method.PRODUCT, labels=False)["weights"]
        # Coherent interval of every expert
        coh: Result = evaluate(m, Method.PESSIMISTIC, labels=False)
        # Admissible rankings of the prior-weighted intervals
        orders: list[tuple[int, ...]] = admissible_rankings(m.priors * coh["q_lo"], m.priors * coh["q_hi"])
        # Row of this standard deviation
        rows[sd] = {
            "robust_pairs": f"{int(robust_order(m.priors, coh['q_lo'], coh['q_hi']).sum())}/{n * (n - 1) // 2}",
            "admissible_rankings": f"{len(orders)}/{factorial(n)}",
            "possible_first": ", ".join(names[i] for i in sorted({order[0] for order in orders})),
            "ranking": " > ".join(names[i] for i in np.argsort(-w, kind="stable")),
            "max_abs_change": float(np.abs(w - ref).max()),
        }
    # Table indexed by the standard deviation
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("sigma")


def threshold_sum(model: Model) -> pd.DataFrame:
    """Outputs of the two fuzzy methods when a threshold such as "at least High" adds the degrees of its terms.

    The standard fuzzy OR takes the maximum of the degrees of High and VeryHigh, whereas the probability of "at least
    High" is their sum, because the terms are exclusive. The table separates the effect of this choice, which is
    internal to a condition, from that of the connectives between conditions and rules.

    >>> t = threshold_sum(load_model("examples/human_only.json"))
    >>> t.loc[["B2", "B4"], ["max", "max_sum"]].round(3).values.tolist(), int(t["out"].sum()), int(t["out_sum"].sum())
    ([[0.684, 0.716], [0.422, 0.288]], 2, 1)

    :param model: the model
    :returns: one row per expert: coherent interval, expected output of the max-normalized method and crisp Mamdani
        output with the maximum and with the sum, and whether each max-normalized value lies outside the interval
    """
    # Coherent interval of every expert, which does not depend on the fuzzy connectives
    coh: Result = evaluate(model, Method.PESSIMISTIC, labels=False)
    # One column per quantity
    out: dict[str, Any] = {"q_lo": coh["q_lo"], "q_hi": coh["q_hi"]}
    # The maximum inside a threshold, then the sum
    for tail, m in (("", model), ("_sum", replace(model, sum_terms=True))):
        # Expected output of the max-normalized method
        q: np.ndarray = evaluate(m, Method.MAX_NORM, labels=False)["q_lo"]
        # Store it with the crisp Mamdani output
        out |= {f"max{tail}": q, f"mamdani{tail}": mamdani(m)}
        # Whether the max-normalized value lies outside the coherent interval, beyond rounding
        out[f"out{tail}"] = (q < coh["q_lo"] - DEFAULTS["tie_tolerance"]) | (
            q > coh["q_hi"] + DEFAULTS["tie_tolerance"]
        )
    # Table indexed by the expert
    return pd.DataFrame(out, index=pd.Index([x["name"] for x in model.experts], name="expert"))


def admissible_rankings(lo: np.ndarray, hi: np.ndarray) -> list[tuple[int, ...]]:
    """Strict rankings, best first, obtainable by choosing one value in each interval.

    >>> admissible_rankings(np.array([0.3, 0.1]), np.array([0.5, 0.35]))  # overlapping intervals
    [(0, 1), (1, 0)]
    >>> admissible_rankings(np.array([0.4, 0.1]), np.array([0.5, 0.35]))  # disjoint intervals
    [(0, 1)]
    >>> admissible_rankings(np.array([0.3, 0.5]), np.array([0.5, 0.7]))  # touching intervals: only one strict order
    [(1, 0)]
    >>> admissible_rankings(np.array([0.5, 0.5]), np.array([0.5, 0.5]))  # equal points: no strict order
    []

    :param lo: lower ends :math:`p_i \\ell_i`
    :param hi: upper ends :math:`p_i u_i`
    :returns: every admissible ranking as a tuple of expert indices
    """
    # Keep every permutation of expert indices that is strictly feasible inside the intervals
    return [order for order in permutations(range(len(lo))) if _strict(order, lo, hi)]


def _strict(order: tuple[int, ...], lo: np.ndarray, hi: np.ndarray) -> bool:
    """Whether values in the intervals can be strictly decreasing along ``order``.

    The ranking :math:`i_1 \\succ \\dots \\succ i_n` is feasible iff :math:`U_{i_r} > \\max_{s>r} L_{i_s}` for every
    :math:`r`, since each expert can take a value just above the largest lower end of the experts ranked under it.

    >>> _strict((1, 0), np.array([0.3, 0.1]), np.array([0.5, 0.35])), _strict((1, 0), np.array([0.4, 0.1]),
    ...                                                                         np.array([0.5, 0.35]))
    (True, False)

    :param order: expert indices, best first
    :param lo: lower ends
    :param hi: upper ends
    :returns: True if the ranking is admissible
    """
    # Largest lower end among the experts ranked below, starting from minus infinity (no constraint yet)
    floor: float = -np.inf
    # Walk from the lowest-ranked expert up to the best one
    for i in reversed(order):
        # Expert i must be able to exceed every expert under it by more than the tie tolerance
        if hi[i] <= floor + DEFAULTS["tie_tolerance"]:
            # Stop at the first conflict: the ranking cannot be realised
            return False
        # The experts above must exceed expert i too, whose value is at least its lower end
        floor = max(floor, float(lo[i]))
    # Every expert can take a value above all the experts under it: the ranking is admissible
    return True


def _scores(order: tuple[int, ...]) -> np.ndarray:
    """Turn a ranking into scores: n for the first expert, 1 for the last.

    >>> _scores((2, 0, 1)).tolist()
    [2.0, 1.0, 3.0]

    :param order: expert indices, best first
    :returns: scores in expert order
    """
    # One score slot per expert
    scores = np.empty(len(order))
    # The first expert in the ranking gets the highest score n and the last one gets 1
    scores[list(order)] = np.arange(len(order), 0, -1)
    # Scores indexed by expert, ready for kendall
    return scores
