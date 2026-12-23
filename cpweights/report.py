"""Result tables as pandas DataFrames."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .defaults import DEFAULTS
from .mamdani import mamdani_weights
from .method import COHERENT, Result, robust_order
from .model import TYPE_VAR, Model


def fmt(lo: float, hi: float, digits: int = DEFAULTS["digits"]) -> str:
    """Format a point or an interval.

    >>> fmt(0.42, 0.42), fmt(0.1, 0.3)
    ('0.420', '[0.100, 0.300]')

    :param lo: lower value
    :param hi: upper value
    :param digits: number of decimals
    :returns: ``"0.420"`` for a point, ``"[0.100, 0.300]"`` for an interval
    """
    # one value when lo and hi coincide, otherwise a bracketed interval, both with the given decimals
    return f"{lo:.{digits}f}" if np.isclose(lo, hi) else f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def memberships(model: Model) -> pd.DataFrame:
    """Expert-property matrix, without the crisp type events.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> memberships(m).shape, list(memberships(m).columns)[:2]
    ((4, 30), ['relevance.verylow', 'relevance.low'])

    :param model: the model
    :returns: one row per expert, one column per ``variable.term``
    """
    # indices of all events except the crisp type events (AI or H), which are dropped from the table
    keep = [j for j, (var, _) in enumerate(model.events) if var != TYPE_VAR]
    # column names such as relevance.high, built from the variable and term of each kept event
    columns = [".".join(model.events[j]) for j in keep]
    # one row per expert and one column per kept event: the membership matrix as a DataFrame
    return pd.DataFrame(model.matrix[:, keep], index=_names(model), columns=columns)


def supports(model: Model, result: Result) -> pd.DataFrame:
    """Support of each output label and expected output :math:`G_i` of each expert.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> from cpweights.method import evaluate; supports(m, evaluate(m, "coherent-pessimistic"))["value"].tolist()
    ['[0.635, 0.712]', '[0.704, 0.771]', '[0.610, 0.679]', '[0.235, 0.265]']

    :param model: the model
    :param result: result of one method, computed with label supports
    :returns: one row per expert; intervals are shown as ``[lo, hi]``
    """
    # lower and upper support of each output label, arrays with one row per expert
    lo, hi = result["label_lo"], result["label_hi"]
    # check that label supports exist, failing with a clear message when the result has none
    assert lo is not None and hi is not None, "label supports missing: evaluate with labels=True"
    # one column per label, each cell shown as a point or as an interval
    cols = {lab: list(map(fmt, lo[:, k], hi[:, k])) for k, lab in enumerate(model.labels)}
    # add the expected output G_i of each expert as a last column and build the table, one row per expert
    return pd.DataFrame(
        cols | {"value": list(map(fmt, result["q_lo"], result["q_hi"]))},
        index=_names(model),
    )


def weights(model: Model, results: dict[str, Result], y: np.ndarray) -> pd.DataFrame:
    """Final weights and ranks of every method next to the Mamdani benchmark.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> from cpweights.method import evaluate; from cpweights.mamdani import mamdani
    >>> results = {x: evaluate(m, x) for x in ("coherent-pessimistic", "coherent-optimistic")}
    >>> table = weights(m, results, mamdani(m))
    >>> table["rank coherent-pessimistic"].tolist(), table["rank coherent-optimistic"].tolist(), table.columns[1]
    ([2, 1, 3, 4], [2, 1, 3, 4], 'coherent bounds')

    :param model: the model
    :param results: results keyed by method
    :param y: crisp Mamdani outputs
    :returns: one row per expert
    """
    # start an empty table indexed by expert name
    table = pd.DataFrame(index=_names(model))
    # go through the results of the methods in the order they were computed
    for method, r in results.items():
        # weights of this method, one value per expert
        table[method] = r["weights"]
        # the weight bounds are the same for both coherent attitudes, so they are stored once
        if method in COHERENT and "coherent bounds" not in table:
            # store the weight bounds of this coherent method as formatted intervals
            table["coherent bounds"] = list(map(fmt, r["w_lo"], r["w_hi"]))
    # add the raw Mamdani outputs and their normalised weights y_i / sum(y)
    table["mamdani y"], table["mamdani"] = y, mamdani_weights(y)
    # Decimals that keep differences above the tie tolerance, so rounding noise of the solvers is a tie (as in kendall)
    digits: int = round(-np.log10(DEFAULTS["tie_tolerance"]))
    # rank of each method and of Mamdani, 1 for the highest weight, with ties sharing the best rank
    ranks: dict[str, np.ndarray] = {
        f"rank {c}": rankdata(-np.round(table[c].to_numpy(), digits), method="min").astype(int)
        for c in [*results, "mamdani"]
    }
    # append the rank columns to the table and return it
    return table.assign(**ranks)


def robust(model: Model, result: Result) -> pd.DataFrame:
    """Robust ordering of the experts.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> from cpweights.method import evaluate; robust(m, evaluate(m, "coherent-pessimistic")).to_numpy().tolist()
    [['.', '.', '.', '>'], ['.', '.', '>', '>'], ['.', '.', '.', '>'], ['.', '.', '.', '.']]

    :param model: the model
    :param result: result of the coherent method
    :returns: ``">"`` where the row expert is above the column expert for every admissible assessment
    """
    # expert names, and the matrix saying which experts are robustly ordered
    names, order = _names(model), robust_order(model.priors, result["q_lo"], result["q_hi"])
    # table of '>' and '.' with the experts as both rows and columns, ready to print
    return pd.DataFrame(np.where(order, ">", "."), index=names, columns=names)


def coherence(model: Model, results: dict[str, Result], y: np.ndarray) -> pd.DataFrame:
    """Agreement of every method with the coherent interval: experts outside it and robust pairs it contradicts.

    An expert is outside when the expected output :math:`G_i` of the method lies outside :math:`[\\ell_i, u_i]`, and
    its weight is outside when :math:`\\pi_i` lies outside the weight bounds;
    a robust pair, with :math:`e_i` above :math:`e_j`, is contradicted when :math:`\\pi_j > \\pi_i`.
    Mamdani gives no expected output, so only its contradicted pairs are counted.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> from cpweights.method import evaluate; from cpweights.mamdani import mamdani
    >>> results = {x: evaluate(m, x) for x in ("max-normalized", "product", "coherent-pessimistic")}
    >>> coherence(m, results, mamdani(m))[["outside", "outside weights", "contradicted"]].to_numpy().tolist()
    [[2.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [nan, 3.0, 0.0]]

    :param model: the model
    :param results: results keyed by method; one of them must be coherent
    :param y: crisp Mamdani outputs
    :returns: one row per method and Mamdani
    """
    # coherent result that gives the interval $[\ell_i,u_i]$ of every expert
    coherent: Result = next(results[m] for m in COHERENT if m in results)
    # lower and upper ends of the coherent interval
    lo, hi = coherent["q_lo"], coherent["q_hi"]
    # tolerance under which two values are equal, as in every comparison of the package
    tol: float = DEFAULTS["tie_tolerance"]
    # robust pairs: True where expert i is above expert j for every admissible assessment
    robust_pairs: np.ndarray = robust_order(model.priors, lo, hi)
    # weights of every method, Mamdani last
    weights: dict[str, np.ndarray] = {m: r["weights"] for m, r in results.items()} | {"mamdani": mamdani_weights(y)}
    # one row per method
    rows: dict[str, dict[str, float | int]] = {}
    # go through the methods and Mamdani
    for method, w in weights.items():
        # expected outputs of the method: its lower end, which equals the upper one for the point methods
        g: np.ndarray | None = results[method]["q_lo"] if method in results else None
        # number of experts with $G_i<\ell_i$ or $G_i>u_i$; not defined for Mamdani
        outside: float = float(np.sum((g < lo - tol) | (g > hi + tol))) if g is not None else np.nan
        # number of experts whose weight lies outside the weight bounds $[\underline{\pi}_i,\overline{\pi}_i]$
        outside_w: int = int(np.sum((w < coherent["w_lo"] - tol) | (w > coherent["w_hi"] + tol)))
        # robust pairs $(i,j)$ with $\pi_j>\pi_i$
        contradicted: int = int(np.sum(robust_pairs & (w[None, :] > w[:, None] + tol)))
        # store the row of this method
        rows[method] = {
            "outside": outside,
            "outside weights": outside_w,
            "experts": len(w),
            "contradicted": contradicted,
        }
    # table of the methods, with the number of robust pairs as the reference of the contradicted ones
    return pd.DataFrame.from_dict(rows, orient="index").assign(**{"robust pairs": int(robust_pairs.sum())})


def _names(model: Model) -> list[str]:
    """Expert names.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> _names(m)
    ['B1', 'B2', 'B3', 'B4']

    :param model: the model
    :returns: names in model order
    """
    # expert names in the order of the model
    return [x["name"] for x in model.experts]
