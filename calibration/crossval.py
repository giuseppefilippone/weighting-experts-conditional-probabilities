"""Cross-validation grouped by paper of the AI-only weights.

The block E papers are cut into folds. For each fold, every indicator of every model is recomputed from the cache
without the test papers (``Measure.exclude``), the weights of every method with the shared rule base are
computed from these scores, and they pool the block E flags of the test papers. The out-of-fold scores of
all folds are then scored with the balanced Brier score (primary), the BER of the score and the BER of the decision,
with a paired bootstrap over the papers against uniform weights. Offline only: no model is called.

Example::

    python -m calibration.crossval
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from cpweights.defaults import load_defaults
from cpweights.mamdani import mamdani, mamdani_weights
from cpweights.method import METHODS, Engine, evaluate
from cpweights.model import Expert, Model, load_model

from .blocks import VARIABLES, Measure
from .cli import CONFIG, ROOT, load_inputs, sigma_of
from .llm import Client

# Columns that identify an item of block E in the detections table
ITEM: list[str] = ["paper", "copy", "error"]


def ber(det: pd.DataFrame, weights: dict[str, float]) -> float:
    """Balanced error rate (BER) of the weighted panel: the pooled flag ``sum_i w_i flag_i`` against the truth.

    The counts TP, FN, FP, TN are those of a binary classifier whose positives are the injected errors, with each
    item adding ``pooled`` to the flagged counts and ``1 - pooled`` to the unflagged ones; BER = (FPR + FNR) / 2,
    so a panel cannot score well by flagging everything. The score is linear in the weights:
    it is the weighted mean of the BER of the single models.

    >>> det = pd.DataFrame({"model": ["a", "b"] * 2, "paper": ["P"] * 4, "copy": ["v0", "v0", "v1", "v1"],
    ...                     "error": [0, 0, 1, 1], "flag": [False, True, True, False]})
    >>> ber(det, {"a": 1.0, "b": 0.0}), ber(det, {"a": 0.5, "b": 0.5}), ber(det, {"a": 0.0, "b": 1.0})
    (0.0, 0.5, 1.0)

    :param det: detections of the models in ``weights``; only items judged by every model count
    :param weights: model -> weight, summing to 1
    :returns: (FP / (TN + FP) + FN / (FN + TP)) / 2, that is 1 - balanced accuracy
    """
    # One row per item (paper, copy, error) and one column per model, keeping items judged by every model
    wide: pd.DataFrame = det.pivot_table(index=["paper", "copy", "error"], columns="model", values="flag").dropna()
    # Pooled flag of each item: sum_i w_i flag_i, the weighted vote of the models
    pooled: np.ndarray = wide.to_numpy(dtype=float) @ np.array([weights[m] for m in wide.columns])
    # Boolean per item: True for the clean copies
    clean: np.ndarray = wide.index.get_level_values("copy") == "v0"
    # True positives: \mathrm{TP}=\sum_{k\in K_E}f_k, the injected errors found
    tp: float = float(pooled[~clean].sum())
    # False negatives: \mathrm{FN}=\sum_{k\in K_E}(1-f_k), the injected errors missed
    fn: float = float((1 - pooled[~clean]).sum())
    # False positives: \mathrm{FP}=\sum_{k\in K_C}f_k, the false alarms on clean copies
    fp: float = float(pooled[clean].sum())
    # True negatives: \mathrm{TN}=\sum_{k\in K_C}(1-f_k), the clean copies left unflagged
    tn: float = float((1 - pooled[clean]).sum())
    # False positive rate FP/(TN+FP); zero when there are no clean copies
    fpr: float = fp / (tn + fp) if clean.any() else 0.0
    # \mathrm{BER}=\frac{1}{2}\left(\frac{FP}{TN+FP}+\frac{FN}{FN+TP}\right) = 1 - balanced accuracy
    return (fpr + fn / (fn + tp)) / 2


def balanced_error(f: np.ndarray, clean: np.ndarray) -> float:
    """BER of pooled scores ``f`` in [0, 1]: the same formula as :func:`ber`, for any score (e.g. a posterior).

    With a 0/1 score it is the BER of a decision; the decision of the review is ``f >= decision_threshold``.

    >>> balanced_error(np.array([1.0, 0.0, 0.5]), np.array([False, False, True]))  # (0.5 + 0.5) / 2
    0.5

    :param f: pooled score of each item, 1 meaning "error present"
    :param clean: True for the clean copies, False for the injected errors
    :returns: (mean of f on the clean copies + mean of 1 - f on the injected errors) / 2
    """
    # FP / (TN + FP) is the mean score on the clean copies, FN / (FN + TP) the mean of 1 - f on the injected errors
    return float((f[clean].mean() + (1 - f[~clean]).mean()) / 2)


def bbs(f: np.ndarray, clean: np.ndarray) -> float:
    """Balanced Brier score: quadratic loss averaged within each class, then over the two classes.

    Unlike the BER it is not linear in the weights, so it rewards models that err on different items.

    >>> bbs(np.array([1.0, 0.5, 0.0]), np.array([False, False, True]))  # ((0 + 0.25) / 2 + 0) / 2
    0.0625

    :param f: pooled score of each item, 1 meaning "error present"
    :param clean: True for the clean copies, False for the injected errors
    :returns: (mean (1 - f)^2 on the injected errors + mean f^2 on the clean copies) / 2
    """
    # Mean squared distance from 1 on the injected errors and from 0 on the clean copies, then their mean
    return float((((1 - f[~clean]) ** 2).mean() + (f[clean] ** 2).mean()) / 2)


def folds(papers: list[str], k: int, seed: int) -> list[list[str]]:
    """Papers permuted with the seed and cut into ``k`` folds of (almost) equal size.

    >>> folds([f"P{i}" for i in range(6)], 3, 0)
    [['P3', 'P2'], ['P5', 'P4'], ['P0', 'P1']]

    :param papers: paper ids in their fixed order
    :param k: number of folds
    :param seed: random seed of the permutation
    :returns: the papers of each fold
    """
    # Permutation of the positions, fixed by the seed
    order: np.ndarray = np.random.default_rng(seed).permutation(len(papers))
    # Consecutive chunks of the permuted papers, one per fold
    return [[papers[i] for i in chunk] for chunk in np.array_split(order, k)]


def scores(result: dict[str, Any], cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Scores and standard deviations of one model from a :meth:`Measure.run` result, like ``python -m calibration``.

    >>> r = {"indicators": dict.fromkeys(VARIABLES, 0.5) | {"currency": None},
    ...      "intervals": dict.fromkeys(VARIABLES, (0.4, 0.6)) | {"currency": None}}
    >>> s, sd = scores(r, {"impute": 0.5})
    >>> s["currency"], "currency" in sd, sd["reliability"]
    (0.5, False, 0.061)

    :param result: result of :meth:`Measure.run`
    :param cfg: calibration configuration (impute)
    :returns: variable -> score rounded to 3 decimals, and variable -> standard deviation for measured variables
    """
    # Indicator values; Reliability uses the definition of the calibration configuration
    x: dict[str, float | None] = result["indicators"]
    # Bootstrap interval of each indicator
    intervals: dict[str, Any] = result["intervals"]
    # Scores rounded like the calibration report; a missing indicator takes the imputation value
    s: dict[str, float] = {v: round(cfg["impute"] if x[v] is None else x[v], 3) for v in VARIABLES}
    # Standard deviation from each interval; imputed variables and variables without interval keep the default
    sd: dict[str, float] = {
        v: round(sigma_of(list(intervals[v])), 3) for v in VARIABLES if x[v] is not None and intervals[v] is not None
    }
    # Scores and standard deviations of the model
    return s, sd


def rates(train: pd.DataFrame, smoothing: float) -> tuple[pd.Series, pd.Series]:
    """Smoothed rates of flags of every model on the injected errors (TPR) and on the clean copies (FPR).

    >>> t = pd.DataFrame({"model": ["a"] * 3, "copy": ["v0", "v1", "v1"], "flag": [True, True, False]})
    >>> [float(x["a"]) for x in rates(t, 1)]  # (1 + 1) / (2 + 2), (1 + 1) / (1 + 2)
    [0.5, 0.6666666666666666]

    :param train: training detections
    :param smoothing: Laplace pseudo-count
    :returns: TPR and FPR of every model, (flags + s) / (items + 2 s)
    """
    # True for the clean copies of the training items
    clean: pd.Series = train["copy"] == "v0"
    # Flags and items of each model on the injected errors and on the clean copies
    err, ok = (train[m].groupby("model")["flag"].agg(["sum", "count"]) for m in (~clean, clean))
    # Laplace-smoothed rates, never 0 or 1
    return tuple((x["sum"] + smoothing) / (x["count"] + 2 * smoothing) for x in (err, ok))


def naive_bayes(train: pd.DataFrame, test: pd.DataFrame, prior: float, smoothing: float) -> np.ndarray:
    """Posterior of an error on every test item from the flags of the models, assumed independent given the truth.

    Per model the true-positive rate TPR and the false-positive rate FPR are estimated on the training items with
    Laplace smoothing; a flag adds ``log(TPR / FPR)`` to the log-odds, no flag adds ``log((1 - TPR) / (1 - FPR))``.

    >>> tr = pd.DataFrame({"model": ["a"] * 4, "paper": ["P"] * 4, "copy": ["v0", "v1", "v1", "v1"],
    ...                    "error": [0, 1, 2, 3], "flag": [False, True, True, False]})
    >>> te = tr.assign(paper="Q")
    >>> naive_bayes(tr, te, 0.5, 1).round(3).tolist()  # TPR 3/5, FPR 1/3
    [0.375, 0.643, 0.643, 0.375]

    :param train: training detections
    :param test: test detections of the same models
    :param prior: prior probability of an error
    :param smoothing: Laplace pseudo-count
    :returns: posterior of each test item, in the order of the item index of the pivoted test table
    """
    # Smoothed training rates of every model
    tpr, fpr = rates(train, smoothing)
    # Flags of the test items, one column per model
    wide: pd.DataFrame = test.pivot_table(index=ITEM, columns="model", values="flag").dropna()
    # Flags as 0/1 numbers
    d: np.ndarray = wide.to_numpy(dtype=float)
    # Rates aligned with the columns
    t: np.ndarray = tpr[wide.columns].to_numpy()
    # False-positive rates aligned with the columns
    f: np.ndarray = fpr[wide.columns].to_numpy()
    # Log-odds: prior plus the log-likelihood ratio of every flag or missing flag
    logit: np.ndarray = np.log(prior / (1 - prior)) + d @ np.log(t / f) + (1 - d) @ np.log((1 - t) / (1 - f))
    # Posterior probability of an error
    return 1 / (1 + np.exp(-logit))


def fold_weights(
    base: Model, results: dict[str, Any], train: pd.DataFrame, cfg: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Weights of every weighting on one fold, from the training scores and detections only.

    >>> w = fold_weights(base, results, train, cfg)  # doctest: +SKIP
    >>> # -> {"product": array([...]), ..., "mamdani": ..., "uniform": ..., "best single": ..., "only <model>": ...}

    :param base: AI-only model with the shared rule base (experts in the order of the weights)
    :param results: model name -> :meth:`Measure.run` result without the test papers
    :param train: block E detections of the training papers
    :param cfg: calibration configuration
    :returns: weighting label -> weights in the order of ``base.experts``
    """
    # Model names in the order of the experts
    names: list[str] = [x["name"] for x in base.experts]
    # Training scores and standard deviations of every model
    fitted: dict[str, tuple[dict[str, float], dict[str, float]]] = {n: scores(results[n], cfg) for n in names}
    # Experts with the training scores; variables without a measured interval keep the default sigma
    experts: tuple[Expert, ...] = tuple(
        x | {"scores": fitted[x["name"]][0], "sigma": fitted[x["name"]][1]} for x in base.experts
    )
    # Model with the training experts
    model: Model = dataclasses.replace(base, experts=experts)
    # One engine for all the methods
    engine: Engine = Engine(model)
    # Point weights of every method
    out: dict[str, np.ndarray] = {m: evaluate(model, m, engine=engine, labels=False)["weights"] for m in METHODS}
    # Mamdani benchmark weights
    out["mamdani"] = mamdani_weights(mamdani(model))
    # Training Reliability of every model
    rel: np.ndarray = np.array([fitted[n][0]["reliability"] for n in names])
    # Baseline: weights proportional to the training Reliability, uniform when all are zero
    out["proportional"] = rel / rel.sum() if rel.sum() > 0 else np.full(len(names), 1 / len(names))
    # Baseline: equal weights
    out["uniform"] = np.full(len(names), 1 / len(names))
    # Training BER of each model alone
    alone: list[float] = [ber(train, {m: float(m == n) for m in names}) for n in names]
    # Baseline: all the weight on the model with the lowest training BER
    out["best single"] = np.eye(len(names))[int(np.argmin(alone))]
    # Each model alone, the reference for the uncertainty of every expert
    for i, n in enumerate(names):
        # All the weight on this model
        out[f"only {n}"] = np.eye(len(names))[i]
    # Weights of every weighting
    return out


def run(cfg: dict[str, Any], det: pd.DataFrame, model: Path = ROOT / "examples" / "ai_only.json") -> pd.DataFrame:
    """Out-of-fold pooled scores of every weighting on every block E item.

    >>> oof = run(cfg, pd.read_csv("calibration/runs/detections.csv"))  # doctest: +SKIP
    >>> # -> one row per (weighting, paper, copy, error) with the pooled score f and the clean flag

    :param cfg: calibration configuration
    :param det: block E detections of all the papers
    :param model: AI-only scenario whose rule base and membership functions give the weights
    :returns: table with columns weighting, paper, copy, error, clean, f, fold
    """
    # AI-only scenario: experts in a fixed order
    base: Model = load_model(model)
    # Model names in the order of the experts
    names: list[str] = [x["name"] for x in base.experts]
    # Manuscripts and questions of the blocks, from the downloaded data
    papers, mmlu, dated = load_inputs(cfg)
    # Client that reads the cache only: an uncached call raises instead of calling the server
    client: Client = Client(cfg["ollama_url"], ROOT / cfg["runs_dir"] / "cache", timeout=1, retries=0, offline=True)
    # Block E papers in their fixed order
    e_ids: list[str] = [p.arxiv_id for p in papers[: cfg["e_papers"]]]
    # Out-of-fold rows, one table per fold and weighting
    rows: list[pd.DataFrame] = []
    # Each fold in turn
    for k, test in enumerate(folds(e_ids, cfg["cv_folds"], cfg["seed"])):
        # Say which fold is computed
        print(f"fold {k + 1}: test papers {', '.join(test)}")
        # Every block of every model, recomputed from the cache without the test papers
        results: dict[str, Any] = {}
        # Each model in turn
        for n in names:
            # Measure leaving the test papers out of every block
            m: Measure = Measure(
                n, client, client, cfg | {"data_dir": str(ROOT / cfg["data_dir"])}, papers, exclude=frozenset(test)
            )
            # Indicators, intervals and observations without the test papers
            results[n] = m.run("DTERIA", mmlu, dated)
            # Every answer must come from the cache
            assert results[n]["missing_calls"] == 0, f"{n}: {results[n]['missing_calls']} answers not cached"
        # True for the detections of the test papers
        held: pd.Series = det["paper"].isin(test)
        # Training and test detections
        train, test_det = det[~held], det[held]
        # Flags of the test items, one column per model in the order of the experts
        wide: pd.DataFrame = test_det.pivot_table(index=ITEM, columns="model", values="flag").dropna()[names]
        # Items of the test papers with their clean flag
        items: pd.DataFrame = wide.index.to_frame(index=False).assign(clean=lambda t: t["copy"] == "v0", fold=k)
        # Pooled score of every weighting: the flags times the weights
        for label, w in fold_weights(base, results, train, cfg).items():
            # One row per item with the pooled score of this weighting
            rows.append(items.assign(weighting=label, f=wide.to_numpy(dtype=float) @ np.asarray(w, dtype=float)))
        # Naive-Bayes baseline: posterior from the training rates of every model
        rows.append(
            items.assign(weighting="naive Bayes", f=naive_bayes(train, test_det, cfg["cv_prior"], cfg["cv_smoothing"]))
        )
        # Reference: the constant score 1/2, which says nothing and has BBS 1/4 on any data
        rows.append(items.assign(weighting="constant 1/2", f=0.5))
    # All the out-of-fold rows
    return pd.concat(rows, ignore_index=True)


def metrics(oof: pd.DataFrame, threshold: float) -> dict[str, dict[str, float]]:
    """BBS, BER of the score and BER of the decision of every weighting.

    >>> oof = pd.DataFrame({"weighting": ["u"] * 2, "f": [0.8, 0.4], "clean": [False, True]})
    >>> {k: round(v, 2) for k, v in metrics(oof, 0.5)["u"].items()}
    {'bbs': 0.1, 'ber': 0.3, 'ber_decision': 0.0}

    :param oof: out-of-fold scores
    :param threshold: decision threshold on the score
    :returns: weighting -> metric -> value
    """
    # Metrics of each weighting
    out: dict[str, dict[str, float]] = {}
    # Each weighting with its rows
    for label, g in oof.groupby("weighting", sort=False):
        # Scores of the items
        f: np.ndarray = g["f"].to_numpy()
        # Clean flags of the items
        clean: np.ndarray = g["clean"].to_numpy(dtype=bool)
        # The three metrics, lower is better
        out[str(label)] = {
            "bbs": bbs(f, clean),
            "ber": balanced_error(f, clean),
            "ber_decision": balanced_error((f >= threshold).astype(float), clean),
        }
    # Metrics by weighting
    return out


def compare(oof: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics of every weighting and their difference from uniform weights with a paired bootstrap over the papers.

    >>> table, paired = compare(run(cfg, det), cfg)  # doctest: +SKIP
    >>> # -> one row per weighting: bbs, ber, ber_decision, each with its interval, its difference from uniform
    >>> # weights and the interval of the difference

    The BBS is also compared with the constant score 1/2 (``d_bbs_const``), which has BBS 1/4, and between the pairs
    of weightings of ``cv_pairs``, on the same resamples.

    :param oof: out-of-fold scores of :func:`run`
    :param cfg: calibration configuration (cv_resamples, cv_interval, cv_threshold, cv_pairs, seed)
    :returns: table indexed by weighting, and one row per pair of ``cv_pairs``
    """
    # Metrics on all the papers
    point: dict[str, dict[str, float]] = metrics(oof, cfg["cv_threshold"])
    # Papers, the units of the bootstrap
    papers: np.ndarray = oof["paper"].unique()
    # Seeded generator of the resamples
    rng: np.random.Generator = np.random.default_rng(cfg["seed"])
    # Differences from uniform weights on every resample: weighting -> metric -> list
    diffs: dict[str, dict[str, list[float]]] = {w: {k: [] for k in point[w]} for w in point}
    # Differences of the BBS from the constant score 1/2 on every resample: weighting -> list
    const: dict[str, list[float]] = {w: [] for w in point}
    # Paired differences of the BBS between the configured pairs of weightings on every resample
    pairs: dict[tuple[str, str], list[float]] = {tuple(p): [] for p in cfg["cv_pairs"]}
    # Metric values on every resample, for the interval of each metric itself
    values: dict[str, dict[str, list[float]]] = {w: {k: [] for k in point[w]} for w in point}
    # Each bootstrap resample
    for _ in range(cfg["cv_resamples"]):
        # Papers drawn with replacement; a paper drawn twice counts twice
        picked: np.ndarray = rng.choice(papers, size=len(papers))
        # Rows of the drawn papers, repeated as drawn
        sample: pd.DataFrame = pd.concat([oof[oof["paper"] == p] for p in picked], ignore_index=True)
        # Metrics on the resample
        res: dict[str, dict[str, float]] = metrics(sample, cfg["cv_threshold"])
        # Difference of every weighting from uniform weights, paired on the same resample
        for w in point:
            # Each metric of this weighting
            for k in point[w]:
                # Store the paired difference
                diffs[w][k].append(res[w][k] - res["uniform"][k])
                # Store the value itself
                values[w][k].append(res[w][k])
            # Paired difference of the BBS from the constant score 1/2
            const[w].append(res[w]["bbs"] - res["constant 1/2"]["bbs"])
        # Paired difference of the BBS within each configured pair
        for a, b in pairs:
            # First minus second weighting on the same resample
            pairs[(a, b)].append(res[a]["bbs"] - res[b]["bbs"])
    # One row per weighting with values, differences and intervals
    rows: list[dict[str, Any]] = []
    # Each weighting in turn
    for w in point:
        # Weighting label and its metrics on all the papers
        row: dict[str, Any] = {"weighting": w, **point[w]}
        # Each metric: difference from uniform weights and its bootstrap interval
        for k in point[w]:
            # Interval of the paired differences
            lo, hi = np.percentile(diffs[w][k], cfg["cv_interval"])
            # Difference on all the papers and its interval
            row |= {f"d_{k}": point[w][k] - point["uniform"][k], f"d_{k}_lo": lo, f"d_{k}_hi": hi}
            # Interval of the metric itself
            row |= dict(zip((f"{k}_lo", f"{k}_hi"), np.percentile(values[w][k], cfg["cv_interval"])))
        # BBS minus that of the constant score 1/2, and its interval
        row |= {"d_bbs_const": point[w]["bbs"] - point["constant 1/2"]["bbs"]}
        # Interval of the paired differences from the constant score
        row |= dict(zip(("d_bbs_const_lo", "d_bbs_const_hi"), np.percentile(const[w], cfg["cv_interval"])))
        # Store the row
        rows.append(row)
    # Paired BBS differences of the configured pairs, on all the papers and with their interval
    paired: pd.DataFrame = pd.DataFrame(
        [
            {"first": a, "second": b, "d_bbs": point[a]["bbs"] - point[b]["bbs"]}
            | dict(zip(("d_bbs_lo", "d_bbs_hi"), np.percentile(v, cfg["cv_interval"])))
            for (a, b), v in pairs.items()
        ]
    )
    # Table sorted by the primary metric, and the paired differences
    return pd.DataFrame(rows).set_index("weighting").sort_values("bbs"), paired


def main(argv: list[str] | None = None) -> None:
    """Command line: ``python -m calibration.crossval [--out DIR] [--model FILE]``; writes the CSV tables.

    >>> main([])  # doctest: +SKIP
    """
    # Parser; the module docstring is the help text
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="python -m calibration.crossval", description=__doc__
    )
    # Optional output folder; by default the configured one
    parser.add_argument("--out", type=Path, help="folder of crossval.csv and oof.csv")
    # Optional scenario file, to cross-validate another rule base; by default examples/ai_only.json
    parser.add_argument("--model", type=Path, default=ROOT / "examples" / "ai_only.json", help="AI-only scenario file")
    # Parse the arguments
    args: argparse.Namespace = parser.parse_args(argv)
    # Calibration configuration
    cfg: dict[str, Any] = load_defaults(CONFIG)
    # Block E detections of all the papers, written by python -m calibration run; arXiv ids read as text
    det: pd.DataFrame = pd.read_csv(ROOT / cfg["runs_dir"] / "detections.csv", dtype={"paper": str})
    # Out-of-fold scores of every weighting
    oof: pd.DataFrame = run(cfg, det, args.model)
    # Metrics, differences from uniform weights and intervals, and the paired differences of the configured pairs
    table, paired = compare(oof, cfg)
    # Output folder
    out: Path = args.out or ROOT / cfg["cv_out"]
    # Create it if needed
    out.mkdir(parents=True, exist_ok=True)
    # Save the table and the out-of-fold scores
    table.to_csv(out / "crossval.csv")
    # Out-of-fold scores, for reanalysis
    oof.to_csv(out / "oof.csv", index=False)
    # Paired differences of the configured pairs
    paired.to_csv(out / "paired.csv", index=False)
    # Training detections of each fold: every paper but the test papers of that fold
    train_of: dict[int, pd.DataFrame] = {k: det[~det["paper"].isin(g["paper"])] for k, g in oof.groupby("fold")}
    # Smoothed training rates of every model in every fold, and the log-likelihood ratio of a flag
    nb: pd.DataFrame = pd.concat(
        {k: pd.DataFrame(dict(zip(("tpr", "fpr"), rates(t, cfg["cv_smoothing"])))) for k, t in train_of.items()},
        names=["fold", "model"],
    ).assign(llr=lambda x: np.log(x["tpr"] / x["fpr"]))
    # Save them: the naive-Bayes weight of a flag in each fold
    nb.to_csv(out / "naive_bayes_rates.csv")
    # Show the table
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
