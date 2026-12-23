"""Body rows of the LaTeX tables, from the example files and the CSV saved by ``--out``.

Each function returns only the rows (``... \\\\``); the ``table``/``tabular`` environment and the header are added
by :mod:`cpweights.tables`. Usage: ``python -m cpweights.paper TABLE [--results DIR]`` prints the rows of ``TABLE``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .model import load_model
from .sensitivity import kendall

# Scenarios, in their fixed order, with their label
SCENARIOS: dict[str, str] = {"ai_only": "A", "human_only": "B", "hybrid": "C"}
# Per-expert tables list each expert once: scenario C joins the two groups, and scores and supports do not change
GROUPS: dict[str, str] = {
    "ai_only": "AI reviewers (scenarios A and C)",
    "human_only": "Human reviewers (scenarios B and C)",
}
METHODS: tuple[str, ...] = (
    "max-normalized",
    "noisy-OR",
    "product",
    "coherent-pessimistic",
    "coherent-optimistic",
)
# Values of the expert type as written in the tables; the code keeps the short value H
TYPES: dict[str, str] = {"AI": "AI", "H": "Human"}
VARIABLES: tuple[str, ...] = ("relevance", "reliability", "consistency", "independence", "justification", "currency")
EXAMPLES: Path = Path("examples")
# Input terms from the lowest to the highest; a variable may use only some of them
TERMS: tuple[str, ...] = ("verylow", "low", "medium", "high", "veryhigh")
RESULTS: Path = Path("paper_results")
CALIBRATION_CONFIG: Path = Path("calibration/config.json")
CALIBRATION_SUMMARY: Path = Path("calibration/runs/summary.json")


def row(*cells: Any) -> str:
    """One tabular row; floats get three decimals, NaN becomes an en dash.

    >>> row("B1", 0.5, float("nan"), "[0.1, 0.2]")
    'B1 & 0.500 & -- & [0.1, 0.2] \\\\\\\\'

    :param cells: cell values
    :returns: the row
    """
    # format each cell: floats with three decimals, NaN as an en dash, anything else as plain text
    text: list[str] = [("--" if np.isnan(c) else f"{c:.3f}") if isinstance(c, float) else str(c) for c in cells]
    # join the cells with ampersands and end the line with the LaTeX row break
    return " & ".join(text) + r" \\"


def camel(name: str) -> str:
    """Variable or term name as written in the tables: CamelCase, first letter in upper case.

    >>> camel("relevance"), camel("VeryHigh"), camel("high"), camel("verylow")
    ('Relevance', 'VeryHigh', 'High', 'VeryLow')

    :param name: name in the model files
    :returns: the name for the tables
    """
    # a term written "verylow" or "veryhigh" in the model files gets an upper-case letter after "very"
    name = re.sub(r"^very([a-z])", lambda m: "very" + m.group(1).upper(), name)
    # upper-case the first letter only, leaving the rest of the name unchanged
    return name[:1].upper() + name[1:]


def group(title: str, columns: int, rule: bool = False) -> str:
    """Row that opens the block of one scenario.

    >>> group("Scenario A", 3)
    '\\\\multicolumn{3}{l}{\\\\textit{Scenario A}} \\\\\\\\'
    >>> group("Scenario B", 3, rule=True).splitlines()[0]
    '\\\\midrule'

    :param title: block title
    :param columns: columns of the table
    :param rule: whether a horizontal rule separates this block from the previous one
    :returns: the row
    """
    # Rule above the block, only between blocks
    head: str = "\\midrule\n" if rule else ""
    # LaTeX row that spans all the columns and prints the title in italics
    return head + rf"\multicolumn{{{columns}}}{{l}}{{\textit{{{title}}}}} \\"


def _scenario(name: str) -> str:
    """Title of a scenario block.

    >>> _scenario("hybrid"), _scenario("ai_only")
    ('Scenario C (hybrid)', 'Scenario A (AI only)')
    """
    # words of the scenario name, with 'ai' written as 'AI'
    words: str = " ".join("AI" if w == "ai" else w for w in name.split("_"))
    # title with the scenario letter and its readable name
    return f"Scenario {SCENARIOS[name]} ({words})"


def _csv(results: Path, name: str, table: str, index: str | list[str] | None = None) -> pd.DataFrame:
    """CSV table saved by ``python -m cpweights ... --out results`` for one scenario."""
    # read the CSV that --out saved for this scenario and table
    frame: pd.DataFrame = pd.read_csv(results / name / f"{table}.csv")
    # use the given index column(s), or the first column of the file when none is given
    return frame.set_index(index if index is not None else frame.columns[0])


def membership_rows(examples: Path = EXAMPLES) -> list[str]:
    """Membership functions of the input variables: intervals ``[a, b)`` of the true value, or breakpoints.

    One column per term that some variable has, with a dash for a variable without it. When every variable has the same
    terms, one row stands for all of them.

    >>> membership_rows()
    ['Every variable & [0, 0.125) & [0.125, 0.375) & [0.375, 0.625) & [0.625, 0.875) & [0.875, 1] \\\\\\\\']

    :param examples: folder with ``rulebase.json``
    :returns: one row per variable, or a single row
    """
    # read the variables and the parameters of their membership functions from rulebase.json
    variables: dict[str, dict[str, list[float]]] = json.loads((examples / "rulebase.json").read_text())["variables"]
    # columns: the terms that at least one variable has, lowest first
    used: list[str] = [t for t in TERMS if any(t in terms for terms in variables.values())]
    # same terms for every variable: keep one of them, under a common name
    if all(terms == next(iter(variables.values())) for terms in variables.values()):
        # single entry, named after all the variables
        variables = {"every variable": next(iter(variables.values()))}
    # one row per variable: its name in CamelCase and the parameters of each term, an en dash for a missing term
    return [
        row(camel(var), *(_triple(terms[t]) if t in terms else "--" for t in used)) for var, terms in variables.items()
    ]


def label_rows(examples: Path = EXAMPLES) -> list[str]:
    """Membership functions of the output labels (intervals or breakpoints), with the centroid of each label.

    >>> label_rows()[2]
    'Medium & [0.375, 0.625) & 0.500 \\\\\\\\'

    :param examples: folder with ``rulebase.json``
    :returns: one row per label
    """
    # read rulebase.json, which holds the labels and the rules
    base: dict[str, Any] = json.loads((examples / "rulebase.json").read_text())
    # centroid g_\lambda of each label, the value that the expected output gives to it
    g: dict[str, float] = load_model(examples / "human_only.json").centroids
    # one row per label: its triangle and its centroid
    return [row(lab, _triple(abc), f"{g[lab]:.3f}") for lab, abc in base["labels"].items()]


def _triple(abc: list[float]) -> str:
    """``(a, b, c)`` without trailing zeros, or the interval ``[a, b)`` for two points (``[a, b]`` when b is 1).

    >>> _triple([0.0, 0.25, 1.0]), _triple([0.25, 0.75]), _triple([0.75, 1.0])
    ('(0, 0.25, 1)', '[0.25, 0.75)', '[0.75, 1]')
    """
    # values joined by commas, with trailing zeros dropped by the :g format
    inner: str = ", ".join(f"{x:g}" for x in abc)
    # breakpoints of a triangle or trapezoid are written in round brackets
    if len(abc) != 2:
        # piecewise-linear function: (a, b, c) or (a, b, c, d)
        return "(" + inner + ")"
    # interval of the true value, closed on the right only at the end of the universe [0, 1]
    return "[" + inner + ("]" if abc[1] >= 1 else ")")


def rule_rows(examples: Path = EXAMPLES) -> list[str]:
    """Rule base: number and rule written as ``IF ... THEN ...``, keywords in upper case.

    >>> rule_rows()[0], rule_rows()[-1]
    ('R1 & IF Independence is VeryLow THEN $Y$ is VeryLow \\\\\\\\', 'Default & OTHERWISE $Y$ is Medium \\\\\\\\')
    >>> rule_rows()[4]
    'R5 & IF Reliability is at most Low THEN $Y$ is Low \\\\\\\\'

    :param examples: folder with ``rulebase.json``
    :returns: one row per rule, then the default consequent if the rule base has one
    """
    # rulebase.json: the model section with the rules, and the variables with their terms from the lowest
    base: dict[str, Any] = json.loads((examples / "rulebase.json").read_text())
    # model section of rulebase.json
    model: dict = base["model"]
    # Unions of the lowest or of the highest terms of a variable written as "at most" or "at least" conditions
    texts: list[str] = [_at_most_least(r, base["variables"]) for r in model["rules"]]
    # Connectives in upper case, like IF and THEN, so that the structure of each rule stands out
    texts = [re.sub(r"\b(and|or|not)\b", lambda m: m.group(1).upper(), r) for r in texts]
    # Variables and terms in CamelCase, as in the tables; "is", "at least" and "at most" stay in lower case
    texts = [re.sub(r"\b(?!(?:is|at|least|most)\b)([a-z]\w*)", lambda m: camel(m.group(1)), t) for t in texts]
    # Output variable written Y and the human type written Human, as in the tables
    texts = [
        re.sub(r"\bType is H\b", f"Type is {TYPES['H']}", t.replace("THEN Weight is", "THEN $Y$ is")) for t in texts
    ]
    # one row per rule, numbered from R1
    rows: list[str] = [row(f"R{k}", t) for k, t in enumerate(texts, start=1)]
    # the default consequent closes the table when no rule decides
    return rows + ([row("Default", f"OTHERWISE $Y$ is {model['default']}")] if "default" in model else [])


def _at_most_least(rule: str, variables: dict[str, dict[str, list[float]]]) -> str:
    """Write each bracketed union of the lowest (highest) terms of one variable as an "at most" ("at least") condition.

    >>> v = {"x": {"low": [0, 0.5], "mid": [0.5, 0.8], "high": [0.8, 1]}}
    >>> _at_most_least("IF (x is low or x is mid) and (x is mid or x is high) THEN y is A", v)
    'IF x is at most mid and x is at least mid THEN y is A'

    :param rule: rule text, in lower case as in ``rulebase.json``
    :param variables: terms of every variable, from the lowest
    :returns: the rule text with the unions rewritten; other unions are left as they are
    """

    def short(m: re.Match[str]) -> str:
        """Condition for one bracketed union of terms of the variable ``m[1]``."""
        # terms of the variable, from the lowest
        order: list[str] = list(variables[m[1]])
        # positions of the terms in the union, sorted
        pos: list[int] = sorted(order.index(t) for t in re.findall(rf"\b{m[1]} is (\w+)", m[0]))
        # the union must be a run of consecutive terms
        if pos != list(range(pos[0], pos[-1] + 1)):
            # leave any other union unchanged
            return m[0]
        # a run from the lowest term is "at most" its last term, a run up to the highest is "at least" its first
        return (
            f"{m[1]} is at most {order[pos[-1]]}"
            if pos[0] == 0
            else f"{m[1]} is at least {order[pos[0]]}" if pos[-1] == len(order) - 1 else m[0]
        )

    # bracketed unions of terms of a single variable
    return re.sub(r"\((\w+) is \w+(?: or \1 is \w+)+\)", short, rule)


def score_rows(examples: Path = EXAMPLES) -> list[str]:
    """Scores in [0, 1] of the six variables, once per expert, AI reviewers first.

    >>> score_rows()[1]
    'mistral-large-4:cloud & AI & 0.858 & 0.386 & 0.927 & 0.975 & 0.588 & 0.957 \\\\\\\\'

    :param examples: folder with the scenario files
    :returns: rows grouped by type of reviewer
    """
    # collect the rows of both groups
    rows: list[str] = []
    # go through the two single-type scenarios, whose union is scenario C
    for name, title in GROUPS.items():
        # read the experts of this scenario file
        experts: list[dict[str, Any]] = json.loads((examples / f"{name}.json").read_text())["experts"]
        # open the block of this group with its title row, spanning the name, type and six score columns
        rows.append(group(title, 2 + len(VARIABLES), rule=bool(rows)))
        # one row per expert: name, type and the six scores as floats
        rows += [row(x["name"], TYPES[x["type"]], *(float(x["scores"][v]) for v in VARIABLES)) for x in experts]
    # return all rows, scenario by scenario
    return rows


def support_rows(results: Path = RESULTS) -> list[str]:
    """Value :math:`G_i` of each expert per method; the coherent methods share the interval :math:`[\\ell_i, u_i]`.

    >>> support_rows()[1]  # doctest: +SKIP
    'mistral-large-4:cloud & 0.500 & 0.790 & 0.861 & [0.500, 1.000] \\\\\\\\'

    :param results: folder of ``--out``
    :returns: rows grouped by type of reviewer
    """
    # collect the rows of both groups
    rows: list[str] = []
    # go through the two single-type scenarios: the support of an expert does not depend on the other experts
    for name, title in GROUPS.items():
        # value G_i of the first four methods as text, one column each (optimistic coherent left out)
        q: pd.DataFrame = pd.concat(
            {m: _csv(results, name, f"supports_{m}")["value"] for m in METHODS[:4]}, axis=1
        ).astype(str)
        # open the block of this group, spanning the expert column and the four method columns
        rows.append(group(title, 5, rule=bool(rows)))
        # one row per expert, each cell shown as a point or as an interval
        rows += [row(expert, *(_interval(v) for v in values)) for expert, values in q.iterrows()]
    # return all rows, scenario by scenario
    return rows


def _interval(text: str) -> str:
    """Point values as ``0.500``; intervals unchanged.

    >>> _interval("0.4"), _interval("[0.300, 0.400]")
    ('0.400', '[0.300, 0.400]')
    """
    # keep intervals as they are; format point values with three decimals
    return text if text.startswith("[") else f"{float(text):.3f}"


def weight_rows(results: Path = RESULTS) -> list[str]:
    """Weights :math:`\\pi_i` of every method, coherent bounds and Mamdani output and weight.

    >>> weight_rows()[1]  # doctest: +SKIP
    'mistral-large-4:cloud & 0.500 & ... \\\\\\\\'

    :param results: folder of ``--out``
    :returns: rows grouped by scenario
    """
    # columns to print: the five methods, then the coherent bounds, then the Mamdani output and weight
    columns: list[str] = [*METHODS, "coherent bounds", "mamdani y", "mamdani"]
    # collect the rows of all scenarios
    rows: list[str] = []
    # go through the scenarios, in their fixed order
    for name in SCENARIOS:
        # weights table of this scenario, keeping only the chosen columns in their order
        w: pd.DataFrame = _csv(results, name, "weights")[columns]
        # open the block of this scenario, spanning the expert column and the value columns
        rows.append(group(_scenario(name), 1 + len(columns), rule=bool(rows)))
        # one row per expert with all the chosen values
        rows += [row(expert, *values) for expert, values in w.iterrows()]
    # return all rows, scenario by scenario
    return rows


def proposed_rows(results: Path = RESULTS) -> list[str]:
    """Proposed weighting: product weight and value, coherent interval, its width and the experts not separated from it.

    >>> proposed_rows()[1]  # doctest: +SKIP
    'kimi-k3.1-pro:cloud & 0.448 & 0.678 & [0.652, 0.723] & 0.071 & $\\emptyset$ \\\\\\\\'

    :param results: folder of ``--out``
    :returns: rows grouped by scenario, experts in decreasing order of weight
    """
    # collect the rows of all scenarios
    rows: list[str] = []
    # go through the scenarios, in their fixed order
    for name in SCENARIOS:
        # product weights $\pi_i$, in decreasing order
        w: pd.Series = _csv(results, name, "weights")["product"].sort_values(ascending=False)
        # product value $G_i$ of every expert
        g: pd.Series = _csv(results, name, "supports_product")["value"].astype(float)
        # coherent interval $[\ell_i,u_i]$ of every expert, as text
        interval: pd.Series = _csv(results, name, "supports_coherent-pessimistic")["value"]
        # robust order: ">" where the row expert is above the column expert
        robust: pd.DataFrame = _csv(results, name, "robust_order")
        # open the block of this scenario, spanning the expert column and the five value columns
        rows.append(group(_scenario(name), 6, rule=bool(rows)))
        # one row per expert: weight, value, interval, width $w_i=u_i-\ell_i$ and the experts not separated from it
        for expert, weight in w.items():
            # ends of the interval of this expert; a degenerate interval is stored as one number, so it gives lo = hi
            ends: list[float] = [float(x) for x in str(interval[expert]).strip("[]").split(",")]
            # lower and upper ends; the last element is the first one too when the interval is a point
            lo, hi = ends[0], ends[-1]
            # set $O_i$ of the experts whose interval overlaps this one, in decreasing order of weight
            open_with: list[str] = [
                o.split(":")[0]
                for o in w.index
                if o != expert and robust.loc[expert, o] != ">" and robust.loc[o, expert] != ">"
            ]
            # the row of this expert
            rows.append(
                row(
                    expert,
                    float(weight),
                    float(g[expert]),
                    interval[expert],
                    hi - lo,
                    ", ".join(open_with) or "$\\emptyset$",
                )
            )
    # return all rows, scenario by scenario
    return rows


def coherence_rows(results: Path = RESULTS) -> list[str]:
    """Experts outside the coherent interval and contradicted robust pairs, per method and scenario.

    >>> coherence_rows()[0]  # doctest: +SKIP
    'max-normalized & 2/3 & 3/3 & 0/3 & 1/4 & 1/4 & 0/3 & 3/7 & 1/7 & 0/11 \\\\\\\\'

    :param results: folder of ``--out``
    :returns: one row per method and Mamdani, three columns per scenario
    """
    # coherence table of every scenario, keyed by scenario name
    tables: dict[str, pd.DataFrame] = {name: _csv(results, name, "coherence") for name in SCENARIOS}
    # collect one row per method
    rows: list[str] = []
    # go through the methods, then Mamdani
    for m in [*METHODS, "mamdani"]:
        # cells of this method across all scenarios, in column order
        cells: list[str] = []
        # go through the scenarios in order
        for t in tables.values():
            # row of this method in the scenario
            x: pd.Series = t.loc[m]
            # experts outside the interval out of all experts, a dash for Mamdani; weights outside their bounds;
            # contradicted out of robust pairs
            cells += [
                "--" if np.isnan(x["outside"]) else f"{int(x['outside'])}/{int(x['experts'])}",
                f"{int(x['outside weights'])}/{int(x['experts'])}",
                f"{int(x['contradicted'])}/{int(x['robust pairs'])}",
            ]
        # add the row: the method name followed by its cells
        rows.append(row(m, *cells))
    # return one row per method
    return rows


def agreement_rows(results: Path = RESULTS) -> list[str]:
    """Kendall tau between the rankings of every two methods, Mamdani included, in each scenario.

    >>> agreement_rows()[1]  # doctest: +SKIP
    'max & $\\bullet$ & $\\bullet$ & $\\bullet$ & $\\bullet$ & $\\bullet$ & $\\bullet$ \\\\\\\\'

    :param results: folder of ``--out``
    :returns: rows grouped by scenario, one row and one column per method
    """
    # the five methods and Mamdani, in the order of the other tables
    columns: list[str] = [*METHODS, "mamdani"]
    # collect the rows of all scenarios
    rows: list[str] = []
    # go through the scenarios, in their fixed order
    for name in SCENARIOS:
        # weights of every method in this scenario
        w: pd.DataFrame = _csv(results, name, "weights")
        # open the block of this scenario, spanning the method column and one column per method
        rows.append(group(_scenario(name), 1 + len(columns), rule=bool(rows)))
        # Kendall tau of every two methods, the diagonal included
        taus: dict[tuple[str, str], float] = {
            (a, b): kendall(w[a].to_numpy(), w[b].to_numpy()) for a in columns for b in columns
        }
        # one row per method; a tau of one is marked with a bullet, so that only the values below one are read
        rows += [
            row(a, *("$\\bullet$" if np.isclose(taus[a, b], 1.0) else taus[a, b] for b in columns)) for a in columns
        ]
    # return all rows, scenario by scenario
    return rows


def rank_rows(results: Path = RESULTS) -> list[str]:
    """Rank of every expert under each method and Mamdani, 1 for the highest weight, ties sharing the best rank.

    >>> rank_rows()[1]  # doctest: +SKIP
    'mistral-large-4:cloud & 2 & 2 & 2 & 2 & 2 & 2 \\\\\\\\'

    :param results: folder of ``--out``
    :returns: rows grouped by scenario
    """
    # rank columns saved by --out, in the order of the methods, then Mamdani
    columns: list[str] = [f"rank {m}" for m in (*METHODS, "mamdani")]
    # collect the rows of all scenarios
    rows: list[str] = []
    # go through the scenarios, in their fixed order
    for name in SCENARIOS:
        # rank table of this scenario, keeping only the chosen columns in their order
        r: pd.DataFrame = _csv(results, name, "weights")[columns]
        # open the block of this scenario, spanning the expert column and the rank columns
        rows.append(group(_scenario(name), 1 + len(columns), rule=bool(rows)))
        # one row per expert with its ranks
        rows += [row(expert, *ranks) for expert, ranks in r.iterrows()]
    # return all rows, scenario by scenario
    return rows


def robustness_rows(results: Path = RESULTS) -> list[str]:
    """Robust pairs, admissible rankings and minimum Kendall tau of every computed setting (exclusive terms).

    >>> robustness_rows()[0]  # doctest: +SKIP
    'A & 3/3 & 1/6 & ... \\\\\\\\'

    :param results: folder of ``--out``
    :returns: one row per scenario and computed setting
    """
    # collect the rows of all scenarios
    rows: list[str] = []
    # go through the scenarios, with their letter as the label
    for name, label in SCENARIOS.items():
        # summary table of the partition comparison for this scenario
        s: pd.DataFrame = _csv(results, name, "partition_summary")
        # rule between scenarios
        rows += ["\\midrule"] if rows else []
        # one row per computed setting with the robust pairs, admissible rankings and minimum taus
        rows += [
            row(
                label,
                f"{int(x.robust_pairs)}/{int(x.pairs)}",
                f"{int(x.admissible_rankings)}/{int(x.rankings)}",
                float(x.min_kendall_tau_proposed),
                float(x.min_kendall_tau_pessimistic),
                float(x.min_kendall_tau_optimistic),
            )
            for setting, x in s.iterrows()
        ]
    # return all rows
    return rows


def prior_rows(results: Path = RESULTS) -> list[str]:
    """Prior sensitivity (Dirichlet draws): mean tau, top unchanged, mean absolute change, mean share of robust pairs.

    >>> prior_rows()[1]  # doctest: +SKIP
    'max & ... \\\\\\\\'

    :param results: folder of ``--out``
    :returns: rows grouped by scenario
    """
    # collect the rows of all scenarios
    rows: list[str] = []
    # go through the scenarios, in their fixed order
    for name in SCENARIOS:
        # prior sensitivity table of this scenario, one row per method
        s: pd.DataFrame = _csv(results, name, "sens_priors")
        # open the block of this scenario, spanning the method column and four value columns
        rows.append(group(_scenario(name), 5, rule=bool(rows)))
        # one row per method: mean tau, share unchanged at the top, mean absolute change, robust pairs
        rows += [
            row(m, float(x.kendall_tau), f"{x.top_unchanged_pct:.1f}", float(x.mean_abs_change), float(x.robust_pairs))
            for m, x in s.iterrows()
        ]
    # return all rows
    return rows


def prior_range_rows(results: Path = RESULTS) -> list[str]:
    """Median weight and its 5th-95th percentile range over the Dirichlet draws, per expert and method.

    >>> prior_range_rows()[1]  # doctest: +SKIP
    'mistral-large-4:cloud & 0.349 (0.215--0.508) & ... \\\\\\\\'

    :param results: folder of ``--out``
    :returns: rows grouped by scenario
    """
    # collect the rows of all scenarios
    rows: list[str] = []
    # go through the scenarios, in their fixed order
    for name in SCENARIOS:
        # weight percentiles of this scenario, indexed by (method, expert)
        s: pd.DataFrame = _csv(results, name, "sens_prior_ranges", ["method", "expert"])
        # experts in the order of the file
        experts: list[str] = list(dict.fromkeys(s.index.get_level_values("expert")))
        # open the block of this scenario, spanning the expert column and one column per method
        rows.append(group(_scenario(name), 1 + len(METHODS), rule=bool(rows)))
        # one row per expert: per method the median and, in parentheses, the 5th to 95th percentile range
        rows += [
            row(
                e,
                *(
                    f"{s.loc[(m, e), 'p50']:.3f} ({s.loc[(m, e), 'p05']:.3f}--{s.loc[(m, e), 'p95']:.3f})"
                    for m in METHODS
                ),
            )
            for e in experts
        ]
    # return all rows
    return rows


def membership_noise_rows(results: Path = RESULTS) -> list[str]:
    """Membership sensitivity (uniform noise): mean tau, top unchanged, mean absolute change, Mamdani included.

    >>> membership_noise_rows()[1]  # doctest: +SKIP
    'max & ... \\\\\\\\'

    :param results: folder of ``--out``
    :returns: rows grouped by scenario
    """
    # collect the rows of all scenarios
    rows: list[str] = []
    # go through the scenarios in order
    for name in SCENARIOS:
        # membership sensitivity table of this scenario, one row per method, Mamdani included
        s: pd.DataFrame = _csv(results, name, "sens_memberships")
        # open the block of this scenario, spanning the method column and three value columns
        rows.append(group(_scenario(name), 4, rule=bool(rows)))
        # one row per method: mean tau, share unchanged at the top, mean absolute change
        rows += [
            row(m, float(x.kendall_tau), f"{x.top_unchanged_pct:.1f}", float(x.mean_abs_change))
            for m, x in s.iterrows()
        ]
    # return all rows
    return rows


def output_sigma_rows(results: Path = RESULTS) -> list[str]:
    """Output-term sensitivity: centroids of the outer terms, robust pairs, proposed ranking and largest weight change.

    >>> output_sigma_rows()[1].split(" & ")[:4]  # doctest: +SKIP
    ['0.05', '0.073', '0.927', '3/3']

    :param results: folder of ``--out``
    :returns: rows grouped by scenario
    """
    # collect the rows of all scenarios
    rows: list[str] = []
    # go through the scenarios in order
    for name in SCENARIOS:
        # output-term sensitivity table of this scenario, one row per standard deviation
        s: pd.DataFrame = _csv(results, name, "sens_output_sigma")
        # open the block of this scenario, spanning the six columns
        rows.append(group(_scenario(name), 6, rule=bool(rows)))
        # one row per standard deviation
        rows += [
            row(f"{sd:g}", float(x.g_VeryLow), float(x.g_VeryHigh), x.robust_pairs, x.ranking, float(x.max_abs_change))
            for sd, x in s.iterrows()
        ]
    # return all rows
    return rows


def human_sigma_rows(results: Path = RESULTS) -> list[str]:
    """Sensitivity to the standard deviation of the human scores: robustness of the ranking and proposed first expert.

    >>> human_sigma_rows()[3].split(" & ")[:4]  # doctest: +SKIP
    ['0.1', '25', '4/6', '3/24']

    :param results: folder of ``--out``
    :returns: rows grouped by scenario, for the scenarios with human experts
    """
    # collect the rows of the scenarios
    rows: list[str] = []
    # only the scenarios with human experts have this table
    for name in ("human_only", "hybrid"):
        # table of this scenario, one row per standard deviation
        s: pd.DataFrame = _csv(results, name, "sens_human_sigma")
        # open the block of this scenario, spanning the seven columns
        rows.append(group(_scenario(name), 7, rule=bool(rows)))
        # one row per standard deviation, with the items 1/(4 sd^2) of a share with this largest standard deviation
        rows += [
            row(f"{sd:g}", f"{1 / (4 * sd**2):.0f}", x.robust_pairs, x.admissible_rankings, x.possible_first,
                x.ranking.split(" > ")[0], float(x.max_abs_change))
            for sd, x in s.iterrows()
        ]  # fmt: skip
    # return all rows
    return rows


def threshold_rows(results: Path = RESULTS) -> list[str]:
    """Fuzzy methods with the maximum and with the sum of the degrees inside a threshold condition, scenario C.

    >>> threshold_rows()[1]  # doctest: +SKIP
    'B2 & [0.704, 0.771] & 0.684* & 0.716 & 0.655 & 0.684 \\\\'

    :param results: folder of ``--out``
    :returns: one row per expert, an asterisk marking the max-normalized values outside the coherent interval
    """
    # scenario C contains every expert, and none of these values depends on the group
    s: pd.DataFrame = _csv(results, "hybrid", "threshold_sum")
    # one row per expert
    return [
        row(name.removesuffix(":cloud"), f"[{x.q_lo:.3f}, {x.q_hi:.3f}]", f"{x['max']:.3f}{'*' * bool(x.out)}",
            f"{x.max_sum:.3f}{'*' * bool(x.out_sum)}", float(x.mamdani), float(x.mamdani_sum))
        for name, x in s.iterrows()
    ]  # fmt: skip


def simulation_rows(results: Path = RESULTS) -> list[str]:
    """Simulation with a known joint distribution: one row per correlation of the errors.

    >>> simulation_rows()[1].split(" & ")[0]
    '$0$'

    :param results: folder with ``simulation/simulation.csv`` of ``python -m cpweights.simulate``
    :returns: one row per correlation
    """
    # simulation table indexed by the correlation
    t: pd.DataFrame = pd.read_csv(results / "simulation" / "simulation.csv", index_col="rho")
    # one row per correlation: errors of the product value, width of the intervals and order of the pairs
    return [
        row(f"${rho:g}$", float(x.mean_abs_error), float(x.max_abs_error), float(x.mean_width), float(x.inside),
            float(x.robust_share), float(x.robust_agree), float(x.other_reversed))
        for rho, x in t.iterrows()
    ]  # fmt: skip


def calibration_block_rows(config: Path = CALIBRATION_CONFIG) -> list[str]:
    """Calibration blocks: items and model calls per measured model, from the calibration configuration.

    >>> calibration_block_rows()[0]
    'D & Relevance & 40 questions & 40 \\\\\\\\'

    :param config: ``calibration/config.json``
    :returns: one row per block
    """
    # keep only the value of each setting in the calibration configuration, keyed by name
    c: dict[str, Any] = {k: v["value"] for k, v in json.loads(config.read_text()).items()}
    # total number of questions of block T: quarters times questions per quarter
    quarters: int = c["t_quarters"] * c["t_per_quarter"]
    # blocks as (letter, variables, items, model calls); a call count of 0 is filled in below
    blocks: list[tuple[str, str, str, int]] = [
        ("D", "relevance", f"{c['d_questions']} questions", c["d_questions"]),
        ("T", "currency", f"{quarters} questions, {c['t_quarters']} quarters", quarters),
        ("E", "reliability, justification", f"{c['e_papers']} papers $\\times$ 4 copies", 4 * c["e_papers"]),
        (
            "R",
            "consistency",
            f"{c['r_papers']} papers $\\times$ {c['r_wordings']} wordings $\\times$ {c['r_runs']} runs",
            c["r_papers"] * c["r_wordings"] * c["r_runs"],
        ),
        ("I", "independence", f"{c['i_papers']} papers $\\times$ 2 copies $\\times$ {c['med_runs']} runs", 0),
        ("A", "independence", f"{c['a_papers']} papers $\\times$ 2 affiliations $\\times$ {c['med_runs']} runs", 0),
    ]
    # Blocks I and A: clean/injected and prestigious/other copies, each repeated med_runs times
    return [
        row(b, ", ".join(map(camel, v.split(", "))), items, calls or (2 * c[f"{b.lower()}_papers"] * c["med_runs"]))
        for b, v, items, calls in blocks
    ]


def calibration_score_rows(summary: Path = CALIBRATION_SUMMARY) -> list[str]:
    """Measured indicators with their bootstrap 5-95% interval, per model (imputed values marked with a star).

    >>> calibration_score_rows()[0]  # doctest: +SKIP
    'relevance & 0.550 [0.4, 0.7] & ... \\\\\\\\'

    :param summary: ``calibration/runs/summary.json``
    :returns: one row per variable, one column per model
    """
    # read the calibration summary: the results of each measured model, keyed by model name
    models: dict[str, Any] = json.loads(summary.read_text())["models"]
    # collect one row per variable
    rows: list[str] = []
    # go through the six variables, in their fixed order
    for v in VARIABLES:
        # cells of this variable, one per model
        cells: list[str] = []
        # go through the measured models
        for m in models.values():
            # bootstrap interval of this variable for this model, or None when it was not computed
            ci: list[float] | None = m["intervals"][v]
            # point score of this variable with three decimals
            score: str = f"{m['scores'][v]:.3f}"
            # add the score with its interval, or a starred score when the value was imputed or has no interval
            cells.append(f"{score}$^*$" if v in m["imputed"] or ci is None else f"{score} [{ci[0]:.3f}, {ci[1]:.3f}]")
        # add the row: the variable in CamelCase, then one cell per model
        rows.append(row(camel(v), *cells))
    # return the rows, one per variable
    return rows


def crossval_rows(results: Path = RESULTS) -> list[str]:
    """AI-only cross-validation: BBS and BER of the decision, with differences from uniform weights and 95% intervals.

    >>> crossval_rows()[0].split(" & ")[:2]
    ['max-normalized', '0.495']

    :param results: folder with ``crossval/crossval.csv`` of ``python -m calibration.crossval``
    :returns: one row per weighting: the methods with the shared rule base, then the baselines
    """
    # Cross-validation table indexed by weighting
    table: pd.DataFrame = pd.read_csv(results / "crossval" / "crossval.csv", index_col="weighting")
    # The five methods and Mamdani with the shared rule base and the Reliability of the calibration
    keys: list[tuple[str, str]] = [(m, m) for m in (*METHODS, "mamdani")]
    # Baselines: weights proportional to the Reliability, uniform weights, each model alone, naive Bayes
    keys += [("proportional", "proportional"), ("uniform", "uniform")]
    # Single models, the naive-Bayes combination and the constant prediction 1/2
    keys += [(w, w.replace(":cloud", "")) for w in table.index if w.startswith("only ")]
    # naive Bayes and the constant 1/2, the reference of a probability that carries no information
    keys += [("naive Bayes",) * 2, ("constant 1/2", "constant $1/2$")]
    # Interval written as [lo, hi] with the given decimals
    ci: Callable[..., str] = lambda r, k, d=3: f"[{r[k + '_lo']:.{d}f}, {r[k + '_hi']:.{d}f}]"  # noqa: E731
    # One row per weighting: BBS, its difference from uniform weights with four decimals, so that differences below
    # 0.001 do not show as -0.000, BER of the decision and its difference
    return [
        row(name, r["bbs"], ci(r, "bbs"), f"{r['d_bbs'] + 0.0:.4f}", ci(r, "d_bbs", 4),
            r["ber_decision"], r["d_ber_decision"], ci(r, "d_ber_decision"))
        for key, name in keys
        for r in [table.loc[key]]
    ]  # fmt: skip


TABLES: dict[str, Callable[..., list[str]]] = {
    "memberships": membership_rows,
    "labels": label_rows,
    "rules": rule_rows,
    "scores": score_rows,
    "supports": support_rows,
    "weights": weight_rows,
    "proposed": proposed_rows,
    "coherence": coherence_rows,
    "agreement": agreement_rows,
    "ranks": rank_rows,
    "robustness": robustness_rows,
    "priors": prior_rows,
    "prior_ranges": prior_range_rows,
    "noise": membership_noise_rows,
    "output_sigma": output_sigma_rows,
    "human_sigma": human_sigma_rows,
    "threshold_sum": threshold_rows,
    "simulation": simulation_rows,
    "calibration_blocks": calibration_block_rows,
    "calibration_scores": calibration_score_rows,
    "crossval": crossval_rows,
}
# Tables built from the CSV of ``--out`` (the others read the example files or the calibration outputs)
FROM_RESULTS: frozenset[str] = frozenset(
    {
        "supports",
        "weights",
        "proposed",
        "coherence",
        "ranks",
        "agreement",
        "robustness",
        "priors",
        "prior_ranges",
        "noise",
        "human_sigma",
        "threshold_sum",
        "baseline",
    }
)


def main(argv: list[str] | None = None) -> None:
    """Print the body rows of one table.

    >>> main(["labels"])  # doctest: +ELLIPSIS
    VeryLow & [0, 0.125) & 0.099 \\\\
    ...

    :param argv: command-line arguments
    """
    # parser named after this module, with the module docstring as help text
    parser: argparse.ArgumentParser = argparse.ArgumentParser(prog="python -m cpweights.paper", description=__doc__)
    # positional argument: the table to print, one of the TABLES names
    parser.add_argument("table", choices=TABLES)
    # optional folder with the CSV files of --out, paper_results by default
    parser.add_argument("--results", type=Path, default=RESULTS, help="folder of `python -m cpweights ... --out`")
    # parse argv, or sys.argv when no list is given
    args: argparse.Namespace = parser.parse_args(argv)
    # look up the function that builds the chosen table
    fn: Callable[..., list[str]] = TABLES[args.table]
    # call it with the results folder only for tables built from CSV files, then print the rows, one per line
    print("\n".join(fn(args.results) if args.table in FROM_RESULTS else fn()))


if __name__ == "__main__":
    main()
